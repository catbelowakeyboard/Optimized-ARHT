# Speed pass (2026-11-04)

No timestep/CFL rule, watchdog, rollback, nest coupling or allocation limit changed, and the installed gpuwm
(2.9.2) is untouched. The changes in the first table compute the same numbers on CUDA, bit for bit. The CPU noise
change gives different (still seeded, reproducible) radar noise on the CPU backend only. Fast diffusion (below,
user-approved, Setup switch) changes rounding in the last bits.

## Changes

| Item | Change | Where |
| --- | --- | --- |
| Reference column on its own stream | A physics-suite run steps a 16 x 16 reference column every step: ~1000 tiny kernels that, queued behind the patch on one stream, ran one after another (~14 ms of a ~68 ms 1 km step). It is now issued after the patches on a CUDA stream of its own, so its launches overlap the patch's GPU work and its kernels run beside the patch's. It waits for everything queued before the patches, has its own health ledger (drained with the step's) and is waited for where `_follow_reference` used to step it. Only on settled steps: after a new column, a new time step, a radiation refresh, a rollback or a skipped step it steps inline for `REF_STREAM_SETTLE` (2) steps, because gpuwm fills shared caches on such steps. | `Engine._reference_aside`, `_launch_reference`, `_join_reference`, `step` |
| Wind-hold peaks | `apply_wind_hold` read `w2.max()` and `H.max()` back every step, which waited out the queued step. The air-mass maps are replaced, never edited, at each refresh, so the two peaks are read once per set of maps (cached on the patch, keyed by identity). | `forcing.apply_wind_hold`, `Patch.free` / `replace` |
| CPU radar noise | The CPU backend's `cupy.random.RandomState` stand-in draws from NumPy's `Generator(PCG64)` in float32 instead of the legacy `RandomState` (float64 draws, then cast). | `cpu/arrays.RandomState` |

## Measured (RTX 5060 Ti, default setup: 1 km, fixed 160 km, Thompson + YSU + MM5 + Noah + RRTMG, KTLX)

Original behaviour is the same code with `--old` (column inline, peaks read every step), so each pair is one build.

| Run | Original | New | Final state |
| --- | ---: | ---: | --- |
| 40 model min, radar, two alternating pairs: median step | 59.4 / 61.0 ms | 48.8 / 54.3 ms | 166 arrays identical |
| same: wall | 39.1 / 39.7 s | 35.4 / 37.1 s | |
| 2 model h, radar (column change only): wall | 114.2 s | 106.9 s | 166 arrays identical, 1200 steps |
| 30 model min, dt forced to 3 s at 10 min (ten different dt, radiation refreshes) | 36.1 s | 34.4 s | 166 arrays identical |
| 50 model min, 500 m outer + 250 m inner nest: wall | 103.7 s | 100.2 s | 332 arrays identical (parent, 2 nests, column) |
| CPU noise draws for one 720 x 1840 cut | ~95 ms | ~44 ms | float32, seeded |

About 7 % off a whole default run; less with nests (they dominate the step). The step is now close to its floor:
without the reference column at all it measured ~54 ms against the new ~49-54 ms.

## Fast diffusion (not bit-identical, on by default)

`fastdiff.py`, ported from the Hurricane Sandbox fork: w's horizontal Smagorinsky stress in two passes (every
tau13 / tau23 face once, then gpuwm's own expression reading them) instead of gpuwm's `wrf_smag_hd_w`, which
evaluates 20 faces per point. gpuwm 2.9.2's `wrf_smag_hd_w` is the same source as the fork's 2.9.11, and 2.9.2
routes w through it in every mode. Setup **Fast diffusion** (settings `engine.fast_diffusion`, default on; a
setup without the key gets it on), `EngineOptions.fast_diffusion`, set for the process when the engine is built.
Two face volumes per state, ~8 B a cell (the memory budget measures them).

It cannot be bit-identical: gpuwm compiles diffusion with FMA contraction, so the same formula rounds differently in
different kernels (the faces equal gpuwm's; tendencies differ in the last bits). Judged against the model's noise
floor, one model hour, default setup (A plain, B = A + 1e-6 K on theta' at the first step, C fast diffusion):

| Final state, RMS difference from A | B (1e-6 K nudge) | C (fast diffusion) |
| --- | ---: | ---: |
| w | 0.114 m/s | 0.121 m/s |
| theta' | 0.088 K | 0.100 K |
| u | 0.197 m/s | 0.204 m/s |
| peak updraft (A: 48.58 m/s) | 49.13 m/s, same cell | 48.98 m/s, 1.4 cells away |

Speed (same run, on top of the bit-identical changes): median step 61.3 -> 52.9 ms, wall 60.2 -> 55.1 s (-8.5 %).
Tests: `tests/test_fast_diffusion.py` (rounding-level match with gpuwm's kernel at both time levels, untouched w
surface and top, the switch and the setting). `output/other/speed-pass-20261104/noise.py` makes the comparison.

## Looked at and not done

- **CUDA graph replay of the dycore step (Hurricane Sandbox `fastcore.GraphStep`).** Not valid in OARHT: every
  patch has specified lateral boundaries, and gpuwm passes the boundary time (`dtbc`, from `elapsed_seconds`) to
  its kernels as a host scalar each step, so a replay would reuse the recorded step's time. The default run's
  boundary tables have non-zero tendencies (804,200 values), nests take the parent's rolling tables, and the
  physics suite calls radiation on a step cadence. The ceiling was small anyway: 51.5 -> 48.0 ms for the
  patch step (GPU-bound). The fork's GraphStep has the same `dtbc` exposure if its domain's boundary tables ever
  carry non-zero tendencies; its bit test covers 120 steps of one hurricane setup only.
- **Morrison in one call** (fork): Morrison runs only, and ~20 more volumes of VRAM per patch that the memory
  budget does not price.
- **FP32 reflectivity.** Both operators are gpuwm's (`gpuwm.da.obsop.simulated_reflectivity` for Thompson,
  `gpuwm.core.morrison.launch_refl10cm_wrf` for Morrison), so it means changing the installed core or porting
  WRF's operator. In the default setup the reflectivity is ~5 ms per radar refresh, ~1.6 % of a run.

## Verification

- 131 Python tests and 19 web tests pass. New: `ReferenceStreamTests` (settled-step rule, the column's health
  flags reach its own ledger, a 30-step 3 km run with the column aside matches the inline one to the bit) and
  `tests/test_cpu_random.py`.
- The comparisons above: `output/other/speed-pass-20261104/bench.py` (`--old`, `--ref-inline`, `--dt-cut`, `--nest`)
  and `cmp.py`; the section profiles `profile_step.py` / `prof_frames.py`; the graph prototype `proto_graph.py`.

## Not verified

- No CPU-backend simulation with radar (the noise change is unit-tested and checked through the CPU shim).
- Physics suites other than the default, hurricane mode, synoptic/HRRR runs and tornado zoom were not run.
  The column takes the inline path whenever it is not settled, and these modes use the same code.

# Speed pass 2 (2026-11-08)

## Changes

| Item | Change | Where |
| --- | --- | --- |
| Budget check's memory reading | `Engine.manage` (every 10 steps) refreshes the cell budget from the free GPU memory. It read it through gpuwm's `device_free_bytes`, which first runs `release_unreachable_device_memory`: a whole-process `gc.collect()`, a stream sync and `free_all_blocks()`. gpuwm's own docstring says that belongs at decision readings, "never on a per-step path". The routine check now takes the same sum (driver free + the pool's free blocks) without the collection. It can only read low (arrays a reference cycle still holds), so the budget errs toward fewer cells. Out-of-memory recovery, the engine's first budget and nest / tornado-zoom placement keep gpuwm's full reading. | `engine._gpu_free_bytes(release=False)`, `Engine._refresh_budget` |

No model arithmetic changed: the step computes the same numbers.

## Measured (default 1 km run, 160 x 160 x 50 patch)

| | gpuwm reading (before) | cheap reading |
| --- | ---: | ---: |
| the reading | 15.5 ms | 0.03 ms |
| the step after it (scratch re-allocated after the pool flush) | 44.3 ms | 41.1 ms |
| free memory reported | 13.59 GB | 13.59 GB |

About 18.7 ms every 10th step, ~3 % of a run. Medians of 16 alternating trials in one built run
(`freebytes.py` in the session scratchpad). Whole-run timings were not taken: another program held the GPU at 96-100 %.

## Where the step goes now (kernel GPU time, default 1 km, GPU shared, so shares only)

advance_w_phi 12 %, flux_div_scalar 8 %, ysu_column 7 %, advance_mu_th 7 %, diff6 4 %, advance_uv 4 %, the moisture
PD limiter (pd_fluxes + pd_renorm_apply) 8 %, Smagorinsky (wrf_smag_deform + hd_u + hd_v) 10 %, ~376 launches a step.
The MRMS map products added ~1.3 ms a frame (one frame per 10 steps, ~0.2 %). They were rebuilt the same day with the network's beam sampling (`mrms.py`: 14 tilts x 5 sub-beams, the beam broadening, the 0.01 deg grid): 53 ms a frame written as whole-grid array operations (~1000 small launches), 1.5 ms as one kernel walking each column's tilts (`mrms.sample`; the array version stays for the CPU backend and is the test's reference), ~0.4 % of a run.

## Fast diffusion for u and v (same switch, not bit-identical)

`fastdiff.py` now also takes gpuwm's `wrf_smag_hd_u` / `wrf_smag_hd_v`. Each u or v point evaluated the density x K
factor of tau11 / tau22 at up to 10 mass points and the four-point corner averages of tau12 at up to 10 corners: about
40 densities, each a division, mostly the ones its neighbours evaluate too. Pass 1 (`fd_factors`) writes `(-rho)*K`
at every mass point and `(-rhoavg)*kavg` at every corner once; v reuses u's (same K buffer, time level and model
time, else it makes its own). Pass 2 is gpuwm's own kernel text, taken from its smag2d source when the module is
compiled, with only the stress helpers renamed to read the factors. Only with gpuwm's default diffusion build
(`GPUWM_WRF_EXACT_C_DIFFUSION`); otherwise, or if that source changes shape, u and v stay on gpuwm's kernels.
One more volume of ~8 B a cell per state.

Bit-identity was tried and is not available: the stored factors equal gpuwm's to the bit, but a loaded factor and a
computed one contract differently in the tendency (about half the values differ in the last bit). Storing only the
tau11 / tau22 factors is identical, and no faster: all the gain is in the corner averages.

| Kernel (default 160 x 160 x 50 patch) | gpuwm | two passes |
| --- | ---: | ---: |
| u | 1.10 ms | 0.52 ms |
| v | 1.04 ms | 0.46 ms |

One model hour, default setup without radar (A stock, B = A + 1e-6 K on theta' at the first step, C fast diffusion
w + u + v, D fast diffusion w only, i.e. before this change):

| Final state, RMS difference from A | B (nudge) | C (w + u + v) | D (w only) |
| --- | ---: | ---: | ---: |
| w | 0.121 m/s | 0.156 m/s | 0.139 m/s |
| theta' | 0.094 K | 0.139 K | 0.123 K |
| u | 0.199 m/s | 0.270 m/s | 0.242 m/s |
| peak updraft (A: 48.62 m/s) | 48.26, same cell | 48.72, same cell | 48.47, same cell |

| Speed | A | D | C |
| --- | ---: | ---: | ---: |
| median step | 48.2 ms | 41.7 ms | 40.5 ms |
| 600 steps after warm-up | 34.2 s | 30.6 s | 29.8 s |

Tests: `tests/test_fast_diffusion.py` (u and v within rounding of gpuwm's kernels at both time levels; v never takes
factors made for another K).

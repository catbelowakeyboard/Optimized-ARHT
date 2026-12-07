# Latest OARHT changes and verification

This report supplements the earlier component timings in
[optimization-results.md](optimization-results.md) and
[oarht-results.md](oarht-results.md). Those component measurements do not substitute
for a comparison against the actual original installation.

## Changes

- Persistent storm birth times survive rolling track history. On a resolved split,
  the right-moving branch retains the parent ID without taking peaks belonging to
  established competing tracks.
- Outer nests retain storm ownership through ordinary motion and mergers. A
  nearby challenger must sustain a five-minute mean updraft advantage of at least
  40% and 6 m/s for six minutes, after a ten-minute ownership cooldown. Allocation
  failures preserve the previous owner; two nests cannot acquire one successor.
  Inner nests remain constrained to their own outer nest.
- Fixed and capped domains check storm clearance even when requested motion
  matches the moving grid. Emergency recentering includes expected travel before
  the next management check, uses feasible clearance in small domains and saves
  the new drift anchor in checkpoints. Damping and forcing equations are unchanged.
- Added ground-relative horizontal wind speed at 1 km AGL and horizontal radial
  velocity at 1 km AGL relative to the selected radar. Winds are destaggered and
  interpolated on the model's mass heights. Radial direction uses geographic
  bearing and map convergence. Each frame retains its radar-specific snapshot.
- Warning hover text includes threat, hazard, source and impact, with wind speeds,
  hail sizes and intensity descriptions. Same-second upgrades retain valid,
  nonempty time ranges; malformed historical entries no longer invalidate the
  entire feed. Quoted hover strings are sanitized.
- Final bug review reproduced stale map cursor values after switching to an
  unavailable radar product. Clearing the raster now clears its readout data too.

Earlier changes remain: OARHT branding and launcher, removal of the redundant old
launcher, CUDA border-strip relaxation, fused map encoding, batched transfers,
radar/export reuse and schedule caching, bounded CPU frame compression, packed
RGBA copying, distance-weighted hodograph edits and remembered palette families.
The required `arhtmodelviewer/` implementation remains in place.

## Integrated two-hour nested run

| Item | Observed result |
| --- | --- |
| Hardware | NVIDIA GeForce RTX 5060 Ti, CUDA |
| Parent | 1 km, fixed 160 x 160 km |
| Refinement | 40 km outer nest at 500 m; 16 km inner nest at 250 m |
| Environment | Default OUN May 3, 1999 sounding, Thompson aerosol-aware microphysics |
| Initiation / seed | One standard nudge at the origin / 731 |
| Grid motion | None, to exercise physical storm motion and boundary rescue |
| Radar / frame output | KTLX, export enabled / 60 model seconds |
| Target / final time | 7,200 / 7,200 simulated seconds |
| Wall time | 308.27 s, including stability instrumentation and normal outputs |
| Steps / timestep | 1,200 active / 6 s throughout |
| Finite scans | 26, covering up to 609 arrays per scan across three grid levels |
| Detected non-finite arrays | 0 |
| Native health failures / rollbacks | 0 / 0 |
| Checkpoints | 12 |
| Maximum recorded horizontal / vertical CFL | 0.619 / 1.093 |
| Largest sampled absolute vertical wind | 92.23 m/s |
| Completed frames / decoded Level II volumes | 120 / 48 |
| Pending exports | 0 |

The domain performed a real boundary rescue at 4,200 s. Outer nest 21 retained
inner nest 23 through that move. It followed storm 8 continuously for 3,600 s.
The ownership audit found no reversals or duplicate owners. Transitions 1 to 2,
6 to 8 and 8 to 13 followed merger-successor resolution. An expired owner caused
one replacement and subsequent inner-nest spin-up. No natural strength-based
handoff occurred; deterministic tests verify that behavior and resolved splits.

Artifacts:

- [Result and complete telemetry](../output/two-hour-test/20261029-213201-n2-i2-none/result.json)
- [Simulation log](../output/two-hour-test/20261029-213201-n2-i2-none/simulation.log)
- [Run outputs](../output/two-hour-test/20261029-213201-n2-i2-none/run/)

Reproduction:

```powershell
& 'runtime/venv/Scripts/python.exe' output/two-hour-test/run_test.py --nest-ratio 2 --inner-ratio 2 --grid-motion none
```

## Actual-directory benchmark protocol

The comparison uses independently copied, SHA-256-verified source snapshots from
`D:\ARHT-MODEL Viewer` and `D:\.Optimized Model`. The original application is never
imported from its installation. Sources, data, physics tables, caches and outputs
are isolated under `output/directory-benchmark/`. The 22 data files match. Both
versions use the same Python environment and pinned solver dependencies.

After a separate 300-model-second warmup for each version, measured runs use
original / optimized / optimized / original order. Every measured run advances
at least 7,200 simulated seconds at 1 km with the same 160 km domain, default
sounding, Thompson physics, seed 731, standard nudge, KTLX export and 60 s frames.
Refinement is disabled for this matched base comparison; the separate nested run
above exercises the new refinement behavior.

Timing includes build, simulation, normal radar and frame generation, autosave and
completed Level II exports. Terminal array hashing, volume decoding and GPU release
are outside the timed workload. Each trial uses a fresh process. Each version has
its own persistent compilation cache shared between its warmup and measured runs;
the short warmup may leave some late-use kernels cold in the first measured run.

Both warmups completed before a session restart interrupted the first measured
trial. That incomplete trial is retained in
`output/directory-benchmark/interrupted-01-original-20261030-0614/` and excluded
from results. The complete ABBA sequence was restarted using the warmed caches.
`initial-protocol.json` records the warmups; `protocol.json` records that restart.

New products add work to the optimized version. Boundary rescue intentionally
changes later domain placement and can change subsequent storm fields. Therefore
this compares the two applications with their requested behavior, rather than
proving identical arithmetic across an identical geometry trajectory. State,
timestep, frame and decoded-volume equality are recorded as diagnostics.

Artifacts: [harness](../output/directory-benchmark/benchmark.py),
[input manifest](../output/directory-benchmark/manifest.json) and
[protocol](../output/directory-benchmark/protocol.json).

## Actual-directory benchmark results

| Version | First workload | Second workload | Median | Fresh-process wall times |
| --- | ---: | ---: | ---: | --- |
| Original | 131.980 s | 134.325 s | 133.152 s | 177.147 s / 180.079 s |
| Optimized OARHT | 132.209 s | 130.067 s | 131.138 s | 178.071 s / 178.078 s |

The median ratio is **1.0154x**, or about **1.5% less workload time** for the
optimized version. The observed difference is comparable to the variation between
repeats. With two samples per version, this supports similar overall performance
for this setup, rather than a reliable general speedup. The GPU was not reserved
exclusively against all other applications; no user simulation was deliberately
stopped for the benchmark.

Fresh-process wall time also includes imports, terminal auditing, decoding all
volumes and release. It is reported separately from the requested application
workload. Both versions share the same instrumentation.

All four measured runs:

- Completed at 7,205.25 simulated seconds, crossing the 7,200 s target on a normal
  solver step, after 1,225 steps.
- Had finite values in all 203 audited final arrays, a passing terminal native
  health check, no recorded native health failures and no checkpoint rollbacks.
- Produced 120 complete frames and 48 Level II volumes each; all volumes decoded.
- Matched the baseline's final state, complete timestep/CFL trajectory and all
  original map/radar display fields bit for bit. Level II bytes and decoded
  contents also matched. The optimized frames additionally contain `wspd1km` and
  `vel1km@KTLX`, so comparing entire frame dictionaries correctly reports a
  difference.
- Needed no boundary rescue in this moving-grid setup; the nested stationary-grid
  case above exercised that path instead.

End-of-run inventory checks confirmed unchanged original and optimized source and
data, unchanged snapshots and unchanged original/shared microphysics tables.

Evidence: [summary](../output/directory-benchmark/summary.json),
[acceptance checks](../output/directory-benchmark/acceptance.json),
[original first](../output/directory-benchmark/trials/01-original/result.json),
[optimized first](../output/directory-benchmark/trials/02-optimized/result.json),
[optimized second](../output/directory-benchmark/trials/03-optimized/result.json),
[original second](../output/directory-benchmark/trials/04-original/result.json).

## Final regression and bug review

All **53 Python tests** and **11 Node tests** passed on the final source. The
Python suite includes CUDA tests; all Python sources parsed, and modified viewer
JavaScript passed syntax checks. Tracking, nesting, boundary clearance, warning
HTTP behavior and radar-product snapshot semantics received focused regression
coverage. Independent review found no critical or important issues in the changes.

The final small viewer defect was reproduced before the patch: after a map frame,
switching to an unavailable radar product cleared the picture but retained the
old map cursor values. The radar branch now clears the raster readout state along
with its image. The regression failed before the change and passed afterward.

Logs: [Python](../output/final-python-tests.log) and
[Node](../output/final-web-tests.log).

## Verification limits

The warning HTTP test exercises 500 entries, rapid upgrades and one corrupt entry.
The user's exact GR2Analyst red-entry parser error was unavailable; native GUI
confirmation is outstanding. This establishes a fixed empty-time-range defect and
robust export behavior, but does not establish the exact cause of that report.

Finite tests establish observed stability for these settings. They do not prove
every sounding, grid or physics configuration stable. Full CPU-kernel simulation
and visual browser testing remain unverified. CUDA Graph replay remains disabled
because the required synchronous health check conflicts with the experiment.

# OARHT rebrand and output-pipeline optimization

These are earlier component and equivalence results. See
[latest-verification.md](latest-verification.md) for subsequent storm-tracking,
warning, wind-product and domain-clearance changes and full-directory benchmarks.

OARHT now names the application, browser tabs, launcher, generated labels and project
README. Start with `OARHT.cmd` or `python -m oarht serve`. The redundant old launcher
has since been removed at the user's request. Existing setup formats, Python imports, environment/preference keys,
runtime location, soundings and color tables remain compatible. New setup files use
`oarht-setup`.

This checkout has no Git metadata or remote. No hosted repository was renamed and
the active workspace folder was not moved.

## Implemented optimizations

| Idea | Implementation |
| --- | --- |
| Fuse kernels and reduce launches | Fuse map code scaling, offset, rounding, clipping, masking and casting. Disable multiply/add contraction to preserve the original codes. Keep the CPU vectorized path. |
| Reduce synchronization and transfers | Transfer the nine same-shaped map products together; batch the two swath products. Reuse exported radar codes instead of encoding and downloading them again for display. |
| Improve memory access and allocation | Keep contiguous byte output planes and row-major layout; eliminate intermediate full-size float encoding arrays and one duplicate composite-reflectivity reduction. Do not change the solver's 3-D layouts. |
| Separate simulation and rendering work | Compress complete private frame snapshots on one CPU worker. Limit pending snapshots to two and publish finished frames in order on the simulation thread. Drain on stop and propagate compression errors. |
| Avoid radar recomputation | Reuse matching REF, ZDR, RHO, VEL and SW export arrays for the display. Preserve the original SRV computation and extended-range fallback. Keep atmospheric-field refresh and scan times unchanged. |
| Optimize CPU work | Cache scan offsets and volume duration when each radar is built. Existing Level II encoding already uses CPU workers. |

GPU operations retain one owner. Background frame compression receives packed host
bytes, never model arrays or a live GPU state.

## CUDA Graph experiment

A disposable process warmed the default Thompson patch and attempted to capture
its next timestep. CuPy rejected it with:

> the current stream is capturing, so D2H transfers are disallowed

The solver uses synchronous readback for health checks. No production graph path
was enabled, and those checks were not deferred, disabled or made less frequent.
Adaptive timesteps, patch relocation and physics scheduling also require explicit
replay validation before any future graph implementation.

The current CuPy documentation describes these stream-capture restrictions:
https://github.com/cupy/cupy/blob/main/cupy/cuda/stream.pyx

## Measurements

RTX 5060 Ti, CuPy 14.2.0, Windows. Warmups precede five timing groups; the table uses
median host latency and synchronized CUDA-event timing. Product and radar bytes
match before timing.

| Component | Before | After | Local improvement |
| --- | ---: | ---: | ---: |
| Nine map products, 50 x 128 x 160 grid | 2.041 ms | 1.301 ms | 1.57x |
| Export plus display encoding, 360 x 1832 radar gates | 3.264 ms | 2.243 ms | 1.46x |

An earlier sample measured 1.71x and 1.59x respectively. GPU load and host scheduling
affect these measurements. They are component gains, not whole-model speedups.

Whole-run experiments include setup, model stepping, radar, frame output and export.
The 900 s case took 12.13 s before and 11.52 s after; the 1800 s case took 20.82 s
before and 21.15 s after. These single pairs show no reliable overall throughput
gain. Frame compression now runs outside the model's GPU work, with bounded memory.

## Numerical and output proof

- `engine.py` and `forcing.py` remain byte-for-byte unchanged from the start of this
  pass. Equations, precision, coefficients, CFL limits, operator order, watchdog and
  checkpoint logic retain their previous behavior.
- Independent processes ran the original and current full simulation with the same
  seed, default Thompson aerosol-aware physics, 1 km grid and 64 km domain. At both
  900 s and 1800 s, every checked state array, timestep and CFL value matches bit for
  bit. The 1800 s case includes 94 finite state arrays, all 30 display frames and all
  12 Level II files. The built-in Level II reader decodes each file.
- The recovery experiment rejects injected NaNs, restores the original saved wind
  field and resumes a healthy model step.
- Fused encoding tests include float32/float64, half-integer rounding boundaries and
  adjacent representable values, noncontiguous input, masks, NaNs and infinities.
- Display equivalence tests cover 36 combinations of sweep kind, aliased/dealiased
  velocity, WSR-88D/TDWR/C-band radar and extended ranges, including contamination
  masks and range-folded gates. Codes and metadata match the original fallback.
- Queue tests cover bounded work, ordered complete frames and compression errors.
  Branding tests cover legacy setup imports, the new CLI and GPU supervisor restart.
- All 15 Python and eight Node regression tests pass. Seven product/radar/frame tests
  also pass through the CPU shim without a CUDA compiler. Python compilation,
  JavaScript syntax checks and modified PowerShell script parsing pass.
- Independent review found no actionable correctness issues in frame ownership,
  locking, backpressure, shutdown, array sharing or compatibility.

Run the maintained checks:

```powershell
node --test tests/web.test.cjs
& 'runtime/venv/Scripts/python.exe' -m unittest discover -s tests -p 'test_*.py' -v
```

Original sources, graph-probe output, timing scripts, comparison manifests and
generated experimental volumes are under `output/oarht-baseline/`. They are separate
from normal `output/runs/` data.

## Limits

Finite comparisons do not prove stability for every sounding, grid or physics suite.
Full CPU-kernel simulation remains unverified because this runtime lacks the pinned
`ziglang` compiler. Browser visual testing remains unavailable in this environment.
No dependency versions, installed solver files or user runs were changed.

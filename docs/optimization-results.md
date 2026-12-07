# Optimization results

Changes preserve the solver's precision, arithmetic, timestep limits and watchdog.
The installed `gpuwm` core and dependency versions are unchanged.

## Changes

- Boundary relaxation launches threads for nonoverlapping border strips instead of
  the entire three-dimensional domain. Wide rims use full-domain indexing. The
  kernel retains its original floating-point updates, staggering and open-side checks.
- CFL evaluation queues its three original reductions before one host transfer per
  patch instead of synchronizing for each scalar.
- Grid-product raster rendering copies packed RGBA pixels; every output byte is
  unchanged, including transparency.
- Skew-T Lab starts with its existing 1 km cosine brush enabled. Nearby wind levels
  follow a drag with decreasing influence. Zero still selects single-level editing.
  Autoscaling stays fixed during the drag and resumes when it ends or is cancelled.
- The synthetic viewer remembers color tables by product family, including explicit
  default selections and imported palettes. Converted palette caches include the
  family, so untyped velocity tables retain the correct knots-to-m/s conversion.

## Measured on this PC

NVIDIA RTX 5060 Ti, CuPy 14.2.0, Windows. CUDA measurements use synchronized CUDA
events, warmups and medians of repeated measurements.

| Operation | Before | After | Scope |
| --- | ---: | ---: | --- |
| Boundary relaxation, 50 x 192 x 256 cells, seven fields, 16-cell rim | 0.2582 ms | 0.1089 ms | 2.37x faster for this routine |
| CFL evaluation on the same fields | 0.2217 ms | 0.2141 ms | Small local improvement; sensitive to timing variation |
| Color 1,048,576 raster pixels, Node 24 | 1.7133 ms | 0.4516 ms | 3.79x faster for the pixel-copy loop |

These component measurements do not represent whole-application speedups. A warmed
one-hour model comparison took 30.81 s before and 29.62 s after on a 128 km domain;
that single run is a numerical regression check, not a throughput guarantee.

## Verification

- Eight Node tests exercise the real hodograph pointer handlers, palette/product
  handlers, palette import, library refresh, unit conversion and frame renderer.
- Three Python tests pass on CUDA: boundary launch reduction, exact boundary
  equivalence and original CFL decisions with batched transfers. Boundary equivalence
  covers 288 combinations of shape, width and open sides across seven staggered and
  unstaggered fields, including zero/fractional/overlapping rims and null targets.
- The independent reviewer audited border-index bounds, uniqueness and coverage over
  40,960 shape/width cases with three staggering modes and found no blocking issue.
- Before/after Thompson aerosol-aware runs at 1 km spacing match bit for bit in all
  94 checked state arrays, timestep counts, timestep lengths and CFL values after
  1,800 and 3,600 simulated seconds. Arrays remain finite. The longer run uses a
  128 km domain and 600 steps per version.
- Injected NaNs are rejected by the watchdog. Restoring the saved checkpoint recovers
  the original wind field exactly, and the model resumes with a healthy step.
- JavaScript syntax checks and Python compilation pass.
- A smoke test of the actual simulation thread stops cleanly after producing three
  frames, all eleven map products, synthetic KTLX radar sweeps and one Level II
  volume. The built-in reader decodes the exported volume successfully.

Original sources and local benchmark/comparison scripts are under
`output/optimization-baseline/`. Run the maintained checks with:

```powershell
node --test tests/web.test.cjs
& 'runtime/venv/Scripts/python.exe' -m unittest discover -s tests -p 'test_*.py' -v
```

## Limits

The CPU CFL test passes through the NumPy shim, but CPU kernel compilation and the
existing CPU self-test cannot run: this GPU installation lacks `ziglang==0.16.0`,
and the available package source could not supply it for an isolated test install.
No installed packages changed.

This environment has no browser executable or browser automation package. Node tests
use DOM/canvas stubs; visual browser validation remains unperformed. The finite-run
comparisons do not prove stability for every sounding, physics suite or grid setting.

# Simulation and editor optimization

Keep the existing dynamics, precision, CFL limits, checkpoint recovery, CPU backend,
radar products and data formats. Optimize work around the solver rather than replace it.

The selected approach uses the existing Hann brush with a 1 km default, freezes the
hodograph coordinates during a drag, and remembers color tables by compatible product
family. Explicitly turning the brush off still edits one point. Palette imports and
explicit default-color selections follow the same memory rules.

For CUDA, compare a border-only relaxation launch against the current full-domain
kernel. Retain the arithmetic and side/stagger checks. Batch the CFL reduction results
into one host transfer without changing the reductions or timestep decisions. Keep
only changes that preserve results and demonstrate a benefit. Use packed RGBA copies
for browser raster drawing if they preserve every output byte.

## Execution

- [x] Capture original sources and reproduce UI failures with dependency-free tests.
- [x] Compare boundary kernels, including staggered fields, fractional/wide rims,
  selective open sides and null/environment targets, on NVIDIA. CPU compilation
  verification is unavailable in this runtime; see Decisions below.
- [x] Implement and measure CUDA/host changes; retain only verified improvements.
- [x] Fix brush defaults, drag coordinates and palette memory; test real handlers.
- [x] Verify raster bytes and benchmark drawing if changing that path.
- [x] Run deterministic solver comparisons, finite-value checks and rollback recovery.
- [x] Record results and limitations. No external dependencies or installed-core edits.

## Decisions

- Keep the existing shared brush control: default to 1 km in both editors, and keep
  zero as the explicit single-level option. Do not introduce another brush setting.
- This unpacked project has no Git metadata. Keep original changed sources under
  `output/optimization-baseline/` for comparisons and restoration.
- CPU reduction tests pass. CPU kernel tests cannot compile because the GPU runtime
  lacks `ziglang==0.16.0`; an isolated install attempt could not find that distribution
  on the available package source. No installed packages or dependency pins changed.
- No browser executable or browser automation package is available. Test the actual
  editor pointer handlers, palette handlers and raster renderer through Node's VM
  with canvas/DOM stubs; do not claim visual browser validation.

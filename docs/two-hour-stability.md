# Two-hour stability test and changes from the original version

This records the earlier non-nested run. The later integrated nested run and actual
original-directory comparison are in [latest-verification.md](latest-verification.md).

The OARHT build tested here completed two simulated hours at 1 km without
detected non-finite values, native health failures or checkpoint rollbacks.
No production code changed during this verification.

## Setup and result

| Item | Result |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti, CUDA |
| Horizontal grid | 1 km, 160 x 160 km fixed-size storm-following domain |
| Atmosphere | Default OUN / May 3, 1999 sounding |
| Physics | Default Thompson aerosol-aware microphysics, surface drag and land-cover roughness |
| Initiation | One standard updraft-nudged storm at the map centre; fixed random seed 731 |
| Other model settings | Existing defaults; no refinement nests or synthetic synoptic forcing |
| Target model time | 7,200 s |
| Final model time | 7,205.25 s, the first normal timestep boundary after the target |
| Elapsed wall time | 136.83 s, including test instrumentation and normal output work |
| Executed steps | 1,225; all 1,225 had an active domain |
| Numerical scans | 26 scans covering 203 distinct host/GPU state and carried arrays per scan |
| Non-finite arrays found | 0 |
| Native health failures / rollbacks | 0 / 0 |
| Checkpoints saved | 12 |
| Adaptive timestep | 4.75 to 6.0 s; six changes |
| Largest sampled absolute vertical wind | 92.55 m/s |
| Maximum horizontal / vertical CFL observed at native evaluation points | 0.501 / 1.105 |
| Final horizontal / vertical CFL | 0.370 / 0.714 |
| Minimum sampled water-vapour mixing ratio | 0 kg/kg |
| Frames / complete Level II volumes | 120 / 48 |
| Level II validation | All 48 files decoded; no pending export jobs |

The timestep controller reduced the step from 6.0 to 4.75 s during the stronger
updraft phase, then increased it as conditions eased. Its vertical CFL briefly
reached 1.105 against the existing 1.1 target before adjustment. The test retained
the original adaptive-step rules, watchdog cadence and recovery thresholds.

Extra scans ran on the simulation thread about every five model minutes and at
shutdown. They checked both normal state arrays and carried restart/scratch fields
for finite values. The native watchdog continued running at its normal cadence.
The reported vertical-wind peak is a sampled value, not a maximum over every cell
at every step.

The first instrumentation attempt stopped on a host-array address bookkeeping
error. Correcting the monitor required no model changes. The completed run and
its numerical results above use the corrected monitor.

## Artifacts and reproduction

- [Machine-readable result](../output/two-hour-test/20261029-204400/result.json): settings,
  source hashes, full sample telemetry, timestep changes and engine events.
- [Simulation log](../output/two-hour-test/20261029-204400/simulation.log).
- [Completed run folder](../output/two-hour-test/20261029-204400/run/): settings,
  saved state and KTLX Level II exports.
- [Verification harness](../output/two-hour-test/run_test.py).

Run again from the project directory:

```powershell
& 'runtime/venv/Scripts/python.exe' output/two-hour-test/run_test.py
```

The harness writes each attempt to a new timestamped folder under
`output/two-hour-test/`, separate from normal user runs. It leaves model arithmetic
and safeguards unchanged. This finite test establishes the observed behavior for
this case; other soundings, grids, physics suites and refinement configurations
still need their own tests.

## Everything improved from the original version

### CUDA and transfer work

- **Boundary relaxation:** launch threads over nonoverlapping border strips rather
  than over the whole 3-D field. Preserve the original arithmetic, staggered-field
  checks, selective open sides and full-grid fallback for wide rims.
- **CFL transfers:** queue the original three reductions and read their results in
  one transfer per patch instead of synchronizing for each scalar. Keep the original
  reductions and timestep decisions.
- **Fused map encoding:** combine scaling, offset, round-to-even, clipping, masking
  and conversion into one elementwise kernel. Disable multiply/add contraction so
  half-integer boundary codes retain their original values. Preserve the CPU path.
- **Map and swath transfers:** transfer nine same-shaped map products together and
  transfer the two swath products together, reducing each group to one host transfer.
- **Less redundant work and temporary storage:** reuse the composite-reflectivity
  maximum, remove intermediate full-size floating-point encoding arrays and keep
  packed byte planes contiguous. The solver's 3-D memory layouts stay unchanged.

### Radar and output pipeline

- **Radar display reuse:** use existing REF, ZDR, RHO, VEL and SW export codes when
  their layout and codec match the display. Retain the original storm-relative
  velocity calculation and the extended-range fallback.
- **Scan schedules:** cache invariant sweep offsets and volume duration instead of
  rebuilding them during simulation steps. Preserve their numerical values.
- **Frame compression:** compress private host snapshots on one CPU worker with at
  most two pending snapshots. Publish complete frames in order, drain on stop and
  propagate errors. GPU work remains owned by the simulation thread.

### User interface and editing

- **Raster drawing:** copy packed RGBA pixels rather than assign four channels per
  pixel. Preserve the original image bytes and transparency.
- **Hodograph brush:** enable the existing 1 km cosine brush by default, so nearby
  wind levels follow the dragged point with decreasing influence. Setting the brush
  to zero still edits one level.
- **Stable dragging:** freeze hodograph autoscaling while dragging and resume it
  when the drag ends or is cancelled.
- **Color-table memory:** remember choices per compatible product family, including
  imported tables and explicit default selections, when switching products.
- **Palette units:** include the product family in the converted-table cache key,
  preventing a table previously used for reflectivity from bypassing velocity-unit
  conversion.

### Branding, compatibility and proof

- **OARHT name:** update visible application labels, browser titles, generated
  labels, project documentation and the launcher. Add `OARHT.cmd` and
  `python -m oarht serve`.
- **Compatibility:** preserve implementation imports, environment
  and preference keys, shared runtime location and both earlier setup formats.
  Write new setups using `oarht-setup`.
  The redundant old forwarding launcher was removed after this test at the user's
  request; use `OARHT.cmd`.
- **Regression coverage:** add 15 Python tests and eight Node tests covering the
  changed paths. Earlier matched before/after runs also preserved all 94 checked
  state arrays, frame payloads and Level II volumes bit for bit. Independent reviews
  found no actionable issues.

## Measured component improvements

These numbers come from the earlier before/after component benchmarks on this PC,
not from the two-hour stability run. They do not combine into a whole-app speedup.

| Component | Before | After | Local speedup |
| --- | ---: | ---: | ---: |
| Boundary relaxation | 0.2582 ms | 0.1089 ms | 2.37x |
| Raster pixel-copy loop, Node benchmark | 1.7133 ms | 0.4516 ms | 3.79x |
| Nine map products | 2.0406 ms | 1.3008 ms | 1.57x |
| Radar export plus display encoding | 3.2640 ms | 2.2428 ms | 1.46x |
| CFL evaluation | 0.2217 ms | 0.2141 ms | Small, timing-sensitive improvement |

Earlier complete-run comparisons varied around the baseline, so a reliable overall
speedup has not been established.

CUDA Graphs remain disabled: the capture experiment conflicts with a mandatory
synchronous device-to-host health check. The model's equations, precision, physical
coefficients, scan cadence and numerical safeguards were preserved. Full CPU-kernel
simulation and visual browser validation remain unverified in this environment.
The checkout has no Git remote, so no hosted repository rename was possible.

See [the first optimization results](optimization-results.md) and
[the OARHT optimization results](oarht-results.md) for the earlier benchmark and
equivalence evidence.

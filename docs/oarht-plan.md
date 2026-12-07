# OARHT: measured optimization without changing the atmosphere

Use OARHT as the product and project name. Introduce `OARHT.cmd` and
`python -m oarht`; keep the Python implementation namespace,
shared runtime location, preference keys and setup import formats compatible.
The workspace has no Git metadata or remote, so a hosted repository cannot be
renamed here. Do not move the active workspace or the multi-GB runtime.

Preserve equations, precision, operator order, physical coefficients, CFL limits,
scan schedules, forecast timestamps, checkpoint decisions and watchdog cadence.
GPU work stays on the simulation thread; background workers receive immutable
host snapshots. No new dependency, relaxed safety check or new physics parameter.

## Work

- [x] Rebrand visible UI, launchers, generated labels and project documentation;
  verify imports of existing saved setups and the OARHT launcher.
- [x] Prototype CUDA Graph capture in a disposable process. Retain a production
  graph path only if it preserves array addresses, Python state, adaptive steps,
  physics scheduling and recovery, and beats the existing path.
- [x] Test and benchmark fused product encoding with floating-point contraction
  disabled and exact rounding/masking equivalence. Batch same-shaped codes into
  one host transfer and avoid repeated reflectivity reductions.
- [x] Trace radar work and cache invariant scan schedules. Reuse already encoded
  Level II moments for the display where the formats agree, preserving SRV and
  range-folding behavior. Do not reuse stale atmospheric fields.
- [x] Move frame compression off the GPU thread with bounded pending work and
  ordered publication, preserving complete-frame visibility and stop/error drain.
- [x] Check CPU paths, regression tests, solver equality, watchdog restoration and
  actual radar/frame/Level II output. Measure before/after and record rejected
  experiments and environment limits. Request an independent final review.

Original sources for this pass live under `output/oarht-baseline/`.

## Decisions and outcome

- Remove the redundant `ARHT-MODEL Viewer.cmd` forwarding launcher at the user's
  request after verifying `OARHT.cmd`. Keep the required implementation and runtime.
- The default warmed Thompson timestep rejects CUDA stream capture at a synchronous
  device-to-host transfer. Keep the health check at its existing cadence; do not
  enable graph replay or defer scheme health reporting.
- Reuse the existing Python implementation package through the new public entrypoint
  rather than load duplicate solver/backend state under two namespaces.
- Keep GPU radar generation on the owning simulation thread. A second GPU reader
  would require synchronized device snapshots of mutable solver arrays. Move only
  compression of owned host snapshots to a bounded worker.
- Preserve radar-field refresh times. Deduplicate output encoding and invariant
  schedules rather than serve stale atmospheric fields.
- Component speedups are measurable, but complete-run timings vary around the
  baseline. Do not claim an end-to-end speedup.
- Independent read-only review found no actionable correctness issues. See
  [the results](oarht-results.md) for proof and limits.

# Domain limit and memory pass (2026-10-31)

No solver arithmetic, timestep/CFL rule, watchdog, rollback or nest coupling changed. Pre-pass sources
for the merge are in `output/v17-merge-baseline/`; this pass edits only bookkeeping and output paths.

## Domain size limit

The 1000 km cap on the fixed domain and maximum patch size and the 2400 km cap on the hurricane domain
are removed in the UI and backend. The minimums stay (48 km and 200 km). The GPU memory budget still decides
what fits (`VRAM_SHARE` of the card): a domain larger than that waits for memory instead of
spilling into shared system RAM, where Windows runs the model ~100x slower.

## Measured VRAM use (2 km, 160x160x50 patch, default Thompson aerosol-aware, no suite)

About 955 B/cell in use. gpuwm state and scratch use about 560 B/cell. Thompson lookup tables use
~360 MiB once per process, not per cell. Twenty driver tendency arrays (PBL/radiation/cumulus,
~80 B/cell) are exactly zero without a suite. gpuwm allocates them and its health checks reference them,
so they are left alone; removing them would need an installed-core change.

## Changes

| Item | Change | Evidence |
| --- | --- | --- |
| Radar fields | The previous set is released before a refresh builds the next one (not two sets on the GPU at once). `zh`/`zv`/`rz` are dropped after `finish()` (sampling reads their logs), and `T` is not kept. | Radar runs write Level II volumes as before; suites pass. |
| Stopped runs | `Engine.release_gpu` also drops the rollback checkpoint (host copies of every patch), the large-scale checkpoint and edge/keep weights; a radar's unfinished volume is dropped. Paused runs do not take this path. | 187 MiB -> 0 (3 km hurricane), 53 MiB -> 0 (2 km); `ReleaseTests`. |
| Level II encoding | Records are compressed as they are produced, at most `_IN_FLIGHT` at a time. | Byte-identical on 3 real 19-sweep volumes; peak 136 -> ~85 MiB per volume. |
| Synoptic diagnostics | Cached wind/w/cloud slices are copies, not views of the 29-field stack. | Real world: values equal, evicted 4 MB snapshot freed while its diagnostics stay cached. |
| HRRR/ERA5 cache | Eviction kept every hour (25 instead of 5); fixed in one shared helper. | `test_forecast_cache`. |

## Deferred

- Nest boundary strips built directly: changes nest coupling inputs. Needs exact comparisons of staggered
  fields, corners, timing and recovery before it is safe.
- Second Codex list. Reuse of swath/frame diagnostics (output only, saves one UH pass per frame) and
  dropping the CPU products copy are safe but too small to justify. Patch-restore staging and CPU dispatch/chunk
  tuning touch the rollback path and CPU solver scheduling. Fusing radar noise was already tried and
  reverted (not bit-identical on CPU).
- No new GPU speed change: no safe candidate beyond those already recorded in AGENTS.md.

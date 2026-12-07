# ARHT-MODEL Viewer 3.0 merged into OARHT (2026-11-03)

The 2.0 to 3.0 changes were three-way merged into OARHT (base: `D:\ARHT-MODEL Viewer 2.0.zip`, theirs:
`D:\ARHT-MODEL Viewer 3.0.zip`). OARHT's pre-merge sources are in `output/other/v30-merge-baseline/`.
3.0 still pins the same gpuwm and requirements as 2.0, so the core is unchanged.

## Imported from 3.0

- Tornado zoom: `arhtmodelviewer/tornado.py`, `nest.VFineEnv` (own vertical levels), nest pins
  (`Nests.pins`, `manage_pins`), `Engine.tornado_box` / `tornado_clear`, `/api/run/tornado`, `/tornado/detail`,
  `/tornado/remove`, the toolbar's **Tornado zoom**, detail dropdown, **Tornado 3-D** and **✕ zoom**.
- GPU memory: `Engine._measure_memory`, `gpu_room`, `nest_cell_bytes`, `recover_memory`; `Nests._room_for`
  (refuses a nest that would not fit); the sim loop's out-of-memory recovery (drop the biggest nest, roll back,
  go on).
- Moving by hand: `Engine.move_patch` / `release_patch` / `move_nest` / `add_nest`, `Nests.move` / `add_on`,
  `/api/run/patch/move`, `/patch/release`, `/nest/move`, `/nest/add`, the **Move** tool, a held patch's
  **Follow** button.
- Nests: hydrometeors in through their edges, nest-resolution map products (`Simulation._frame_nests`), aim
  `LEAD` s ahead of the storm, `nest.Rotation` (the engine's size-limited patch keeps its best-ranked storms).
- Radar: `wet_rimed_ice` (Morrison wet graupel and hail), DOWs (`_dow_cuts`, clean sweeps without debris
  balls via `clean_box` / `without_debris`), `gr2sites.set_dow`.
- Clean merges of boundaries, environment, forcing, synoptic, volume, `web/js/map.js`, `web/js/volume.js`.

## Kept from OARHT (conflicts)

- **GR2Analyst latest data:** `polling.volumes` keeps OARHT's skip-ahead (each 20 s slot takes the newest
  volume made by then). 3.0's every-Nth thinning with `MAX_LAG` is not taken. Only 3.0's `since` parameter (a
  DOW's current deployment) is added.
- **Nest deletion:** `Nests.remove` / `excluded` (a deleted nest's storm gets no automatic nest again),
  `/api/run/nest/remove`, the Storms-list **Delete**.
- Nest placement: OARHT's merger-safe ownership, sustained handoff (`HANDOFF_*`, `tr.focus()` ranking),
  hurricane eye nest (`_manage_eye`), `PLACE_EVERY` 120 s and `REPLACE_FRAC` 0.18 (the handoff tests are timed
  on them). 3.0's `SWAP_RANK` take-over is not taken: the handoff does that job. 3.0's pieces were fitted in:
  only nests on storms (`_followers`) follow storms, `max_nests` counts only automatic ones (`_auto`), a
  hand-moved nest holds (`hold_until`), and placement aims ahead (`_aim`).
- Engine `_cfl`: one synchronization for the u, v and w maxima. A nest on its own levels (tornado zoom) skips w.
- Sim loop: 3.0's out-of-memory `try` wraps OARHT's step. OARHT's speed metering (`_speed.step`), hurricane
  cheap mode (no radar fields without radars) and "old fields first" (`fields_cache = None`) are kept. Nest
  map products get the same `radars` / `proj` / `only` options as patches.
- Radar: OARHT's fused hash / value-noise kernels (3.0's `_hash01_gpu` is not taken). OARHT frees `zh/zv/rz`
  after `finish`; 3.0's `clean_box` is built before that. `wet_rimed_ice` lives in `scheme_reflectivity`, so
  the maps' `model_reflectivity` gets it too.
- Server: the CPU default grid stays thread-based (3 km at 12+ threads, else 5 km), plus 3.0's built-in core
  (no suite) on CPU.
- `web/index.html`: no **Storm starts** box (OARHT's **Cell markers** do it).

## Added

- **Tornado box deletion from the Storms list:** a **Tornado zoom** row with **Delete**. The zoom's pinned
  nests are not listed as separate nests. `Engine.remove_nest` on a pinned nest clears the whole zoom instead of
  deleting one level (its pin would put it back) and bars no storm from a nest.

## Verification

- 123 Python tests (`unittest discover -s tests`) and 19 web tests pass. Test fixtures that build `Nests`,
  `Simulation` or nest items by hand got the attributes 3.0 added (`pins`, `mem_note`, `pin`, `hand`,
  `engine.nests`, and a `_room_for` stub next to the existing GPU allocation stub). New test:
  `test_tornado_zoom_nests_are_kept_apart_from_storm_nests_and_deleting_one_removes_the_zoom`.
- Every merged module imports in the runtime venv.

## Not verified

- No CUDA run yet: the user's ARHT-MODEL Viewer run held port 8830 and the GPU during the merge. Still to do: a
  1–2 km storm run with a tornado zoom placed, its detail changed and the zoom deleted (both ways), a hand nest
  move, a GR2Analyst poll, and a forced out-of-memory recovery (`ARHTMODELVIEWER_DEBUG_OOM_AT`).
- No browser check of the Move tool, tornado zoom drawing or the new Storms-list row.

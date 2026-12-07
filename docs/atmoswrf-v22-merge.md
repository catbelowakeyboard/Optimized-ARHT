# Atmos-WRF 2.0 - 2.2 merged into OARHT (2026-11-15)

Upstream `main` at **v2.2 (`7a2180e`)** was three-way merged into OARHT, file by file (`git merge-file`), with the
last merge's upstream commit `dfd642f` (`atmoswrf-merge.md`) as the base. That is 50 upstream commits, 72 files.
OARHT's pre-merge sources are in `output/other/atmoswrf-v22-merge-baseline/`. Requirements, constraints and the
gpuwm pin (2.9.2) are unchanged and nothing under `runtime/` changed, so the runtime shared with the Hurricane
Sandbox keeps its setup stamp. **The next merge's base is `7a2180e`.**

## Imported

- **Model fixes:** winds turned onto the map grid (`geo.Lambert.to_grid` / `to_earth`; METAR winds from true
  north); METARs failing at every run start; storms pushed out of shaped domains; missed tornadoes on 200 m grids;
  the map re-centred on far-off storms at launch (the run's notes say so).
- **Speed:** gpuwm's scheme health words are read once per nest step (`gpuwm.core.health_ledger`), not once per
  sub-step; the page's requests are let in between nest sub-steps (`Engine.yield_cb`).
- **Nest aim:** nests are centred on the storm's strongest near-ground rotation (`Rotation(low=True).peak_near`,
  `FOCUS_*`), 120 s ahead, instead of 240 s ahead of the updraft; a nest moved or added by hand goes where it was put.
- **Tornadoes and products:** tornadoes by vortex strength on 200 m and finer grids, resolved tornadoes rated on the
  model's own winds, the EF swath (`efswath.py`, product `efswath`), the vortex core (~10 / ~20 m) in the tornado
  zoom, a 2 Hz tornado 3-D view, simulated IR in every run with the College of DuPage table.
- **Environment:** sounding pockets (`pockets.py`), rectangular / elliptical / drawn fixed domains
  (`forcing.apply_shape`), southern-hemisphere storms (`env.cyc`: cyclonic positive everywhere).
- **Hurricane nests** (`eyenest.py`, Tropics tab), **AMD ROCm** (`backend.hip_compat`, `docs/AMD.md`; Setup.cmd
  says so when only an AMD card is found).
- **Chase mode 2.x:** the detailed OpenDrive world (`web/js/chase/world/`; three.js and earcut from jsDelivr, so it
  needs the internet like the map tiles do), clouds, rain, lightning, damage, gas stations, walking, sound, the
  four probe vehicles (`web/models/cars/probes/`, ~58 MB of `.glb`), a minimap you can drag, zoom and right-click,
  a start spot (inflow, close, or picked on a map), and a drive with no storm yet. Chase tab in the main page.
- **Restart on new code:** `/api/update`, `/api/update/restart`, `UPDATE_CODE` (76) in the supervisor.

## Kept from OARHT (conflicts)

- **Names:** every new "Atmos-WRF" string says OARHT (also the 3-D export and chase screenshot file names, which
  the last merge missed). `NOTICE` is upstream's (Apache-2.0 attribution, now with the car models' credits).
- **Defaults:** Coriolis and the steady environment stay off. The hurricane nest is off by default (`nest_dx` 0).
- **No size caps:** the domain width and height inputs, `domainKmY` and `fixed_km_y` take any size from 48 km, as
  OARHT's width already did (upstream caps them at 1000 km).
- **Nest placement:** OARHT's handoff and merger-ownership logic, its `REPLACE_FRAC` 0.18 / `PLACE_EVERY` 120 s and
  the hurricane eye nest (`EYE`) are kept; upstream's swap-by-rank and nearest-track fallback are not taken. Only
  the aim (`_aim(tr, low)`, one near-ground `Rotation` per check) and `_pin_label` came in. The eye nest is not
  placed on pins-only levels (tornado zoom, hurricane nests: `max_nests` 0).
- **Fixed domain with grid motion:** OARHT's `_move_with_domain` and rim hold stay; upstream's `_ride` is not taken.
  The shaped-domain margins (`_shaped`) apply to OARHT's storm holds too.
- **Products:** device-side encoding (`_encode_device`, `_host_products`) and only the products asked for; IR in
  every run goes through the same path. `products.updraft_helicity_03` takes the hemisphere sign and
  `nest.uh03_map` still calls it. Frames are still zipped off the run thread: the EF swath is packed only when it
  changed and zipped with the rest of the frame.
- **Radar display:** Level II code reuse (`exported`) kept; the storm-relative motion is now the grid's
  `env.storm_motion`, as upstream.
- **Server:** `_send(headers=)` takes a dict or (name, value) pairs. PIN sign-in still answers 401 before the
  bare-link redirect to chase mode. **Restart on new code is for this PC's browser only** (`Handler._may_restart`:
  loopback, not tunnelled): upstream used `_is_local`, which in OARHT also means a phone signed in with the control
  PIN, and a restart ends the run. `/api/update` says `restart` so other devices never get the note.
- **Chase mode:** OARHT's pointer events (touch, `pointerId`), touch controls and `body.driving` kept; upstream's
  minimap drag / zoom / right-click moved onto them.
- `tiles.py` user agent, `index.html` tornado zoom **Nest** option and `pcdash.js`, the speed estimate per step,
  the cyclone fix interval and **cheap** hurricane frames, the OARHT launcher's crash reports (an update restart is
  not a crash).

## Verification

- Python: 167 tests (166 before plus `test_only_this_pcs_browser_may_restart_on_new_code`); all pass except the 3
  `test_tornado_tracks` errors that failed before the merge too. The frame and radar test stubs got the new
  `efswath` and `env.storm_motion`.
- Web: 20 tests pass. Every `arhtmodelviewer` module imports; every `web/js` file passes `node --check`.
- Live on CUDA (port 8851): `/`, `/chase`, `/remote`, chase scripts and the probe models answer; a forwarded
  tunnel request to `/` gets 403; `/api/update` saw the changed code and `/api/update/restart` restarted the server
  onto it twice through the supervisor (no crash report).
- Run A (750 m, a 96 km **elliptical** fixed domain, one storm start, 4:1 refinement nests, Thompson + YSU suite):
  46 model minutes, no errors. The 188 m nest went onto storm 1 at 19 min and followed it; SVR and TOR warnings
  came out; frames carried `ir` (a plain run) and the other products; `efswath` answered "no product" (no tornado
  on the 188 m grid yet), which the page draws as an empty map with its legend.
- Run B (3 km hurricane mode, 600 km domain, a 45 kt seed low, hurricane nest 1 km / 150 km): the nest went onto
  cyclone 1 at 18 s, OARHT's eye nest stayed off that pins-only level, and turning it off and back on at 500 m /
  100 km from the page's API rebuilt it as 3 km -> 1 km -> 500 m. `ir`, `slp`, `wind10` and `sst` frames answered.
- One `RuntimeWarning: divide by zero` from `geo.Lambert` (unchanged code) showed once in the server log; its
  caller was not traced.

## Not verified

- No browser check of the new chase mode, vortex core, sounding pockets, drawn domains or the update note.
- No ROCm test (no AMD card), no tunnel test, no two-hour stability or speed comparison.
- The Hurricane Sandbox fork (`D:\Hurricane Sandbox`) does not have these changes.

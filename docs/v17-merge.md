# ARHT-MODEL Viewer 1.7 merged into OARHT (2026-10-31)

OARHT was forked from 1.6 (identical to `D:\ARHT-MODEL Viewer`). The 1.6 to 1.7 changes were
three-way merged into OARHT. OARHT's pre-merge sources are in `output/v17-merge-baseline/`.

## Imported from 1.7

- Hurricane mode: `arhtmodelviewer/hurricane.py`, `data/landmask/`, `web/js/tropics.js`,
  `web/js/irtable.js`. Also the Tropics tab, cyclone card, `/api/hurricane/sst`, `/api/run/cyclone`,
  and the `ir`, `sst`, `slp` and `wind10` products and palettes.
- Rectangular fixed domain (`EngineOptions.fixed_km_y`, `Engine.fixed_ny`) and cyclone hold
  (`Engine.hold_point`).
- All single-sounding runs with a steady environment: `Engine.spin_up` (20 min wind mixing,
  environment TKE) and `Engine._edge_tke`. **This intentionally changes normal-run results.** Earlier
  bit-for-bit benchmark snapshots describe pre-merge code. `spin_up` output matches 1.7 on the
  ARHT, CBN 2011-04-27 and OUN 1999-05-03 soundings.

## Conflict resolution

- `products.py`: hurricane products use OARHT's `_encode_device` and the single host transfer.
- `engine._follow_fixed`: cyclone hold first, then OARHT's `_move_with_domain`, then storm following.
  `_rim_hold` and `_move_with_domain` take the domain height, so a rectangular domain keeps its shape.
- `app.js`: 1.7's `packedToRaster` (shared with the Tropics SST preview) uses OARHT's packed RGBA copy.
  The `vel1km` radar query is kept. OARHT's **Cell markers** box replaces 1.7's duplicate **Storm starts**
  box; it also hides nudger paths, and seed vortices are never drawn as crosses.
- `sim.py`: the coarse-grid note and the hurricane notes are both kept. `colors.js`: both families of
  product mappings are kept.

## Verification

- 79 Python tests and 15 web tests pass (`output/v17-merge-python-tests.log`, `output/v17-merge-web-tests.log`).
  New tests: hurricane products in the single transfer, rectangular rescue keeps its size, and the
  cyclone hold takes precedence over requested domain motion.
- CUDA smoke runs: normal 2 km run with one storm, 20 model min, finite fields. Hurricane run at 3 km,
  624 x 480 km domain, 30 model min: finite, all 4 hurricane products, cyclone tracked (TD, 1013 hPa).
  `/api/hurricane/sst` returns a valid map.

## Not verified

- No full-length hurricane genesis run, CPU-backend hurricane run, nested hurricane run or browser check
  of the Tropics tab.
- No new two-hour benchmark of normal runs after the spin-up change.

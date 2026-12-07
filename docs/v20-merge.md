# ARHT-MODEL Viewer 2.0 merged into OARHT (2026-11-01)

The 1.7 to 2.0 changes were three-way merged into OARHT (base: `D:\ARHT-MODEL Viewer 1.7.zip`, theirs:
`D:\ARHT-MODEL Viewer 2.0.zip`). OARHT's pre-merge sources are in `output/other/v20-merge-baseline/`.
2.0 still pins gpuwm 2.9.2, so the core is unchanged; 2.0 has no performance changes.

## Imported from 2.0

- Terrain: `arhtmodelviewer/terrain.py`, `data/terrain/` (GMTED2010 30", lower 48), or an idealized ridge / hill.
  gpuwm `terrain_opt=1` base state, per-column rim targets, nest ground from the parent, radar beam blocking and
  ground clutter. Off in hurricane and synoptic runs; it fixes the grid to the ground.
- METARs: `arhtmodelviewer/metars.py`, `data/metar/stations.csv`, `web/js/metars.js`, `/api/metars`,
  `/api/metar`, `/poll/metars.txt` placefile (titles rebranded to OARHT).
- 3-D view: `arhtmodelviewer/volume.py`, `web/js/volume.js`, `/api/volume`, map tool **3-D view**.
- Storm starts as thermal clusters on a mesoscale lift (grids of 1.5 km or finer), ragged nudge shapes
  (forcing.py value noise), updraft tracks.
- **Behaviour change:** `steady_environment` defaults to off; runs without it spin up 30 min with ground
  friction (`Engine.spin_up(ground=True)`), which removes the patch-edge seams of uncapped soundings.
- GR2Analyst polling lists volumes at least 20 s apart (`polling.SPACING`).

## Conflict resolution

- `web/index.html`: the Warning colors panel and the METAR placefile hint are both kept. 2.0's
  **Storm starts** box is not added (OARHT's **Cell markers** box does it); the **3-D view** tool is.
- `web/js/app.js`: OARHT's Cell-marker storm starts, plus 2.0's rule that thermals are not drawn.
- `tests/web.test.cjs`: stubs for `Metar` and `Vol`.
- Several OARHT files are CRLF; merged with line endings normalized and restored.

## Verification

- 95 Python tests and 19 web tests pass.
- CUDA smoke run, flat ground, 2 km, one storm, 32 model min: finite fields, max w 63 m/s, 72 METAR
  stations, 3-D view volume built.
- CUDA terrain runs, 2 km, one storm, ~31 model min each: an 800 m hill and real GMTED2010 terrain (357 m sounding
  ground, OUN). Finite fields, max w 65 / 64 m/s, 74 METAR stations, 3-D view volume built.

## Not verified

- No browser check of the 3-D view, METAR plots or terrain controls; no nested or radar-clutter check over terrain.

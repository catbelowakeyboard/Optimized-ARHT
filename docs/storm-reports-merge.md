# Storm reports from the "Atmos-WRF 2.1 slim" zip (2026-12-03)

Source: `D:\Atmos-WRF2.1slim.zip`. Despite its name it holds an unreleased **Atmos-WRF 2.3** (CHANGELOG at its top).
Upstream's newest release is still v2.2 (`7a2180e`), so the base for this comparison was v2.2.

## Taken (the storm report features)

| What | Where |
|---|---|
| `reports.py`, `rotation.py`, `swath.py`: copied unchanged (so a later upstream 2.3 merge stays trivial), but for one fix in `reports.py` `storm_reports`: `r.get("storm")`, since 2.3's wall / funnel cloud reports have no storm id and broke every reports update (no hail, wind or tornado reports) for 30 minutes after each one. `swath.py` is only a dependency: reports read its EF-wind width model. The EF swath polygons, KML and the rest of it are not wired in. | `arhtmodelviewer/` |
| The rotation search and the reports step after each tornado-track update; `tornado_reports` and `storm_reports` in the run's state | `sim.py` `_reports_step` |
| Spotter reports make warnings observed: a model tornado nobody has reported is now *radar indicated* (no PDS until it is seen); hail ≥ 1 in or gusts ≥ 58 mph reported near a storm make its SVR observed (a new warning, ranked above a plain SVR). The reports also raise the storm's warned hail and wind. SOURCE names the reporter. | `warnings_auto.py` `_assess`, `_product`, `_source` |
| Report photos from the 3-D view (`GET`/`POST /api/reports/photo`, JPEG checked, 3 MB cap) | `server.py`, `volume.js` `snapshot()` |
| Map icons, cards and the five switches (tornado, hail, wind, wall cloud, funnel cloud), under a **Reports** menu in OARHT's own map bar (2.3's Layers-menu toolbar redesign was not taken) | `app.js`, `index.html`, `style.css` |
| Tests | `tests/test_reports.py` (unittest form), `tests/test_warnings.py` |

## Left out of 2.3 (not storm reports)

EF swath polygons on the map / in 3-D and their KML/GeoJSON export, the USA map in the tornado list, rotation icons
(the finder runs, its icons are not drawn), tornado zoom tracking modes and auto detail, the physics advisor, the
Layers-menu toolbar, 2.3's warning polygon shapes and state-line following, its right-click warning text, the
broadcast overlay, its tornado-emergency rule, survey changes, the tighter radar TVS core, the slim terrain format.

## Done alongside (asked for in the same session)

- Warnings: polygons snapped to county lines and kept off each other, NWS WarnGen text (`counties.py`,
  `data/nws/counties.npz` from the NWS AWIPS shapefiles `c_16ap26` / `w_16ap26`, `tools/build_nws_counties.py`).
- Lightning placefile `/poll/lightning.txt` (`lightning.py`).
- The reports in GR2Analyst: `/poll/reports.txt` as local storm reports, icons `/poll/report-icons.png` (`lsr.py`).

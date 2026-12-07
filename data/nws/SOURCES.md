# `counties.npz`: the NWS's counties and offices

Public domain (US Government work). Rebuild with `tools/build_nws_counties.py` (its docstring has the command).

| Source | Download | MD5 |
|---|---|---|
| NWS AWIPS counties, valid 16 April 2026 (`c_16ap26`) | https://www.weather.gov/source/gis/Shapefiles/County/c_16ap26.zip | 734d75df3791bdc0cbb29fd6ed75a387 |
| NWS county warning areas, valid 16 April 2026 (`w_16ap26`) | https://www.weather.gov/source/gis/Shapefiles/WSOM/w_16ap26.zip | b8614c30e80d68b7ccb74ff599c57c39 |

Outlines thinned to 0.002° and kept as integer 1e-5° steps; per county its state, name, FIPS, office (first CWA),
time zone letter(s) and FE_AREA; per office its id, city and state.

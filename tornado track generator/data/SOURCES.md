# Places

`places.csv.gz` (name, state, lat, lon, pop, kind) is built by `..\fetch_places.py`:

- **town**: OARHT's `data\cities.csv`, US Census Bureau incorporated places with their population (public domain).
- **cdp** and **hamlet**: [GeoNames](https://www.geonames.org/) US populated places (`US.zip` from
  https://download.geonames.org/export/dump/, downloaded 2026-11-05), licensed under
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Places with a GeoNames
  population are mostly Census-designated places; those without one are named hamlets and communities (pop 0).
  Places that duplicate a town are left out.

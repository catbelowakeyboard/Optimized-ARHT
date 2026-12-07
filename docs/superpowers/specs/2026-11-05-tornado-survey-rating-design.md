# Tornado track generator: NWS-style survey rating (project 4 of 4)

Date: 2026-11-05. Status: approved in conversation, awaiting written-spec review.

Order of the four generator projects: **4 (this) → 1 damage paths and indicators on the map → 2 playback →
3 export**, then a bug-test pass over all of them.

## Goal

Rate every tornado the way a National Weather Service survey does: by the damage it left on what it hit. Each
tornado gets synthetic damage indicators (DIs) along its path, wherever land use and towns say there is something
to damage. Its rating is its highest DI. A tornado that hit nothing is rated (E)FU. The model's true strength is
kept and shown next to the survey rating.

User decisions:
- The survey decides the rating, even below the model's true strength or (E)FU (chosen over "model decides").
- Better town data for the generator only, separate from the sim; small towns such as Greensburg, KS named when
  zoomed in.
- Higher-rated DIs carry more detail (designed and drawn in project 1; this project produces the data).
- DI icons: the NWS Damage Assessment Toolkit triangles the user supplied (`EF*damageindicator.png`), redrawn as
  sharp vectors **without outlines**, in their own colours (EFU #9c9c9c, EF0 #00ffc5, EF1 #55ff00, EF2 #ffff00,
  EF3 #e69800, EF4 #e60000, EF5 #a80084). Drawing them is project 1.
- Track look reference: `track reference.png` (the track only, not its base map). Used in project 1.

## Out of scope

Drawing DIs, path widths or contours on the map (project 1), playback (2), export (3). No change to OARHT's sim,
`cities.csv` or `arhtmodelviewer/`.

## 1. True strength along the path

`survey.py` gives every tornado a strength profile: a list of (t, x, y, wind m/s) along its drawn path.

- **The model's tornadoes** (`state.json` `tornado_tracks`): each 30 s point carries an EF value (`pts[i][3]`).
  It becomes a wind inside that EF band: placed in the band by the tornado's recorded `wind` relative to its
  peak band (the peak point gets the recorded wind clipped to the band, others the band's midpoint scaled the
  same way). A 3-point running median removes one-sample blips. The peak of the profile never exceeds the
  model's own peak EF band.
- **UH-only tornadoes:** per minute, the larger of the EF from `EF_UH03` (0-3 km UH, grid-scaled) and from
  `EF_WIND` (lowest-level wind), as a wind inside that band, capped at `UH_ONLY_MAX_RATING` (EF1). Same smoothing.
- Older runs whose points have no per-point EF: the tornado's peak band is used flat along its path.
- The profile is sampled onto the drawn path (`Tornado.path()`) by time.

The tornado's **true rating** is the EF of the profile's peak. It is what `Tornado.rating` is today.

## 2. Path width and the wind across it

- Width follows the strength at that point, from real-tornado climatology (median widths by rating, roughly:
  EF0 ~40 yd, EF1 ~100 yd, EF2 ~200 yd, EF3 ~400 yd, EF4 ~700 yd, EF5 ~1000 yd), multiplied by a per-tornado
  factor (lognormal, sigma ~0.5, so some EF2s are a quarter-mile wide) and a slow along-path variation of ±25 %.
- Across the path the wind falls from the core value at the centreline to the EF0 threshold (65 mph) at the edge,
  with a modified-Rankine shape. A DI's felt wind = core wind at its along-path position × that falloff at its
  distance from the centreline. Outside the half-width: no damage.
- `width_yd` per path point is stored for project 1.

## 3. Placing damage indicators

Points are sampled in a corridor (the path's full width) with a Poisson process. Density per km² depends on what
is there:

| Land (MODIS category, `arhtmodelviewer.landcover`) | Structures / objects |
| --- | --- |
| Urban (13), and within a town's radius (radius and density grow with population) | One- and two-family homes (most), manufactured homes, small retail, strip malls, metal buildings, warehouses; an elementary school or larger buildings only in towns above set populations |
| Forest (1-5), woody savanna and mosaics (8, 14) | Hardwood / softwood trees (by forest type), a few rural homes |
| Cropland (12), grassland (10), savanna (9) | Farmsteads (home + outbuildings in small clusters), power poles; transmission towers along occasional lines |
| Shrubland, barren, wetland (6, 7, 11, 16) | Sparse poles and outbuildings |
| Water (17, 21), snow (15) | Nothing |
| Hamlets from the places file | A small cluster of homes and outbuildings |

Mobile-home share is higher in rural and small-town settings. Densities are constants at the top of
`survey.py`.

Indicator types used (from the official EF-scale list of 28 DIs): SBO small barns/farm outbuildings, FR12 one- or
two-family residences, MHSW single-wide and MHDW double-wide manufactured homes, SRB small retail building, SM
strip mall, ES elementary school, MBS metal building systems, WHB warehouse, ETL transmission line towers, FSP
free-standing poles, TH hardwood trees, TS softwood trees. Each has its degrees of damage (DOD) with expected,
lower-bound and upper-bound wind, **transcribed from the official EF-scale tables (Texas Tech 2006 / SPC) and
checked against that source during implementation**. Each DOD keeps its official short description for
project 1's cards.

## 4. Damage and the survey rating

- Each placed object gets a strength drawn uniformly within each DOD's lower-upper bounds (monotone across
  DODs). The DOD recorded is the highest one whose drawn threshold the felt wind exceeds. Objects with no DOD
  reached are not recorded (as in the Damage Assessment Toolkit).
- The survey records each DI at its DOD's **expected** wind, which gives its EF. That is how surveys work, and it
  can sit above or below the felt wind.
- **Rating = highest DI EF; no DI → (E)FU.** A survey rating is never above the tornado's true rating: a DI whose
  expected wind would rate above the true peak is recorded at the true peak's upper wind bound instead. The
  survey shouldn't invent a stronger tornado than the model made.
- Each DI record: `type` (DI code), `name`, `dod`, `dod_text`, `wind_mph` (expected), `lower_mph`, `upper_mph`,
  `ef`, `x`, `y`, `t` (time the tornado passed), `dist_m` from the centreline, `rating_point` (true for the
  DI(s) that set the rating), `place` (nearest town/hamlet, distance, direction).

## 5. Town data (generator only)

- `tornado track generator/data/places.csv.gz`, columns name, state, lat, lon, pop, kind (city/town, CDP,
  hamlet). It is built by `tornado track generator/fetch_places.py`:
  - the sim's `data/cities.csv` (Census incorporated places with population), as the base;
  - GeoNames `US.zip` populated places (feature class P), added where not already present within ~2 km under the
    same name: Census-designated places and named hamlets (pop 0 when GeoNames has none). GeoNames is CC-BY 4.0,
    credited in `tornado track generator/data/SOURCES.md`.
- Missing file → fall back to `cities.csv` with a printed warning.
- **Labels:** cities everywhere on the map; near the tracks, every place. Population thresholds fall as the map
  zooms in, down to every incorporated place (Greensburg, KS, pop 739) and then hamlets at the closest zoom,
  in smaller, dimmer text. The closest zoom is extended if needed for hamlet level.
- Track descriptions (`_place`, towns passed) use every incorporated place and CDP, and hamlets within a short
  distance of the track. They no longer need 1,000+ people.
- HTML size: labels for all places only in a bounded box around the tracks. Checked on the busiest saved run.

## 6. Changes to existing code

- New `tornado track generator/survey.py`: DI tables, strength profile, width/falloff, placement, damage,
  rating. No map code.
- `tornado_tracks.py`:
  - after `tornadoes()`, runs the survey per tornado;
  - `Tornado` gains `true_rating`, `profile`, `dis`;
  - `rating` becomes the survey rating (precursor logic, storm counts, outbreak summary and colours use it as
    today);
  - `summary()` passes `true_rating`, `dis` and `width_yd` into the page data (project 1 draws them);
  - the click account adds one sentence comparing the two ratings, e.g. "The model's winds reached EF3; the
    survey found EF2 damage, the strongest at a home near Greensburg." The EFU wording is "hit nothing that
    could be rated";
  - places come from the new file.
- `tests/experiment.py`: new columns: survey vs true rating (same / lower / EFU shares), DIs per tornado.
- README: the method and the places file.

## 7. Determinism and errors

- Every random choice is seeded from the run ID and the tornado's start (t, x, y), not its rating. The same run
  always gives the same survey.
- No land use available → urban/town density from places only, open land as cropland. Each fallback is printed
  once.

## 8. Testing

New `tornado track generator/tests/test_survey.py` (unittest):
- DI tables: DOD bounds rising, lower ≤ expected ≤ upper for every DOD.
- Falloff: monotone from centreline to edge, EF0 threshold at the edge.
- Nothing is placed on water.
- An open-country path where nothing is placed gives (E)FU.
- A strong core through a dense town gives a survey rating within one category below the true rating, never
  above it.
- The same seed gives identical DIs. The rating equals the highest DI.
- Places: Greensburg, KS is in the label data at the closest zoom and appears in a description of a track that
  passes it.

Also: `experiment.py` over all saved runs (table shown to the user before project 1 starts), and the HTML size
of the busiest run's map.

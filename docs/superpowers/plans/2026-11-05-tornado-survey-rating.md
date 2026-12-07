# Tornado survey rating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rate each generated tornado by synthetic NWS-style damage indicators placed from land use and towns, and give the generator its own fuller places data (small towns and hamlets).

**Architecture:** A new `survey.py` takes one tornado's strength profile, path widths and the land/places around it, and returns its damage indicators and survey rating. A new `places.py` loads the generator's own places file, which `fetch_places.py` builds. `tornado_tracks.py` gets one pipeline function, `analyse(state)`, used by both the map and the console summary. It runs detection, then the survey, then precursor assignment.

**Tech Stack:** Python 3.13 (OARHT's `runtime/venv`), numpy, the existing `arhtmodelviewer.geo` / `arhtmodelviewer.landcover`, unittest. The page is plain JS inside `PAGE`.

**Spec:** `docs/superpowers/specs/2026-11-05-tornado-survey-rating-design.md`

All paths below are relative to `D:\.Optimized Model\tornado track generator\` unless they start with `..`.
Test command (from that folder): `..\runtime\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`

## Global Constraints

- No changes to `..\arhtmodelviewer\`, `..\data\cities.csv` or the sim. The generator only reads them.
- This folder has no git. Before Task 1, copy `tornado_tracks.py`, `README.md` and `tests\experiment.py` to `..\output\other\survey-baseline\` and don't commit anything. Every "commit" step below means: run the full test command and confirm it passes.
- Winds inside `survey.py` are in **mph**. EF bands (mph): EF0 65-85, EF1 86-110, EF2 111-135, EF3 136-165, EF4 166-200, EF5 201+ (upper bound 230 for interpolation). Below 65: no damage.
- Ratings as ints -1..5 inside `survey.py` (-1 = (E)FU). `tornado_tracks.RATINGS[ef + 1]` converts.
- Every random choice is seeded with `random.Random(f"{run_id}:{t0:.0f}:{x0:.0f}:{y0:.0f}")` (the tornado's first point), never with its rating.
- DI icon colours (project 1 uses them; store as `survey.DI_COLORS`): EFU #9c9c9c, EF0 #00ffc5, EF1 #55ff00, EF2 #ffff00, EF3 #e69800, EF4 #e60000, EF5 #a80084.
- A survey rating is never above the true rating.
- GeoNames is CC-BY 4.0. Credit it in `data\SOURCES.md`.

## Review Focus

1. A path partly outside the MODIS land-use box (Canada, Mexico, offshore). `category()` gives no usable class there, so treat it as cropland and don't crash. Test in Task 4.
2. A one-point or zero-length path (a 1-minute model tornado). The survey must still place DIs in a small disc and return a rating. Test in Task 4.
3. A long violent track through a city producing thousands of DIs. Cap at `MAX_DI`, keep every rating-setting DI, and stop the HTML from blowing up. Test in Task 4, size check in Task 6.
4. `places.csv.gz` missing. Fall back to `cities.csv`, warn once, and still build the map. Test in Task 3.
5. A hamlet nearer the track than a real town. Descriptions shouldn't say "near X" for a farm crossroads 20 mi away. Only hamlets within 5 km count. Test in Task 5.

---

### Task 1: Damage-indicator tables

**Files:**
- Create: `survey.py` (tables and EF helpers only in this task)
- Test: `tests\test_survey.py`

**Interfaces:**
- Produces: `DOD(n:int, text:str, expected:float, lower:float, upper:float)` (frozen dataclass, mph); `DIS: dict[str, tuple[str, tuple[DOD, ...]]]` (code → (name, DODs)) for the 12 codes SBO, FR12, MHSW, MHDW, SRB, SM, ES, MBS, WHB, ETL, FSP, TH, TS; `EF_LOWER = (65, 86, 111, 136, 166, 201)`; `ef_of(mph: float) -> int` (-1 below 65); `band(ef: int) -> tuple[float, float]` ((65, 85) … (201, 230)); `DI_COLORS: dict[int, str]` keyed -1..5.

- [ ] **Step 1: Write the failing tests** `TableTests` in `tests\test_survey.py` (insert `HERE.parent` on `sys.path`, `import survey`):
  - `test_twelve_codes_present`: `set(survey.DIS) == {"SBO","FR12","MHSW","MHDW","SRB","SM","ES","MBS","WHB","ETL","FSP","TH","TS"}`.
  - `test_bounds_ordered`: for every DOD, `lower <= expected <= upper`. Within a DI, `n` runs 1, 2, … and `expected` doesn't decrease.
  - `test_fr12_matches_official`: FR12 DOD 1 is `(65, 53, 80)` and its last DOD is `(200, 165, 220)`. These are the official values; confirm them in Step 3 and fix the test if the source differs.
  - `test_ef_of`: `ef_of(64.9) == -1`, `ef_of(65) == 0`, `ef_of(110) == 1`, `ef_of(111) == 2`, `ef_of(250) == 5`.
- [ ] **Step 2: Run them.** Expected: FAIL (`No module named 'survey'`).
- [ ] **Step 3: Implement the tables.** Transcribe every DOD (number, official description, expected, lower bound, upper bound) for the 12 DIs from the official EF-scale pages: `https://www.spc.noaa.gov/efscale/ef-scale.html` and its per-DI pages. Fetch them; don't use memory. Put a comment above `DIS` with the source URL.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run the full test command.** Expected: all pass.

### Task 2: Strength profile, widths and falloff

**Files:**
- Modify: `survey.py`
- Test: `tests\test_survey.py`

**Interfaces:**
- Consumes: Task 1 `band`, `ef_of`.
- Produces:
  - `profile(pts: list, model: dict | None, path_km: list, uh_ef: Callable[[list], int]) -> np.ndarray` with shape (n, 4): t, x_m, y_m, core_mph, one row per path point.
  - `widths_yd(prof: np.ndarray, rng: random.Random) -> np.ndarray`
  - `felt_mph(core: float, dist_m: float, half_m: float) -> float`
  - constants `MEDIAN_WIDTH_YD = {0: 40, 1: 100, 2: 200, 3: 400, 4: 700, 5: 1000}`, `CORE_FRAC = 0.2`.

`profile` rules:
- **Model tornado** (`model` given): smooth the per-point EF (`model["pts"][i][3]`, or `model["ef"]` when a point has no 4th value) with a 3-point running median. Get `frac = clip((wind_mph - lo)/(hi - lo), 0, 1)`, where `wind_mph = model["wind"] * 2.23694` and (lo, hi) is the band of `model["ef"]`. Each point's core is `lo_i + frac * (hi_i - lo_i)` for its own band. Path = model points.
- **UH-only tornado:** per point, `uh_ef([p])` gives its EF; core = the point's wind in mph clipped to that band, or the band midpoint if the wind is outside it. 3-point median on EF first. `path_km` comes from `smooth_path`; give each path point a time by its share of the cumulative distance between t0 and t1, and its core by linear interpolation in time.
- A path with one point gives one row.

`widths_yd`: interpolate `MEDIAN_WIDTH_YD` on `ef_of(core)` plus the position in its band. Multiply by one per-tornado factor `clip(exp(rng.gauss(0, 0.5)), 0.35, 3.0)` and by `1 + 0.25 * sin(2π s / 5 km + φ)`, where s is the distance along the path and φ = `rng.uniform(0, 2π)`. Core below 65 mph gives width 0.

`felt_mph` (modified Rankine, r = dist/half):

```python
if r > 1: return 0.0
g = 1.0 if r <= CORE_FRAC else (CORE_FRAC / r - CORE_FRAC) / (1 - CORE_FRAC)
return 65.0 + (core - 65.0) * g
```

- [ ] **Step 1: Write failing tests** `ProfileTests`:
  - `test_model_profile_follows_point_ef`: model `{"ef": 3, "wind": 70.0, "pts": [[0,0,0,1],[30,500,0,2],[60,1000,0,3],[90,1500,0,3],[120,2000,0,1]]}` gives 5 rows; `ef_of(row core)` is `[1,2,3,3,1]` after the median (endpoints kept); the peak core is ≤ 165.
  - `test_blip_removed`: point EFs `[1,1,4,1,1]` all become EF1.
  - `test_uh_only_profile_times_monotone`: a 3-point UH track and a 10-point smooth path give times rising from t0 to t1.
  - `test_falloff`: `felt_mph(150, 0, 100) == 150`; the value at r = 1 is 65; at r = 1.01 it's 0; non-increasing on a grid of r.
  - `test_widths_deterministic_and_scaled`: same rng seed → same array; mean EF4 width > mean EF1 width.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** `profile`, `widths_yd`, `felt_mph` as above.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run the full test command.**

### Task 3: The generator's places data

**Files:**
- Create: `fetch_places.py`, `places.py`, `data\SOURCES.md`, `data\places.csv.gz` (built by running the script)
- Test: `tests\test_places.py`

**Interfaces:**
- Produces: `places.load() -> list[dict]` with keys name, state, lat, lon, pop (float, 0 for hamlets), kind (`"town"` | `"cdp"` | `"hamlet"`). Loaded once per process.

`fetch_places.py`:
- Downloads `https://download.geonames.org/export/dump/US.zip` (~70 MB) to `..\temp\geonames\` and deletes it when done.
- Base: `..\data\cities.csv` rows as kind `town`.
- From GeoNames `US.txt` (tab-separated: name col 1, lat 4, lon 5, feature class 6, code 7, admin1 10, population 14), add feature class `P` with codes in `{PPL, PPLA, PPLA2, PPLA3, PPLA4, PPLC, PPLL}` (lower 48 + DC only). Skip any whose casefolded name matches a base row in the same state within 3 km. Kind is `cdp` if population > 0, else `hamlet`.
- Writes gzip CSV with the header `name,state,lat,lon,pop,kind`.

`places.load()`: if `data\places.csv.gz` is missing, print `places: data\places.csv.gz not found, run fetch_places.py; using OARHT's cities.csv` once and return `geo.cities()` rows with kind `town`.

- [ ] **Step 1: Write failing tests** `tests\test_places.py`:
  - `test_greensburg_ks_present`: a row named Greensburg, state KS, pop 739, kind town, within 0.05° of 37.605, -99.290.
  - `test_has_hamlets_and_cdps`: at least 10,000 `cdp` and at least 50,000 `hamlet` rows.
  - `test_fallback_when_missing`: patch `places.PATH` to a missing file. `load()` returns rows that all have kind `town`, and the warning prints exactly once across two calls (clear the cache between them).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** `places.py`, `fetch_places.py` and `data\SOURCES.md` (Census via `cities.csv`; GeoNames CC-BY 4.0 with link and download date). Run `..\runtime\venv\Scripts\python.exe fetch_places.py`. It should print the row counts per kind.
- [ ] **Step 4: Run the tests.** Expected: PASS. If the hamlet/CDP counts fall short, report the actual counts rather than lowering the thresholds silently.
- [ ] **Step 5: Run the full test command.**

### Task 4: Placement, damage and the survey rating

**Files:**
- Modify: `survey.py`
- Test: `tests\test_survey.py`

**Interfaces:**
- Consumes: Tasks 1-2. `towns` entries as tuples `(x_m, y_m, pop, kind)` in the run's projection.
- Produces: `survey(prof: np.ndarray, widths: np.ndarray, rng: random.Random, cat_at: Callable[[np.ndarray, np.ndarray], np.ndarray] | None, towns: list[tuple], true_ef: int) -> tuple[list[dict], int]`, returning (DIs, survey EF -1..5). Each DI dict has keys: `type, name, dod, dod_text, wind_mph, lower_mph, upper_mph, ef, x, y, t, dist_m, rating_point`. `cat_at` takes projected x/y arrays (m) and returns MODIS categories (0 or out of range = unknown).

Constants (top of `survey.py`). Surveyed points per km²:
- `DENSITY = {"urban": 120, "forest": 30, "wooded": 18, "crop": 6, "grass": 3, "sparse": 1, "water": 0}`
- MODIS → group: 13 urban; 1-5 forest; 8, 14 wooded; 12, 9 crop; 10 grass; 6, 7, 11, 16, 18-20 sparse; 15, 17, 21 water; unknown → crop.

Towns:
- Town radius `0.6 km * (pop / 1000) ** 0.4` (at least 0.3 km), density there `max(DENSITY["urban"], 150)`.
- CDPs: the same.
- Hamlets: a 0.3 km radius at 25 /km².
- Where areas overlap, take the highest density.

Type mix (weights) per group:
- urban/town: FR12 60, MHSW 6, MHDW 4, SRB 8, SM 4, MBS 6, WHB 4, FSP 8; plus ES with weight 2 only in towns of pop ≥ 2,000.
- forest: TH 70 (TS 70 when the category is 1 or 3), FR12 10, FSP 10, SBO 10.
- wooded: TH 50, FR12 20, MHSW 8, SBO 12, FSP 10.
- crop/grass: SBO 35, FR12 20, MHSW 12, MHDW 5, FSP 23, ETL 5.
- sparse: SBO 40, FSP 50, FR12 10.
- hamlet: FR12 45, MHSW 15, SBO 30, FSP 10.

Algorithm:
1. Corridor = the path buffered by `widths/2` (yards → m). Sample candidate points at the highest density present (Poisson count on corridor area × max density, uniform in the corridor by along-path arc length and signed offset). Thin each point to its local density.
2. For each point, felt wind = `felt_mph(core at the nearest path point, dist, half width there)`. Draw one strength `u = rng.random()`; each DOD's threshold is `lower + u * (upper - lower)` (the same u for every DOD of that object keeps them in order). The recorded DOD is the highest whose threshold ≤ felt. None reached → no record.
3. Record at the DOD's `expected`. If `ef_of(expected) > true_ef`, set `wind_mph = band(true_ef)[1]` and `ef = true_ef`.
4. Survey EF = max DI `ef`, or -1 with none. Mark `rating_point` on the DI(s) with that EF and the highest wind.
5. If there are more than `MAX_DI = 300`, keep every DI with ef ≥ 2 and every rating point, then a seeded random sample of the rest up to 300.
6. One-point path: the corridor is a disc with radius `widths[0]/2`.

- [ ] **Step 1: Write failing tests** `SurveyTests`, using a straight 10 km path along x, constant core, and `cat_at` returning a fixed category:
  - `test_water_has_no_dis`: category 17, core 150 → `([], -1)`.
  - `test_open_country_can_be_efu`: core 150, category 10, no towns, a 2 km path, width 50 yd → rating -1 (no DIs).
  - `test_town_gets_near_true`: core 150 (true EF3), category 13, a town of 20,000 at the path's middle → rating in {2, 3}.
  - `test_never_above_true`: true_ef 1, core 110, category 13 → every DI ef ≤ 1 and rating ≤ 1.
  - `test_rating_is_max_di_and_marked`: rating == max(ef), and at least one `rating_point` has that ef.
  - `test_deterministic`: two runs with the same seed give equal lists.
  - `test_outside_landcover`: category 0 behaves like crop (DI count > 0 with core 150 over 10 km).
  - `test_one_point_path`: a single-row profile, core 120, category 13 → no crash, rating ≥ 0.
  - `test_cap_keeps_rating_points`: core 210, category 13, 30 km path, width 1500 yd → `len(dis) <= 300` and a rating point is present.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** `survey()` as above.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run the full test command.**

### Task 5: Wiring into the generator

**Files:**
- Modify: `tornado_tracks.py` (Tornado dataclass ~line 84; `_place` 121-135; `describe` 318-417; `tornadoes` precursor block 574-586; `build_map` 690-735; label JS ~855-866; `main` 983-1010)
- Test: `tests\test_generator.py`

**Interfaces:**
- Consumes: `survey.profile/widths_yd/survey/DI_COLORS`, `places.load()`.
- Produces:
  - `analyse(state: dict) -> tuple[list[Tornado], Lambert, float]` (tornadoes surveyed and sorted, projection, dx). `build_map` and `main` both use it.
  - `Tornado` gains `true_rating: str`, `widths: list` (yd per path point) and `dis: list[dict]`.
  - Page data per tornado gains `true_rating`, `width_yd` and `dis` (each DI also has `place`). Page data gains `di_colors`.

Changes:
- Move the precursor block out of `tornadoes()` into `_precursors(out: list[Tornado]) -> None`. `analyse` calls it **after** the survey, so precursor/strong uses the survey rating.
- `analyse`:
  1. `tornadoes(...)`, then for each tornado: `true_rating = rating`, profile, widths, survey.
  2. Set `rating = RATINGS[ef + 1]`, then `_precursors`, then sort as `build_map` does now.
  - `cat_at` = `landcover.load()` with `proj.inv`. If `load()` returns None, use `cat_at=None` (everything crop) and print a warning once.
  - `uh_ef` = `lambda p: RATINGS.index(rate(p, dx)) - 1`.
- Towns for `_place` and descriptions: every `town`/`cdp` in the near box, plus hamlets in the near box. `_place` takes a hamlet only if it's within 5 km and nearer than the nearest town/CDP; otherwise it uses the nearest town/CDP within 40 mi, as now. Tuples become `(x, y, name, state, kind)`.
- Labels:
  - Python: `[x, y, name, pop, kind]` for every town/cdp in the near box, hamlets within 40 km of any path point, and pop ≥ 15,000 anywhere in `box`.
  - JS `minPop` ladder: `scale > 3 ? 250000 : > 1.5 ? 100000 : > 0.6 ? 40000 : > 0.3 ? 15000 : > 0.15 ? 5000 : > 0.08 ? 1000 : > 0.04 ? 1 : 0`.
  - Hamlets (kind `hamlet`) draw only when `minPop === 0`, in `11px` text with fill `#c4cbcb`.
- `describe`: add one sentence after the rating evidence.
  - If survey == true: `"The survey found {r} damage{at}."`
  - If lower: `"The model's winds reached {true}; the survey found {r} damage{at}."`
  - If EFU: `"The model's winds reached {true}, but it hit nothing that could be rated."`
  - `{at}` = `", the strongest at {a/an name lowercased} {place}"` from the first rating point's `name` and `place`.
- `main` prints counts from `analyse`.

- [ ] **Step 1: Write failing tests** `tests\test_generator.py`, using the saved run `..\output\runs\20261104-220757\state.json` (skip if absent):
  - `test_analyse_ratings_match_survey`: every tornado's `rating == RATINGS[max DI ef + 1]` (FU when there are no DIs), and `RATINGS.index(rating) <= RATINGS.index(true_rating)`.
  - `test_page_data_has_survey_fields`: `json` of the `D` blob from `build_map(state)` has `true_rating`, `width_yd` (same length as `path`) and `dis` on every tornado, plus `di_colors`.
  - `test_greensburg_named`: a synthetic state with one model tornado path through Greensburg, KS (projection centred there, EF3 core). The page's `cities` contains Greensburg, and that tornado's text contains "Greensburg".
  - `test_far_hamlet_not_used`: `_place(x, y, towns)` with a hamlet 8 km away and a town 20 km away returns the town.
  - `test_deterministic_page`: `build_map(state)` twice gives identical strings.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** the changes above.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Run the full test command.** Then build the newest run's map with `--no-open` and check the console counts print.

### Task 6: Experiment columns, README and the run-wide check

**Files:**
- Modify: `tests\experiment.py`, `README.md`

**Interfaces:**
- Consumes: `analyse` (Task 5).

- [ ] **Step 1: Experiment columns.**
  - Add a `survey` variant that uses `analyse`.
  - Add the columns `same` / `lower` / `efu` (shares of tornadoes whose survey rating equals the true rating, is lower, or is FU) and `di/tor` (median DIs per tornado).
  - The weak/strong/violent shares use the survey rating for this variant.
- [ ] **Step 2: Run it:** `..\..\runtime\venv\Scripts\python.exe experiment.py generator survey`. Expected: the table for all 20 runs. Save the output to `..\..\output\other\survey-baseline\experiment.txt`.
- [ ] **Step 3: Size check.** Build the map of `20261102-201332` (95 tornadoes) and record the HTML size next to the old 7.98 MB. If it grows by more than 3 MB, lower `MAX_DI` or round DI coordinates to 10 m and re-run.
- [ ] **Step 4: README.**
  - Replace the "Rating" bullets with the survey method: profile, widths, placement table, damage, rating rule, true vs survey.
  - Add the places file and `fetch_places.py`.
  - Update the "Balance" paragraph with the new table's numbers.
- [ ] **Step 5: Run the full test command.** Expected: all pass. Show the user the experiment table before project 1 starts.

# Tornado track generator

Turns an OARHT run's **updraft-helicity (UH) tracks** into **estimated tornado tracks** rated on the (E)F scale,
drawn on one map in the style of the Tornado Archive's data explorer (`example1.png`, colours from `scale.png`).

**Start:** double-click `Tornado Tracks.cmd`. It reads the newest run in `..\output\runs` that recorded UH points
and opens the map. To pick another run, drop its folder on `Tornado Tracks.cmd`, or:

```
..\runtime\venv\Scripts\python.exe tornado_tracks.py ..\output\runs\<run id> [--out map.html] [--no-open]
```

The map is written to `output\<run id>.html`, a single file you can keep or share. It is only the map: drag to
pan, scroll to zoom (smoothly), hover a track for its rating, start time, duration and length, and click it for its full account: where and
when it touched down and lifted (nearest towns), its heading and speed, and what its rating rests on. Stronger tornadoes
get a longer, storm-survey-like account: where and when they peaked, how they strengthened and weakened, the towns
their path passed and what winds of that rating do. The wording varies from tornado to tornado (the same each time
a map is made). Each account follows the tornado through its life (touchdown and first look, growth and peak, decay and lift-off),
and ends by saying whether it was its storm's first, last or only tornado. It also gives the tornado's look (rope, cone, stovepipe, wedge, multiple-vortex;
how a long one grew and roped out; a debris cloud where the radar saw a debris signature): illustrative, picked to
fit its rating and life, since the model has no cloud to see. A brief tornado shortly before its storm's (E)F2+
says so, in one of 12 wordings dealt out so no two precursors on a map read alike. **Show outbreak summary** (bottom left) gives the whole outbreak: tornadoes by rating, when it
began and ended, how many storms, the combined path and the strongest. Towns appear as you zoom in, down to
every incorporated town (Greensburg, KS and smaller), then named hamlets near the tracks at the closest zoom.
It opens on the tracks and zooms out as far as the whole contiguous US, with the sea all around it; county lines
appear as you zoom in.

Runs made before OARHT recorded UH points (2026-11-01) have none and cannot be mapped.

## Where the UH tracks come from

Every model minute OARHT (`sim.UH_POINT_EVERY`, `products.uh_points`) records each storm's 2-5 km UH maximum
(25 m2/s2 or more, one per storm within 10 km): its position, its 2-5 km UH, the strongest 0-3 km UH and the
strongest lowest-level wind within 10 km. They are saved in the run's `state.json` (`uh_points`) with every
autosave and when the run stops.

## How the tornado tracks are made

This is an estimate, not a simulation of tornadoes: a 1-3 km grid cannot resolve one. Two sources, each tornado drawn
once:

1. **The model's own tornadoes** (`state.json` `tornado_tracks`): OARHT's radar-signature detector follows one vortex
   from touchdown to lift-off and rates it from the radar's rotation speed (Vrot), the debris signature (CC) and
   the model's wind (`radar.ef_estimate`). They are drawn as they are: their start, end and path; their (E)F
   rating along the path is their true strength, which the damage survey (below) rates.
   Shorter than a minute: left out.
2. **UH-only tornadoes**: surges in a storm's low-level rotation the model's radar did not see.
   - **Storm tracks.** Each minute's UH points join the storm tracks whose last point is nearest, within what a
     storm can travel (35 m/s since then, plus 6 km for the maximum hopping between grid cells). A track that
     drops out for up to 10 minutes and comes back where its motion was taking it is the same storm.
   - **When.** A supercell's mesocyclone lasts for hours, but its tornadoes come in cycles, when the low-level
     rotation surges and then occludes. A UH-only tornado starts when the storm is 20 minutes old and its 0-3 km
     UH surges 25 % above its own median of the 30 minutes before, under a mid-level mesocyclone (2-5 km UH 75 or
     more), and reaches 70 % of the 0-3 km UH the run's own tornadoes had (UH differs a lot from run to run; with
     none of its own, 100 m2/s2). It lasts while the UH stays above 60 % of that and above the storm's median from
     before it; two missed minutes do not end it, and two within 5 minutes are one. Shorter than 2 minutes: left
     out.
   - **Strength.** By its 0-3 km UH (100, 250, ... m2/s2 for (E)F0, (E)F1), raised to what the model's
     lowest-level wind meets on the EF scale, but **no higher than (E)F1**: a strong tornado is one the radar
     would have seen.
   - **Path.** The UH maximum hops from grid cell to grid cell, so the path drawn is a smooth curve fitted through
     its positions, not the zig-zag.
   - **Grid spacing.** UH is weaker on coarser grids, so every UH threshold is multiplied by (1 km / dx)^0.5: x0.71
     on 2 km, x0.58 on 3 km. Above ~3 km storms are not resolved well and the estimates mean little.

Storms are numbered in the order of their first tornado.

## How tornadoes are rated: the damage survey

Like a National Weather Service survey, a tornado is rated by the damage it did, not by its winds
(`survey.py`). Its winds are known (the model's), so the survey is simulated:

1. **True strength along the path.** The model's tornadoes: their (E)F every 30 s, a one-sample blip smoothed out,
   placed in each rating's wind band where the tornado's recorded wind sits in its peak band. UH-only ones: each
   minute's UH and wind, as for their rating above.
2. **Width.** From US climatology by strength (about 40 yd at EF0, 100 EF1, 200 EF2, 400 EF3, 700 EF4, 1000 EF5),
   times one random factor per tornado (some EF2s are a quarter mile wide) and a slow +-25 % along the path. Across
   it the wind falls off like a Rankine vortex, from the core to EF0's 65 mph at the edge.
3. **Damage indicators (DIs)** are placed through that corridor where there is something to damage: MODIS land use
   (OARHT's `data/landcover`) and the places file below. Towns and built-up land: mostly homes, some manufactured
   homes, small retail, strip malls, metal buildings, warehouses, poles, an elementary school in towns of 2,000+.
   Forest: hardwood or softwood trees. Farmland: farmsteads, outbuildings, poles, transmission lines. Grass and
   scrub: sparse. Water: nothing. 13 of the EF scale's 28 indicators, with their official degrees of damage and
   wind bounds (`survey.DIS`, from https://www.spc.noaa.gov/efscale/).
4. **Damage.** Each object has a construction quality; the wind it felt reaches the degrees of damage whose
   (quality-placed) threshold it exceeds. The survey records the deepest one at the expected wind for ordinary
   construction, nearer the lower or upper bound for the poorest or best 20 %, and never above the tornado's true
   rating. Undamaged objects are not recorded.
5. **Rating** = its strongest DI; **(E)FU** if it hit nothing that could be rated. Its account says what the model's
   winds reached and what the survey found, and where. At most 300 DIs are kept per tornado (every EF2+ one).

The same run always gives the same survey.

## Places

`data/places.csv.gz` is the generator's own: every Census incorporated place (OARHT's `cities.csv`, with
population) plus GeoNames' US populated places: about 12,000 Census-designated places and 137,000 named hamlets
(`data/SOURCES.md`; GeoNames CC-BY 4.0). Rebuild it with `..\runtime\venv\Scripts\python.exe fetch_places.py`;
without it the generator falls back to `cities.csv`. Accounts name the nearest town within 40 mi, or a hamlet
within 3 mi when nearer.

**Balance** (`tests/experiment.py` scores any version of the method on every saved run; 2026-11-02, three 1 km
runs on the 3 May 1999 sounding): one track per tornado the model saw (1.0-1.2, every one of its tornado minutes
covered; the earlier version cut long tornadoes into 2 pieces each and covered 29-69 % of them), 0-6 % of tracks 2
minutes or shorter (was up to 26 %), 2-4 UH-only tornadoes a run (was up to 27), about 55 % (E)F0-1, 35 % (E)F2-3
and under 12 % (E)F4-5 of the rated ones. A run whose model found no tornadoes at all relies on UH alone and gives
more of them, all (E)F0-1.

With the survey (2026-11-05, all 20 saved runs, 310 tornadoes): 49 % rated their true strength, 42 % lower, 8 %
(E)FU; of the rated ones 69 % (E)F0-1, 23 % (E)F2-3 and 8 % (E)F4-5 (by the model's own ratings 62 / 26 / 12 %). A median of
4-20 DIs per tornado, up to 200 for long violent ones.

All thresholds are at the top of `tornado_tracks.py` and `survey.py`.

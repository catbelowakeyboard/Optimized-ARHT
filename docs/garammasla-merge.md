# Garammasla's Atmos-WRF 2.1 mods merged into OARHT (2026-11-22)

Source: `D:\Atmos-WRF 2.1 (Garammasla mods).zip`, Garammasla's own Atmos-WRF 2.1 full copy (their 1.2 mods merged onto
stock 2.1 on 2026-11-11, then their own work up to 2026-11-20; each mod's README and `backup\` are in the zip). Only
the parts picked were taken, feature by feature, with stock **v2.1** (upstream tag `v2.1`) as the base of each
three-way merge. OARHT's pre-merge sources are in `output/other/garammasla-merge-baseline/`.

## Imported

- **Hook & notch physics** (`meso.py`, `forcing.apply_hook_wrap` and its kernels in `forcing._HOOK_SRC`): once a
  mature storm's low-level mesocyclone reaches warning strength (held 5 min, with an updraft, rain and RFD round it),
  its falling precipitation is carried further round it than the grid's wind carries it, mass kept. Physics tab,
  off by default, gain 0.5-1.5. `meso.py` is theirs **without the tornadogenesis help** (`SpinUp`, `SPIN_*`,
  `guar_*`, `Meso.help`).
- **Cold-pool surface heating** (`forcing.apply_surface_exchange`, kernel `sfc_exchange`): the lowest level's
  theta' and qv drawn back toward the ground's by a bulk flux where outflow is more than 0.3 K too cold. Physics tab,
  built-in core only (a suite has its own surface layer), not over the sea.
- **Cold pool brush** and **inflow brush** (`coldpool.py`, `inflowbrush.py`; `Engine.add_cold_brush` / `_cold_pools`,
  `add_inflow_brush` / `_inflow_brushes`; `/api/run/coldpool[/clear]`, `/api/run/inflow[/clear]`): map-bar tools
  during a run; their settings show inline in the map bar while the brush is in use. "Moves with storms" rides a
  fixed domain moving at a set motion (`Engine.domain_motion`), else the 0-6 km mean wind. The storm help's
  "coldpool" method is not taken.
- **Sounding:** the EML (`Sounding.with_eml`, `sounding.eml`), negative "Winds aloft +" (weaker upper winds), the
  large-scale ascent's humidity cap, end time and dry-back (`largescale.py`, `ls_rh_max` / `ls_end_min` /
  `ls_rh_after`) and **changing it during a run** (`Engine.set_large_scale`, `/api/run/large_scale`, the readout
  and "Use for this run" / "Stop now"). Skew-T Lab opens the profile with the Atmosphere tab's changes (and Bake in
  also turns the surface heating off).
- **Radar:** the beam integrated across azimuth (`sample_sweep`, `SUBAZ_*`), the radar's sub-grid tornado toned
  down (`tvs_spin`, `TVS_ALOFT`) with its tornado cyclone (`TC_*`), the 300 mph ceiling (`TVS_WIND_CEIL`,
  `survey.EF_MPH` EF5 to 300), slim / HP / stubby / rain-wrapped / classic hooks (`slim_hooks`, Physics tab, **off
  by default**, the radar's picture only, switchable in a run: `/api/run/hook_slim`), the debris ball on the
  hook's tip (`snap_debris`, always on: drawing only), a lost tornado's track continued only within 3 min
  (`TORNADO_REJOIN`), graupel echo (`graupel_echo`, Physics tab, display only), Milbrandt-Yau's wet hail echo,
  echo tops (product `etops`), and hail sizes from MESH and the hail growth zone's updraft (`hail.py`,
  `WarningCenter._hail`).
- **Fixes:** the air-mass map (`server._NoWind.z_h`: every `/api/airmass` failed with a boundary), a CUDA
  library's launch failure now restarts the GPU process (`sim.gpu_fault`), the inner nest's age counted from its
  first placement (`Nest.born_at`), and an idle connection closed after 30 s (`Handler.IDLE_TIMEOUT`).

## Kept from OARHT, or left out

- **Not taken (not asked for):** Help a storm (`nurture.py`), Help a tornado, the merger program and steered / arrow /
  outflow merger cells, Stronger tornadoes (`tornado_boost`), the spin-up switch, the QLCS work (rain shield,
  stratiform, fronts following their line, embedded supercells, line settings), the snow fall-speed launchers and
  their map-bar redesign.
- **Already in OARHT:** "Ride the grid motion" (a fixed domain with a set motion already rides it,
  `Engine._move_with_domain`), the colour table per product family (OARHT keeps it on the PC, `palettes.choose`),
  the polling lag fix (OARHT's own skip-ahead rule).
- **Hail sizing's freezing levels** come from the environment's sounding (as MESH takes them from the RAP), not the
  radar fields' 3-D temperature, which OARHT's fields no longer keep.
- **Reflectivity:** the graupel share and the Milbrandt-Yau wet hail are in `radar.scheme_reflectivity` (OARHT's),
  so the maps' reflectivity gets them too.

## Verification

- OARHT's suite: 167 tests, all pass but the 3 `test_tornado_tracks` ones in `tornado track generator/` (untouched,
  failing before). `test_products` and `test_domain_clearance` were updated for `etops` and the engine's mesocyclones.
  `node tests/web.test.cjs` 20/20; `node --check` on the changed scripts.
- Garammasla's own suites, run against OARHT: EML 102/106 (the 4 are setups saved with `"eml": null`, which loads as
  off), live ascent 22/22, slim hooks 138/138 with `--gpu`, tracker 11/11, cold pool 21 and hail 17 (their storm-help
  checks removed), inflow brush 16, graupel echo 11, MY wet hail 8.
- Live, test viewer on 8831: a suite run and a built-in core run (+36 and +77 min) with hook physics, surface heating,
  classic then HP hooks, EML, the ascent changed and stopped mid-run and both brushes: no errors. Hook kernels on a
  real raining patch with a synthetic mesocyclone: rain and graupel moved, their mass kept (0 to 1e-7). Surface
  heating recovered a -4 K pool by 0.94 K in 10 min.
- **Not seen yet:** the hook physics acting on a real mesocyclone in a run (the test storm's low-level rotation
  stayed under the 6.5 m/s onset), and the slim hooks through a live radar sweep.

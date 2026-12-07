# Atmos-WRF 1.2 + chase mode merged into OARHT (2026-11-07)

ARHT-MODEL Viewer is public as **Atmos-WRF** (https://github.com/Atmos-WRF/atmoswrf, Apache-2.0). Its `main`
at `dfd642f` (1.2 plus the chase-mode commits) was three-way merged into OARHT. Base: `D:\ARHT-MODEL Viewer
3.0.zip`, the last merge (`v30-merge.md`). The repo's first commit "Atmos-WRF 3.0" (`7676a7d`) is not that zip:
it already holds the 1.0 features. OARHT's pre-merge sources are in `output/other/atmoswrf-merge-baseline/`.
Requirements and the gpuwm pin are unchanged, so the core is the same.

## Imported

- **Fixes:** steady environment's runaway cold, foggy surface layer (`Engine._suite_weights`); double surface
  heating (`Simulation._double_heating`, with the setup page's hint); "GLW is stale" (`patch.step_on_time`:
  radiation on model time); the domain freezing on a second run (GPU memory base); page requests starving
  behind the run loop (`sim.HandOverLock`).
- **Weaker cold pools:** `microtweaks.py` (Thompson rain evaporation x0.60, installed at import, noted in the
  run's events). This changes the physics: earlier speed and stability baselines were made without it.
- **Features:** tornado list and damage survey (`survey.py`, `web/js/survey.js`), loop maker (`loops.py`,
  `web/js/loopmaker.js`), phone remote (`remote.py`, `web/remote.html`), 3-D view upgrades (`web/js/volume.js`,
  `landscape.py`, `web/js/landscape.js`, `tiles.py`, `mvt.py`, `osmfetch.py`), OSM / satellite base maps,
  legacy WSR-88D radars (`radar.legacy_ref`, `level2.encode_volume_legacy`), PMWeather feed (`pmw.py`).
- **Chase mode:** `chase.py`, `web/chase.html`, `web/js/chase/`. Its Cloudflare quick tunnel is off until the
  host switches it on (local requests only), downloads `cloudflared` once into `output/cache/tools`, and
  tunnelled requests reach chase mode only (`Handler._tunneled`, `_remote_refused`).
- `LICENSE` and `NOTICE` (Apache-2.0 requires them when OARHT is passed on). README: a features section and
  the upstream credit.

## Kept from OARHT (conflicts)

- **Defaults:** Coriolis off and the steady environment off (upstream turned both on; they merged without a
  conflict and were put back).
- **Names:** every "Atmos-WRF" string in merged and new files says OARHT (`server_version` stays `OARHT/3.0`).
  `Setup.cmd`, `syscheck.ps1`, `runtime-link.ps1` and the requirements files are OARHT's unchanged.
- **Reference column:** OARHT's own stream (`_launch_reference`) is kept; it and the inline fallback now step
  with `step_on_time` like upstream's.
- **Fixed domain with grid motion:** OARHT's `_move_with_domain` (rim rescue) is kept. Upstream's `_ride`
  (follow the storms when the motion is 0, 0) is not taken; the rescue already keeps a storm from leaving.
- **Radar display:** OARHT reuses the Level II encoding (`exported`); a legacy radar's 1 km reflectivity takes
  upstream's `legacy_ref` path instead.
- `warnings_auto.py`: OARHT's hardened placefile. `web/index.html`: no **Storm starts** box, OARHT's
  steady-environment tooltip (off by default); upstream's tornado-track and 3-D tool tooltips taken.

## Verification

- Python: 135 tests, all pass except the 3 `test_tornado_tracks` errors that already failed before the merge
  (the separate `tornado track generator` folder: `IndexError` in `_places`). New test:
  `test_a_legacy_radar_displays_its_1_km_reflectivity_gates`. `test_a_run_with_the_column_aside_matches_the_inline_one_to_the_bit`
  caught upstream's steady-environment default and passes with OARHT's defaults.
- Web: 19 tests pass. The harness now sets app.js's `map` inside the context (`bindUI` calls `map.setBase`
  for the base map); `context.map` never reached the script's `let map`.
- Every `arhtmodelviewer` module and `oarht` import; every `web/js` file passes `node --check`.
- Live on CUDA (port 8851): `/`, `/chase`, `/remote`, loop, survey and PMW endpoints answer; a forwarded request
  to `/` gets 403. A 3 km Thompson + YSU + MM5 + Noah + RRTMG run with a legacy KTLX (VCP 11) ran 18 model
  minutes past the first radiation call and wrote three `..._V03` Level II volumes.

## Fixed after the merge

- **LAN access (2026-11-07):** upstream's `Handler._tunneled` took any request whose Host was not
  `127.0.0.1` / `localhost` for a tunnel, so phones (`/remote`) and LAN GR2Analyst polling (`/poll/`) got 403.
  Only a loopback connection can be tunnelled now, and `_client_ip` trusts forwarding headers only on one
  (a LAN device could otherwise dodge the wrong-PIN / join-code slow-down). `tests/test_access.py`.

- **PIN sign-in from other devices (2026-11-07, OARHT's own):** with the Radar tab's **Let phones and tablets sign
  in** on, any other device (home network or VPN; never through chase mode's tunnel) gets `web/login.html` until it
  signs in (`/api/session/login`, or the lite remote's `/api/r/login`: an HttpOnly SameSite=Strict cookie). Control
  PIN: `_is_local`. Watch PIN: GET only, not `/api/remote/config` or `/api/hrrr/*` (`Handler.WATCH_DENIED`), and the
  view-only page (`body.view-only`, `app.js applyRole`). `tests/test_access.py`.
- **Replay loops and shared color table picks (2026-11-07):** the replay bar's Loop / speed (`app.js loopRange`);
  `palettes.choices` / `choose` in `output/cache/palette-choices.json` (`/api/palette_choices`).
- **Phones and tablets (2026-11-07):** pointer events, pinch and double-tap on the map, the 3-D view and the sounding
  editor; the phone layout (820 px and under); chase mode's touch controls. Checked in headless Opera GX with touch
  emulation at 390 x 844, not on a real phone.

- **Android app (2026-11-07, OARHT's own):** `android/` (WebView app `org.oarht.app`, setup page with Find my PC,
  file chooser, downloads incl. blob: exports), built by `android/build.py` without Gradle into
  `output/android/OARHT.apk`, served at `/app/OARHT.apk` to devices that may sign in. Built and signed; not run on a
  phone or emulator yet.
- **PC dashboard for other devices (2026-11-07):** `sysmon.py` (PDH counters, kernel32 / psapi, nvidia-smi; no new
  dependency, so the runtime shared with the Hurricane Sandbox keeps its setup stamp), `/api/system`,
  `web/js/pcdash.js` (header **PC** button for signed-in devices only). Android app rebuilt as 1.1.
## Not verified

- No browser check of the 3-D view, loop maker, survey, phone remote or chase mode, and no tunnel test.
- No two-hour stability run or speed comparison with microtweaks on.
- The Hurricane Sandbox fork (`D:\Hurricane Sandbox`) does not have these changes yet.

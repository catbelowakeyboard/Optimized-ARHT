# OARHT

OARHT is a local severe-weather simulator and synthetic radar viewer built around
ArWen's WRF dynamical core (`gpuwm`). Configure the atmosphere, initiate storms and
inspect their evolution on weather maps or through simulated radar scans. Export
NEXRAD Level II volumes or stream them to GR2Analyst.

**Start with [OARHT.cmd](OARHT.cmd).** The launcher runs setup when needed and opens
the browser interface at `http://127.0.0.1:8830/`.

## Name change

The application formerly named **ARHT-MODEL Viewer** is now **OARHT**. The browser
titles, application labels, generated labels, launcher and public Python entrypoint
use the new name.

The redundant `ARHT-MODEL Viewer.cmd` forwarding launcher has been removed. Update
existing shortcuts to point to `OARHT.cmd`.

The `arhtmodelviewer/` directory still contains the simulation implementation.
`oarht/` imports that code, so both directories are required. Keeping one shared
implementation also keeps existing Python integrations and backend state consistent.
Existing soundings, color tables, saved setups and runtime installations remain
usable after the name change.

## Requirements

The supplied setup and launcher target Windows. Setup checks the computer before
installing the selected backend.

| Backend | Setup requirements |
| --- | --- |
| NVIDIA GPU / CUDA | At least 8 GB system RAM; GTX 10-series / Pascal or newer NVIDIA GPU with at least 4 GB VRAM and a working NVIDIA driver |
| CPU | At least 16 GB system RAM; four physical CPU cores with AVX2 support (eight or more recommended) |

These are setup minimums. Larger domains, finer grids, more radar sites and refinement
nests need more resources. The documented two-hour, 1 km test used an RTX 5060 Ti
with 16 GB VRAM. For CPU use, start with a 2 or 3 km grid; on four to six cores the CPU
backend works but is very slow, so use the 5 or 12 km grid and a small domain. The CPU
backend uses every logical processor the process may use; set
`ARHTMODELVIEWER_CPU_THREADS` to override.

Setup manages Python 3.13 and the pinned dependencies. The GPU installation includes
CuPy and the CUDA toolkit packages; the CPU installation includes the compiler used
by the CPU backend. Downloads require internet and can total several GB.

## Installation and startup

1. Extract the whole download to a short path, such as `C:\OARHT`.
2. Open `OARHT.cmd` from the extracted folder.
3. Let the initial setup finish. It checks the machine, selects a backend, installs
   missing dependencies and obtains required microphysics tables.
4. Use the browser page that opens. Keep the launcher window open while running
   the simulation; closing it stops the application.

To select the CPU installation, run `Setup.cmd cpu`, then start `OARHT.cmd`.
Run `Setup.cmd` again to check or repair the installation. `Setup.cmd tempo` also
obtains the optional TEMPO microphysics tables.

When using the LAN radar feed, allow Python on private networks if Windows asks.
The launcher enables the polling feed for other computers; simulation controls
and the browser page remain local to this PC.

### Updating

Extract the new version into its own folder and launch `OARHT.cmd`. The runtime
linker reuses an existing installation and setup checks the dependency fingerprints.
Copy your saved setups or import them through the Files tab when using a new folder.

On a new PC the shared runtime (the ~4 GB of packages and tables) goes to
`D:\ARHT-MODEL\runtime` when D: is a local disk with at least 8 GB free, otherwise to
`%LOCALAPPDATA%\ARHT-MODEL\runtime` on C:. A PC that is already set up keeps its runtime
where it is. A project's `runtime/` is a junction to that installation.

After replacing application files over a running OARHT, press **Ctrl+F5** in this PC's browser: with no run
going the server restarts on the new code by itself, otherwise a note offers **Restart on it now** (that ends the
run). Phones and other devices are never offered the restart. A server not started from `OARHT.cmd` has to be
closed and started again.

## First simulation

1. In **Atmosphere**, choose a sounding or import one. Review the skew-T,
   hodograph and severe-weather parameters.
2. In **Domain**, choose the map centre, start time, grid and domain mode.
   Grids run from 12 km to 100 m. The 12 and 5 km grids suit large domains and quick
   looks only: without a cumulus scheme they do not resolve convection, so storms
   come out broad and weak and may die early. Use 3 km or finer for storm structure.
   A fixed-size domain follows storms without growing; unlimited mode manages
   storm-following patches that can grow, move, merge and retire.
3. In **Initiation**, place a storm start on the map or define an initiation area.
   You can also configure automatic outbreak initiation or draw fronts.
4. In **Radar**, choose the radar sites, scan settings and Level II export options.
5. Select **Launch run**. Switch products, inspect the loop, and pause or resume
   as needed. Stopping a run retains its existing frames and exported files.

Model time and wall time differ. Run speed depends on the grid, domain, storms,
physics, radar configuration and hardware. A setup with no storms or scheduled
activity can wait for input rather than advance through empty model hours.

## Atmospheric environments

| Source | Behavior |
| --- | --- |
| One sounding | Use an imported, pasted, edited or analytic profile as the base environment. Optional adjustments change moisture, the cap and winds. |
| NOAA HRRR | Use real weather environments from historical model cycles or forecasts from the newest run. OARHT computes its own storms in that air. |
| ERA5 | Use historical reanalysis environments, including past outbreaks. OARHT computes the storm evolution. |
| Simulated weather | Generate a synoptic pattern with troughs, cyclones, fronts, drylines, evolving moisture and a diurnal cycle. Initiation uses instability and lift. |

HRRR and ERA5 downloads need internet and stay cached. Their environments drive
OARHT's storm patches; the application does not import their radar to stand in for
its own simulated storms.

To use simulated weather, open **Weather**, enable **Simulate the atmosphere**,
choose a scenario and preview it before launching. The first preview builds a
cached climate bank, which takes longer than subsequent previews.

Single-sounding runs with a steady environment first mix the sounding's wind
profile for 20 model minutes. Air entering a patch edge then gets the reference
column's turbulence. This removes a false line of updrafts that a sharp low-level jet
otherwise drew in from the inflow edge. Smooth profiles barely change.

### Hurricane mode

Open **Tropics** and use the preset, or turn on hurricane mode, choose a tropical
sounding and place a surface low over warm water. The run uses a procedural SST map,
sea-surface drag and fluxes, and a cold wake in one fixed domain that follows the
cyclone. Its width and height can differ. Turn on Coriolis on the Physics tab.
Click the **L** for category, 1-min wind and lowest pressure. **Update times** sets the
map frame interval (down to 15 s) and the cyclone update interval (10-600 s, default 60). Updates
cannot be more frequent than one model step (18 s at 3 km). A new category is
announced after holding for 60 s of model time at any interval. The domain's speed estimate comes from runs on this
computer (`config/speed.json`, per GPU): each run records its solver step times, and the estimate fits a
fixed cost per step plus a cost per cell. Until a run has been timed, a first guess is shown (none on the CPU backend). The map adds simulated IR, SST,
sea-level pressure and 10 m wind. SVR/TOR warnings and eyewall tornado detection
are off. Physics suites are not used in this mode.

The domain glides with the cyclone. Once its centre has 30 minutes of fixes, the grid steers toward the
cyclone's fitted motion (gradually, as in storm-following mode), whatever grid motion was chosen. The
domain re-centres on the fitted track only if the centre still drifts away. With refinement nests on,
hurricane mode places one nest on the eye instead of on rainband cells. A 9 km grid sits between 12 and
5 km for whole hurricanes in large domains.

**Cheap mode** (Tropics tab) keeps only simulated IR, the wind products (10 m, lowest level, 1 km) and
composite and 1 km reflectivity in each frame, plus the run-max swaths. With no radars it builds no
radar fields (no tornado detection or debris). The model is unchanged. Measured at 5 km: 170 -> 182x with
1-minute frames, 145 -> 161x with a frame every step.

## Sounding and hodograph editing

Open **Skew-T Lab** from the Atmosphere tab to edit temperature, dewpoint and wind
profiles, inspect parcel diagnostics and change the number of editable levels.

The brush defaults to a **1 km height radius**. Dragging a hodograph point also
moves nearby wind levels with a cosine distance taper: nearer levels follow more,
and levels beyond the radius stay unchanged. Set the brush to zero to edit one
level. Hold **Shift** while dragging a wind point to keep its direction and change
its speed. The hodograph view keeps its scale during a drag.

Use the lab's undo/redo controls to revise edits, then apply the sounding to the
viewer. The Atmosphere tab's adjustments still apply on top of the chosen profile.

## Products, radar and color tables

Map products include composite, 1 km and lowest-level reflectivity; MRMS
reflectivity and velocity; cold pools;
maximum updraft; updraft helicity; low-level wind and vorticity; rainfall; and
run-maximum storm-track and wind swaths.

**1 km AGL wind speed** shows ground-relative horizontal wind at 1 km above
ground. **1 km AGL radial velocity (selected radar)** projects that wind away from
the selected radar: positive values move away, negative values move toward it.
These are constant-height model products. The radial product has no radar beam
elevation, hydrometeor fall speed or velocity folding. Select a radar to view it;
frames without that radar's captured field show no data.

**MRMS** products need no radar in the run. They show the storms the way NOAA's MRMS
gets them: through the real radar network. That network is every WSR-88D plus the
world's other S- and C-band radars, but not TDWRs, out to 460 km. So they look
different from the model's own composite and 1 km reflectivity:
- **Seen from the lowest beam.** Each spot is seen by the radar whose 0.5° beam
  passes lowest over it. Far from a radar, the low levels are missed.
- **The beam is about 1° wide.** It averages the echo over a layer as thick as
  range × beamwidth, and smooths it across the beam just as wide. Storms near a
  radar are sharp; 200 km out they're soft and their cores weaker.
- **Composite from the radar's tilts.** The composite is the strongest of VCP 212's
  14 tilts (0.5° to 19.5°), not of every model level. Echo between far tilts is
  missed, and right over a radar nothing above 19.5° is seen (the cone of silence).
- **MRMS's own grid.** Values sit on its 0.01° latitude/longitude grid, so zooming
  in shows ~1 km blocks, even over a fine nest.

**MRMS base reflectivity** is the lowest beam. **MRMS velocity** is that beam's
echo-weighted wind in one fixed direction everywhere: positive is air moving left
(west) on the map, negative is moving right (east). It shows only where there is echo.
All three drop echo under 5 dBZ. There is no beam blockage, noise, clutter, bright
band or time skew between tilts. Places no radar reaches show no data.

Synthetic radar products include reflectivity, velocity, storm-relative velocity,
spectrum width and dual-polarization products where the radar supports them. Scan
geometry and timing follow the configured radar and volume coverage pattern.
Generated warning polygons and tornado tracks derive from the simulated storms.

**Cell markers** in the map bar hides or shows the storm-start crosses and their
motion arrows. In the Radar tab, **Warning colors** sets the colour of special weather
statements, severe thunderstorm warnings, radar-indicated tornado warnings and
observed/PDS/emergency tornado warnings. The map and the warnings placefile both use
the choice, which is saved in `config/warning_colors.json`; **NWS colors** restores the defaults.

Import color tables through the library or product controls. The viewer remembers
the selected table for each compatible product family while switching products.
Reflectivity products share their family choice; velocity and storm-relative
velocity share theirs. Explicit default-color selections are remembered too.

### GR2Analyst

1. Start a run with Level II export enabled for the radar you want to view.
2. In GR2Analyst, open **File > Configure Polling > Add**.
3. Add `http://127.0.0.1:8830/poll/` when using the same PC.
4. For another computer on the LAN or VPN, use the address shown in OARHT's Radar
   tab, such as `http://<simulation-PC-address>:8830/poll/`.

The polling feed retimes copies of completed volumes for the polling viewer.
It lists at most one volume every 20 s; a run making them faster skips ahead to
its newest, so the viewer stays current. Every volume is still in the run's
export folder (`output/runs/<run>/<SITE>/`), which keeps the model timestamps. The feed also provides
placefiles for supported tracks, swaths and simulated warnings.

Add `http://127.0.0.1:8830/poll/warnings.txt` in the GR2Analyst placefile manager
for the run's warnings. The hover text is the product as the National Weather Service
issues it: UGC and VTEC lines, the issuing office ("National Weather Service Norman OK")
and its local time, the counties ("Northwestern Cleveland County in central Oklahoma"),
the storm's place and motion, HAZARD / SOURCE / IMPACT in WarnGen's wording, the towns,
the call to action, LAT...LON, TIME...MOT...LOC and the threat tags. Polygons stay
storm-based, but their corners and edges go onto nearby county (and state) lines, at
most 20 vertices, and a new warning is cut back off any active warning of its kind
(special weather statements off every warning; a tornado warning may sit inside a
severe thunderstorm warning, as the NWS issues them). County names, state areas, time
zones and offices come from the NWS's AWIPS county and CWA shapefiles
(`data/nws/counties.npz`, built by `tools/build_nws_counties.py`).

Storm chasers report on the run's storms (map bar → **Reports**): each tornado's stage
(forming, intensifying, mature, weakening, roping out, dissipated) and the chasers'
descriptions with a photo from the 3-D view, hail sizes, wind gusts, wall clouds and
funnel clouds. A spotter's report is what makes a tornado or severe thunderstorm
warning *observed*; a tornado nobody has seen yet is warned as radar indicated. In GR2Analyst, add
`http://127.0.0.1:8830/poll/reports.txt`: every report as a local storm report, its icon
where the event was (red tornado, green hail with its size, blue wind with its gust, grey
wall cloud, orange rotating wall cloud, yellow funnel cloud) and on hover the event, its
local time, miles and direction from the nearest town, the county, the reporter and their
remark.

Add `http://127.0.0.1:8830/poll/lightning.txt` for the cloud-to-ground lightning of the
last 60 model minutes, drawn with PlacefileNation's strike icons (0-20, 20-40 and 40-60
minutes old). The strikes come from the storms' flash rates (McCaul et al. 2009, from
the graupel flux and ice; the same rates chase mode's lightning uses), a quarter of the
flashes to the ground.

Rapid warning upgrades now retain a nonempty time range even when their entire
lifetime falls within one wall-clock second. Invalid historical polygons or times
are skipped individually, and quoted hover text is sanitized. An isolated HTTP
test covers 500 warning entries and rapid upgrades. Native GR2Analyst loading of
the user's red-entry failure remains unconfirmed; its exact parser error was not
available.

## Storm tracking, refinement and domain edges

Refinement nests go to the storm that matters most, not the briefly strongest updraft.
Each storm's claim combines its five-minute mean 3–7 km updraft, its sustained 2–5 km
updraft helicity (up to double for a mesocyclone of 150 m²/s² or more) and its age (half
weight when new, full after 30 minutes). A mature rotating supercell therefore
outranks a pulse cell, a fresh tower or an anticyclonic left split with a similar
updraft. Placement and the sustained handoff below both use this claim.

To remove a nest, use **Delete** beside it in the Storms tab's list while a run is active.
Its storm continues on the coarser grid and gets no automatic nest again in that run;
the free slot goes to the next storm in line. Deleting an outer nest also removes its inner nest.

Outer refinement nests follow persistent storm IDs. When the detector resolves
a split, the right-moving branch retains its parent's ID; existing competing
tracks retain their identities. The detector must resolve distinct peaks at least
6 km apart, so an unresolved split cannot receive this guarantee.

A nearby storm can take ownership after its claim exceeds the owner's by both
40% and 6 (m/s scale) for six continuous minutes. A ten-minute
ownership cooldown, successful-placement checks and exclusive ownership prevent
rapid switching and duplicate nests. Inner nests remain inside their own outer
nest. Normal spatial movement still uses the existing relocation rules.

### Tornado zoom, moving nests and GPU memory

From ARHT-MODEL Viewer 3.0 (see `docs/v30-merge.md`):

- **Tornado zoom** (map toolbar): during a run, drag a small box around a tornado or a low-level
  mesocyclone. A chain of nests goes on it and follows the vortex. Its finest grid has its own CM1-like levels.
  Pick the detail from the dropdown: Nest ~500 m (a ~25 km storm nest you place yourself), Lite ~350 m, Medium ~200 m, High ~110 m, Ultra ~55 m, Extreme ~37 m, or
  PC explosion ~10 m / ~1 m. **Tornado 3-D** opens it in the 3-D view.
- **Deleting the tornado zoom:** use **✕ zoom** on the toolbar, or **Delete** on the **Tornado zoom** row in the
  Storms tab's list. Either one removes all of the zoom's nests, and the run carries on. The zoom's nests are not
  listed as separate nests and take no storm nest's slot.
- **Move tool:** drag a patch (it stays there 15 min; Shift locks it until **Follow**) or a nest (dropped on a
  storm, it follows that storm). Click a storm to add a nest on it (up to 3 added by hand). Hand-added nests
  are not taken over by a stronger storm. They can be deleted like any other nest.
- **GPU memory:** a nest or zoom level is built only when the card has room for it. If the card fills up
  anyway, the biggest nest is removed, the run rolls back to its last checkpoint if it was mid-step, and a
  `memory` line in the Log says so.
- **Radar:** Morrison's wet graupel and hail read as water, giving 60–70 dBZ hail cores. Nests take rain, hail,
  graupel, snow and cloud in through their edges. Maps inside a nest are drawn on the nest's own cells.
- **Three-body scatter spikes:** a core of 63 dBZ or more (58 at C band) throws a weak spike straight downrange
  in the radar's sweeps: 5–30 dBZ fading outward, high ZDR, low CC and wide spectrum width, its velocity the
  core's less the hail's fall speed (12–30 m/s). Each ray's spike is as strong as that ray's core, so the core's
  flanks throw short weak spikes and its middle the long one: the spike tapers to a point. Its length is about the
  core's height, so higher tilts show longer spikes. A violent tornado's debris ball can throw one too. DOWs
  (X band) show none.
- **Doppler on Wheels:** radars of kind `dow` see no debris balls. The GR2Analyst feed lists only the volumes from
  a DOW's current deployment.

Fixed and size-capped domains now check storm clearance from the relaxation rim
even when the domain's requested motion matches the model grid's motion. Emergency
relocation includes a travel allowance and resets the drift anchor to avoid
snapping back. This reduces storm exposure to the rim; it does not eliminate
finite-domain boundary effects. Boundary damping, forcing and numerical safeguards
retain their existing formulas and thresholds.

## Tornado list, loops, phone remote, 3-D view and chase mode

These come from upstream Atmos-WRF 1.0-1.2 and its chase-mode work (merged 2026-11-07,
`docs/atmoswrf-merge.md`), and from Atmos-WRF 2.0-2.2 (merged 2026-11-15, `docs/atmoswrf-v22-merge.md`).

- **Tornado list and damage survey:** each run's tornadoes with EF rating and path length, written to
  `output/runs/<run-id>/survey/` as KML, CSV and a GR2Analyst placefile.
- **Loop maker:** radar loops as video or GIF from a run's saved volumes.
- **Phones, tablets and other computers:** tick **Let phones and tablets sign in** on the Radar tab (under
  **Phone remote**), then open `http://<this PC's address>:8830/` on the device and enter a PIN. The **Control**
  PIN opens the whole viewer: every PC feature. The **Watch** PIN opens a view-only viewer (map, products, replay
  loops, 3-D view, tornado list: no settings panel, and the PC refuses any change from it). The header shows which,
  with **Sign out**. `/remote` is the lite remote page (radar picture, status, pause / stop) with a **Full viewer**
  link. Away from home, install Tailscale on the PC and the device and use the PC's Tailscale address (100.x.x.x).
  Sign-ins last a week; **New PINs** or unticking the switch signs every device out. This PC itself never asks for
  a PIN, and the switch off leaves other devices only the GR2Analyst polling feed.
- **3-D view:** free and ground cameras, a cloud renderer, replay, Follow tornado, Export loop, nests at their
  own resolution, and real land cover, roads and trees around the camera (fetched from ESA WorldCover and
  OpenStreetMap while running).
- **1990s (legacy) WSR-88D radars** on the Radar tab, written as message type 1 Level II.
- **PMWeather live feed:** `/api/pmw/frame` and `/api/pmw/targets` for the Minecraft addon.
- **Chase mode:** `http://127.0.0.1:8830/chase` drives a car on real roads under the run's storms. Friends can
  join over the LAN, or over the internet through a Cloudflare quick tunnel that you switch on yourself; it
  downloads `cloudflared` (~60 MB) once, and tunnelled visitors reach chase mode only.
  Since 2.2: a detailed OpenDrive world, model-driven clouds, rain and lightning, wind that pushes the car,
  damage and debris from the model's gusts, gas stations, walking, sound, probe vehicles, and a minimap you can
  drag, zoom and right-click to go to.
- **Tornadoes by vortex strength** on 200 m and finer grids (nests, the tornado zoom), and the **EF swath**
  product: the tornadoes' run-max wind at the finest grid's own spacing.
- **Vortex core:** a ~10 or ~20 m grid inside the tornado zoom that follows its vortex (map toolbar).
- **Hurricane nests** (Tropics tab): a 250 m - 1 km box kept on each tracked cyclone, for runs without
  refinement nests. **Simulated IR satellite** in every run, with the College of DuPage colour table.
- **Sounding pockets:** more soundings placed on the map, blended into the run's.
- **Shaped fixed domains:** rectangular (any width and height), elliptical or drawn on the map.
- **Southern-hemisphere storms**, and winds turned onto the map grid (storms far from the map's centre no longer
  veer north; a launch with every storm far off re-centres the map on them).
- **AMD graphics cards:** ROCm on Linux / WSL2 only (`docs/AMD.md`); on Windows they run the model on the CPU.

## Phones and tablets

The viewer works on a touch screen (signed in with a PIN, above). Up to 820 px wide it takes
a phone layout: the map fills the screen and **☰** in the header opens the settings panel over it. Picking a
map tool, or **Launch run**, closes the panel again.

- **Map:** one finger pans, two fingers pinch to zoom, tap for a click, double-tap for a double click (finishing
  a front). The map bar scrolls sideways; its **⇧ Shift** button stands in for holding Shift (Move tool: lock a
  dropped patch; dragging a low's L: move only the meeting point).
- **3-D view:** full screen. One finger turns (or looks around), two fingers pinch to zoom and move the view. The
  free and ground cameras get an on-screen pad for W A S D, down / up and faster.
- **Sounding editor, loop maker, tornado list, Skew-T Lab:** full screen; points in the sounding editor are
  dragged with a finger.
- **Chase mode:** ◀ ▶ to steer, GAS / BRAKE / HAND, CAM and ROAD buttons; drag the view to look around.
- **Replay loops** (phones and PC alike): ▶ on the replay bar plays the newest 10, 20, 30 or 60 frames (or all of
  them) at the speed picked beside it, holds the newest frame a moment and starts over; frames that arrive while it
  plays join the loop.
- **Color tables** live on the PC, so every device lists the same ones (the map bar's **+** imports more, from a
  phone too), and the table picked for each product is kept there: every device uses it the next time it opens.

- **PC dashboard:** a signed-in phone, tablet or the Android app (not the PC itself, which has Task Manager)
  gets a **PC** button in the header: the PC's CPU and each core, memory, GPU use, memory, temperature and power,
  disk and network traffic, OARHT's own process and the run's speed, live with the last 10 minutes (tap a trend for
  its value). `arhtmodelviewer/sysmon.py` reads Windows' own counters and nvidia-smi, only while a dashboard is open.

Hover tooltips do not exist on a touch screen; the **Guide** tab explains the controls.

### Android app

`android/` is OARHT for Android: the viewer in a full-screen app, in the app drawer as **OARHT**. With **Let
phones and tablets sign in** ticked, open `http://<this PC's address>:8830/app/OARHT.apk` on the phone (the sign-in
page links it on Android), allow the browser to install apps, and install it. On first start it finds the PC on the
Wi-Fi (**Find my PC**) or takes typed addresses (home and Tailscale; it tries them in order), then the PC asks for
the PIN. Once signed in, it saves every address the PC has, including the Tailscale one, so away from home
it reaches the PC with no typing (Tailscale on in the phone too). Long-press the icon for **Change PC**. File picking (color tables) and downloads (loops, surveys, 3-D
exports) work in it.

Building it again (after changing `android/`; bump `VERSION_NAME` / `VERSION_CODE` in `android/build.py` for an
update): `python android/build.py`. It needs a JDK 17 and the Android SDK in `runtime/android-sdk` (command-line
tools, `platforms;android-34`, `build-tools;34.0.0`). The signing key is made once in `runtime/android/`: keep it,
Android only installs an update signed with the same key.

## Saved setups and files

Save and load scenarios through the **Files** tab. A portable setup includes its
sounding text so another computer can use it without the original sounding path.
New setups use `oarht-setup`. Imports also accept the earlier
`arht-model-viewer-setup` and `atmosphere-sandbox-setup` formats, plus supported
run settings files.

| Path | Purpose |
| --- | --- |
| `OARHT.cmd` | Main Windows launcher |
| `Setup.cmd`, `syscheck.ps1`, `runtime-link.ps1` | Installation, hardware checks and shared-runtime discovery |
| `oarht/` | Public Python entrypoint |
| `arhtmodelviewer/` | Required simulation, radar, server and CPU-backend implementation |
| `web/` | Required browser interface and Skew-T Lab |
| `data/` | Bundled geography, radar sites, soundings and imported library assets |
| `runtime/` | Python environment, dependencies, physics tables and caches; may link to a shared installation |
| `requirements.txt`, `requirements-cpu.txt`, `constraints.txt` | Dependency pins and setup fingerprints |
| `setups/` | Saved user scenarios |
| `output/runs/<run-id>/` | Run settings, saved state and per-radar Level II exports |
| `output/cache/` | Generated caches, including retimed polling volumes |
| `crash-reports/` | One text report per crash (newest 50 kept): failed runs, GPU faults, stuck-run restarts, server errors and unexpected server exits |
| `docs/`, `tests/` | Documentation, numerical evidence and regression tests |

Experimental benchmark and stability-test folders under `output/` are separate
from normal runs. Existing user setups, imported assets, run outputs and shared
runtime files have been retained.

## Command-line startup

Run these commands from the extracted project directory in PowerShell, after setup:

```powershell
# Start the local viewer on its default port.
& '.\runtime\venv\Scripts\python.exe' -m oarht serve

# Choose another port and open the page yourself.
& '.\runtime\venv\Scripts\python.exe' -m oarht serve 8840 --no-browser

# Share the radar polling feed over LAN/VPN.
& '.\runtime\venv\Scripts\python.exe' -m oarht serve --lan

# Select the installed CPU backend.
& '.\runtime\venv\Scripts\python.exe' -m oarht serve --backend cpu
```

The normal launcher uses a supervisor that restarts the server after an
unrecoverable CUDA-context fault. Existing `ARHTMODELVIEWER_*` environment settings
and the `arhtmodelviewer` Python import namespace remain available for integrations.

## Optimizations and numerical stability

Changes from the original version include:

- CUDA boundary relaxation over border strips instead of the entire 3-D field.
- One host transfer per patch for the original three CFL reductions.
- Fused map-code encoding with multiply/add contraction disabled to preserve
  rounding, plus batched map and swath transfers and fewer temporary arrays.
- Reuse of matching radar export codes for the display, one composite-reflectivity
  reduction and cached scan schedules.
- Frame compression on one CPU worker, with at most two pending snapshots,
  ordered publication and stop/error handling.
- Packed RGBA raster copying, distance-weighted hodograph editing, stable drag
  coordinates, remembered color-table choices and family-specific unit conversion.
- Radar clutter noise (lattice hash and value noise) in one fused kernel each instead of
  about ten operations per call: 5.2 ms instead of 35.6 ms for 24 calls on an RTX 5060 Ti, and
  `add_contamination` 3.5 s down to 1.3 s of a 30-minute 1 km run's profile. On the CPU backend
  (4 cores / 8 threads) the same kernels take 12.4 ms instead of 483 ms for 20 calls. Output is
  bit-identical on both backends; GPU Level II exports matched byte for byte (12 of 12 volumes).
- Radar PPIs are drawn on the GPU with WebGL 2: a fragment shader finds each device pixel's gate,
  with the same smoothing rules, so panning and zooming no longer recompute the image in
  JavaScript (previously 12–340 ms per redraw at 1080p–1440p). Without WebGL 2, or after a lost
  context, the viewer uses the JavaScript renderer.
- Clear-air radar echo is computed only at gates whose beam is low enough to carry it (about 15% of
  them; the rest added exactly zero), in float32 instead of float64. The echo differs from the
  float64 layer by under 0.001 dB, so exported Level II bytes differ slightly from earlier builds.
- gpuwm's scheme health words are recorded on the GPU and read once per model step (its
  `HealthLedger`), instead of stalling the GPU queue at every scheme. A flagged step raises the same
  gpuwm error before the clock advances; healthy runs are byte-identical with it on or off
  (`EngineOptions.defer_health`). CUDA only.
- With both, the 1 km benchmark case measured 88 ms per step against 93 ms with the deferral off
  (same build) and about 107 ms per step before these two changes, in separate sessions.
- The CPU backend sizes its kernel thread pool from the processors the process may use (its
  Windows affinity mask), not from the whole machine. Level II compression uses the same count
  (usable CPUs less two, 2–12) and only 2 workers on the CPU backend, whose kernels already keep
  every core busy.

Fused kernels round with explicit `__*_rn` intrinsics. In a run, gpuwm's compiler hook makes
CuPy drop `ElementwiseKernel` options, so an `--fmad=false` option had stopped protecting the
map-code encoder: vorticity and UH codes could differ from the separate operations at
half-integer boundaries. That is fixed and covered by a test that installs the hook.

Earlier local component benchmarks on an RTX 5060 Ti measured:

| Component | Before | After | Local speedup |
| --- | ---: | ---: | ---: |
| Boundary relaxation | 0.2582 ms | 0.1089 ms | 2.37x |
| Raster pixel-copy loop, Node benchmark | 1.7133 ms | 0.4516 ms | 3.79x |
| Nine map products | 2.0406 ms | 1.3008 ms | 1.57x |
| Radar export plus display encoding | 3.2640 ms | 2.2428 ms | 1.46x |

These are component gains. The matched actual-directory benchmark below measured
a much smaller complete-run difference; a repeatable large whole-application
speedup has not been established.

### Original versus optimized: complete two-hour runs

Source snapshots came from `D:\ARHT-MODEL Viewer` and `D:\.Optimized Model`, using
identical data, dependencies and settings. Each measured case ran two simulated
hours at 1 km, on a 160 km domain, with the default sounding, Thompson physics,
seed 731 and KTLX radar/export. Refinement was disabled for this matched comparison.
The order was original / optimized / optimized / original after separate warmups.

| Version | First run | Second run | Median workload time |
| --- | ---: | ---: | ---: |
| Original | 131.98 s | 134.33 s | 133.15 s |
| Optimized OARHT | 132.21 s | 130.07 s | 131.14 s |

The optimized median was about **1.5% shorter**, while also generating both new
1 km wind products. This small difference is comparable to observed run-to-run
variation; two trials per version do not establish a general speedup.

All four completed at 7,205.25 simulated seconds, the first normal step after the
7,200 s target, with 1,225 steps, 120 frames and 48 decoded Level II volumes each.
Final state arrays, timestep/CFL histories, existing display products and exported
Level II files matched bit for bit. All 203 audited final arrays were finite in
each run, with no health failures or rollbacks. No boundary rescue was needed in
these matched cases. Source, data and physics-table hashes remained unchanged.
Timing includes build, stepping, normal outputs, autosave and completed exports;
terminal validation and GPU release are excluded. Full protocol and artifacts are
in [latest verification](docs/latest-verification.md).

The optimizations retain the model's equations, precision, physical coefficients,
adaptive-step decisions and numerical safeguards. CUDA Graph replay remains disabled:
the experiment conflicts with a synchronous health-check transfer required by the
current solver.

### Two-hour verification

An earlier build completed a two-hour, 1 km test with a 160 x 160 km
domain, the default May 3, 1999 sounding, Thompson aerosol-aware microphysics,
seed 731 and KTLX radar/export enabled:

- 1,225 active steps; final model time 7,205.25 s, the first normal step boundary
  after the 7,200 s target.
- About 137 s wall time on the test PC.
- No detected non-finite values across 203 monitored arrays; no native health
  failures or rollbacks; 12 checkpoints saved.
- Adaptive timesteps from 4.75 to 6.0 s, with a largest sampled vertical wind of
  92.55 m/s.
- 120 frames and 48 completed Level II volumes; every exported volume decoded.

Earlier matched before/after runs retained all checked state arrays, timestep/CFL
values, frame payloads and Level II files bit for bit. The finite tests cover their
recorded setups; CPU-kernel simulation is verified only for short 5 km runs, and visual browser testing remains
unverified in this environment.

The latest integrated test also completed **7,200 simulated seconds** with a 1 km
parent, a 40 km / 500 m outer nest and a 16 km / 250 m inner nest. It used the same
sounding, physics, seed and KTLX output, with stationary grid motion to exercise
storm movement and boundary rescue:

- 1,200 active steps in 308.27 s wall time; 6 s timestep throughout.
- 26 finite-value scans, covering up to 609 parent/nest state arrays per scan;
  no detected non-finite arrays, health failures or rollbacks; 12 checkpoints.
- Maximum recorded horizontal/vertical CFL: 0.619 / 1.093.
- 120 frames and 48 decoded Level II volumes, with no pending exports.
- Actual domain-rim rescue preserved the outer and inner nests. Ownership showed
  no reversals or duplicates. Sustained-strength handoff and resolved split behavior
  are covered by deterministic regressions; no strength handoff occurred naturally
  during this run.

See [latest verification and directory comparison](docs/latest-verification.md)
for raw artifacts and the matched original-versus-optimized benchmark.

## Development checks

```powershell
node --test tests/web.test.cjs
& 'runtime/venv/Scripts/python.exe' -m unittest discover -s tests -p 'test_*.py' -v
```

The maintained suite covers encoding, CUDA boundary behavior, frame ownership,
1 km wind and radial products, storm identity, nest ownership, domain clearance,
warning exports, palette memory, editing, setup imports and the supervisor restart
path. CUDA tests need the GPU runtime; full
CPU-kernel testing also needs the pinned CPU compiler.

The latest check passed all **65 Python tests and 15 Node tests**, plus GPU smoke runs of the 12 and 5 km grids, a 2-hour 3 km run with focus-ranked 1 km nests (`output/feature-smoke/`) and complete CPU-backend runs of the 5 km grid on 4 cores / 8 threads (`output/cpu-check/`). The earlier final
viewer review also fixed stale map cursor readings after switching to an
unavailable radar product.

Detailed evidence:

- [Latest features, nested stability run and original-directory benchmarks](docs/latest-verification.md).
- [Two-hour stability test and complete change list](docs/two-hour-stability.md).
- [OARHT pipeline optimization results and CUDA Graph experiment](docs/oarht-results.md).
- [Initial CUDA and UI optimization results](docs/optimization-results.md).
- [OARHT optimization plan](docs/oarht-plan.md).

## Troubleshooting

- **The page does not open:** keep the launcher window open, read its error and
  try `http://127.0.0.1:8830/` in the browser. Use the command-line port option if
  another service occupies that port.
- **The model waits without advancing:** check that the setup contains a storm,
  initiation area, automatic initiation or simulated-weather activity.
- **Setup or a physics-table check fails:** run `Setup.cmd` again and read the
  reported failure. Use `Setup.cmd tempo` for the optional TEMPO tables.
- **A CPU kernel cannot compile:** run `Setup.cmd cpu` to install/check the CPU
  runtime, including its pinned compiler.
- **Old UI behavior persists after updating:** restart the application and press
  **Ctrl+F5** in the browser.
- **OARHT crashed or restarted on its own:** look in `crash-reports/` for the newest file. It
  names what failed and holds the Python stack, even for a native crash. Include it when
  reporting the problem.
- **GR2Analyst shows no data:** check export is enabled, a complete radar volume
  exists, and the polling address matches the PC and port running OARHT.

## Credits

OARHT builds on ArWen's `gpuwm` WRF core from FahrenheitResearch. The application
credits Wazap as its creator and Garammasala for adaptation. The rebrand retains
those credits and the underlying project's attribution.

Upstream: [Atmos-WRF](https://github.com/Atmos-WRF/atmoswrf), Apache License 2.0 (`LICENSE`, `NOTICE`).
OARHT is a modified version of it: its own speed, memory and stability work, nest handling and hurricane
mode are described above and in `docs/`.

'use strict';
// OARHT front end: setup, run control, map products, radars, replay.

const $ = id => document.getElementById(id);
const api = async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = r.status + '';
    try { msg = (await r.json()).error || msg; } catch (e) { /* binary */ }
    throw new Error(msg);
  }
  return r;
};
const getJSON = async (path, body) => (await api(path, body)).json();

// the grid products' menu, grouped like a model viewer's: forecast.js MENU
const RADAR_PRODUCTS = [
  ['REF', 'Radar: base reflectivity 0.5°'], ['VEL', 'Radar: base velocity'], ['SRV', 'Radar: storm-relative velocity'],
  ['ZDR', 'Radar: differential reflectivity'], ['RHO', 'Radar: correlation coefficient'], ['SW', 'Radar: spectrum width'],
];
const LEGEND_RANGE = {
  dbz: [-10, 80, 10], vel: [-60, 60, 20], zdr: [-2, 6, 1], cc: [0.2, 1.05, 0.1], sw: [0, 20, 4], thp: [-12, 5, 3],
  w: [0, 80, 10], uh: [0, 2000, 250], wspd: [0, 55, 10], vort: [-0.05, 0.25, 0.05], rain: [0, 8, 1],
  ir: [-90, 40, 10], sst: [20, 32, 2], slp: [900, 1020, 20], hwind: [0, 75, 15], ef: [25, 100, 15],
  etops: [0, 20, 2],
  // real data's maps (initdata.js)
  t2m: [-20, 110, 10], td2m: [0, 80, 10], rh: [0, 100, 10], mph: [0, 70, 10], cape: [0, 5000, 1000], srh: [0, 600, 100],
  scp: [0, 20, 4], cin: [-500, 0, 100], shear: [0, 100, 20], stp: [0, 10, 2], kt850: [0, 100, 20], kt: [0, 200, 40],
  t850: [-30, 30, 10], pwat: [0, 2.5, 0.5],
};

const S = {
  defaults: null, setup: null, snd: null, run: null, frames: [], frameIdx: -1, live: true,
  product: 'cref', radar: null, sites: [], cities: [], palettes: [], palCache: {}, paletteChoices: {},
  warnColors: { SPS: '#ffe4b5', SVR: '#ffff00', TOR: '#ff0000', TORR: '#ff00ff', TORP: '#a020f0', TORE: '#ffffff' },   // until /api/warning_colors answers
  tool: 'pan', soundingFiles: [], lastFrameCount: -1, playing: false, mapKey: '',
  hover: null, rasterInfo: null, ppiInfo: null, fetching: false, frameAgain: false,
};
let map;

// ------------------------------------------------------------------ boot
async function boot() {
  map = new MapView($('map'));
  map.overlay = drawOverlay;
  map.onClick = onMapClick;
  map.onHover = onHover;
  map.onDragRect = onZoneDrawn;
  map.onDragPath = onBrushPainted;
  map.onDblClick = () => { if (S.tool === 'front') Fronts.finish(); else if (S.tool === 'domshape') finishDomainShape(); };
  map.onPress = (x, y, e) => S.tool === 'pan' ? Fronts.press(x, y, e) : S.tool === 'move' ? moveGrab(x, y) : null;  // drag the L
  map.grabbable = (x, y) => (S.tool === 'pan' && !!Fronts.lowAt(x, y)) || (S.tool === 'move' && !!moveHit(x, y));
  bindUI();
  bindTouch();
  await applyRole();
  const d = await getJSON('/api/defaults');
  S.defaults = d;
  try {                               // synoptic mode's scenarios (synoptic.py)
    const ss = await getJSON('/api/synoptic/status');
    S.synScenarios = ss.scenarios;
    Syn.init(ss.scenarios);
  } catch (e) { Syn.init(null); }
  if (d.backend) {                    // what runs ArWen: the NVIDIA card or the processor (backend.py)
    const sub = document.querySelector('.brand .sub');
    sub.textContent = d.cpu ? 'ArWen WRF core · CPU' : 'ArWen WRF core · GPU';
    sub.classList.toggle('cpu', !!d.cpu);
    sub.title = d.backend + (d.cpu ? ': no NVIDIA card, so the model runs on the processor (much slower: use 2-3 km grids, 5-12 km on 4-6 cores)' : '');
  }
  showPollLinks(d.poll);
  S.setup = JSON.parse(JSON.stringify(d.settings));
  S.setup.persistence = 0;               // pure physics by default: the staying-power lift is opt-in
  S.setup.boundaries = S.setup.boundaries || [];
  S.setup.nudgers = S.setup.nudgers || [];
  Fronts.init(d.boundary_kinds);
  for (const [k, g] of Object.entries(d.grids)) $('grid').add(new Option(`${g.label}  (dt ${g.dt} s, ${g.nz} levels)`, k));
  fillPhysics(d);
  for (const [group, items] of Forecast.MENU.concat([['Radar (selected site)', RADAR_PRODUCTS]])) {
    const og = document.createElement('optgroup');
    og.label = group;
    for (const [k, l] of items) og.appendChild(new Option(l, k));
    $('product').appendChild(og);
  }
  buildProductBrowser();
  buildOutputs();
  S.soundingFiles = await getJSON('/api/soundings');
  fillSoundingList('');
  fillPocketList('');
  S.palettes = await getJSON('/api/palettes');
  try { S.paletteChoices = await getJSON('/api/palette_choices'); } catch (e) { /* defaults */ }
  getJSON('/api/warning_colors').then(applyWarnColors).catch(() => {});   // the NWS colours meanwhile
  const st = await getJSON('/api/state');
  if (st.status && st.status !== 'none') adoptRun(st);
  applySetupToForm();
  await loadSounding(S.setup.sounding);
  await reloadMap();
  setInterval(poll, 1000);
  setInterval(libraryPoll, 1500);
  libraryPoll(true);
  poll();
  checkUpdate(true);
  setInterval(() => checkUpdate(false), 60000);
  // and when the tab comes back into view: an update made while it was in the background shows at once
  document.addEventListener('visibilitychange', () => { if (!document.hidden) checkUpdate(false); });
}

// OARHT's own code changed since its server started (server.py _update_state): reloading the page (Ctrl+F5)
// restarts the server on it -- at once with no run going, else a note with a button (restarting ends the run).
// The page's own files changed since this page loaded them (u.page, their digest): a note to reload, on every
// device (the run goes on; nothing restarts)
let pageDigest = null, updateDismissed = '';
async function checkUpdate(onLoad) {
  let u;
  try { u = await getJSON('/api/update'); } catch (e) { return; }
  if (pageDigest === null) pageDigest = u.page;
  const server = u.changed && u.supervised && u.restart;           // restart: this PC's page
  if (server && !u.busy && onLoad) { await restartForUpdate(false); return; }
  const kind = server ? 'server' : (u.page && u.page !== pageDigest ? 'page' : '');
  // "Later" holds until the files change again
  const key = kind && kind + (kind === 'server' ? u.code : u.page);
  const old = $('updateNote');
  if (old && old.dataset.key !== key) old.remove();
  if (!kind || $('updateNote') || updateDismissed === key) return;
  const d = document.createElement('div');
  d.id = 'updateNote'; d.dataset.key = key;
  d.style.cssText = 'position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:9999;padding:8px 12px;' +
    'border-radius:8px;background:#1e3a5f;color:#e6f0ff;font:13px Segoe UI,sans-serif;box-shadow:0 2px 10px rgba(0,0,0,.4)';
  d.innerHTML = kind === 'server'
    ? 'OARHT was updated. <button id="updateNow">Restart on it now</button> <span style="opacity:.75">' +
      (u.busy ? '(ends the run)' : '') + '</span> <button id="updateLater">Later</button>'
    : 'OARHT\'s page was updated. <button id="updateNow">Reload</button> <span style="opacity:.75">(the run goes on)' +
      '</span> <button id="updateLater">Later</button>';
  document.body.appendChild(d);
  $('updateNow').onclick = () => kind === 'server' ? restartForUpdate(u.busy) : location.reload();
  $('updateLater').onclick = () => { updateDismissed = key; d.remove(); };
}

async function restartForUpdate(force) {
  setStatus('idle', 'Updating OARHT…');
  try { await api('/api/update/restart', { force: !!force }); }
  catch (e) { alert('Update: ' + e.message); return; }
  await new Promise(r => setTimeout(r, 1500));
  for (let i = 0; i < 180; i++) {               // the server goes down and comes back on the new code: then reload
    try { const u = await getJSON('/api/update'); if (!u.changed) { location.reload(); return; } } catch (e) { /* down */ }
    await new Promise(r => setTimeout(r, 1000));
  }
  setStatus('error', 'Server did not come back');
}

function adoptRun(st) {
  S.run = st;
  S.setup = JSON.parse(JSON.stringify(st.settings));
  if (S.setup.persistence === undefined) S.setup.persistence = 0;
  S.setup.boundaries = S.setup.boundaries || [];
  S.setup.nudgers = S.setup.nudgers || [];
}

// a saved setup (or one someone sent) becomes the setup for the next run (presets.js); no run is going
async function useSetup(settings) {
  S.setup = { ...JSON.parse(JSON.stringify(S.defaults.settings)), ...JSON.parse(JSON.stringify(settings)) };
  if (S.setup.persistence === undefined) S.setup.persistence = 0;
  for (const k of ['storms', 'zones', 'radars', 'boundaries', 'nudgers', 'cyclones']) S.setup[k] = S.setup[k] || [];
  applySetupToForm();
  await loadSounding(S.setup.sounding);
  await recenterSetup();
  fillRadarSelect();
  map.redraw();
}

// ------------------------------------------------------------------ setup form
function applySetupToForm() {
  const s = S.setup;
  applyOutputs();
  $('lat0').value = s.map.lat0; $('lon0').value = s.map.lon0;
  $('startTime').value = s.start_time.replace('Z', '').slice(0, 16);
  $('grid').value = s.grid;
  const dom = s.domain || {};
  $('domainMode').value = dom.mode === 'fixed' ? 'fixed' : 'unlimited';
  $('domainSize').value = dom.size_km || 160;
  $('domainSizeY').value = dom.size_km_y || dom.size_km || 160;
  $('domainShape').value = ['ellipse', 'custom'].includes(dom.shape) ? dom.shape : 'rect';
  S.domainPolygon = dom.polygon || null;
  $('domainMax').value = dom.max_km > 0 ? dom.max_km : '';
  const rf = s.refine || {};
  $('refineRatio').value = String(rf.ratio || 0);
  $('refineKm').value = rf.size_km || 40;
  $('refineMax').value = rf.max || 2;
  $('refineInner').value = String(rf.inner_ratio || 0);
  $('refineInnerKm').value = rf.inner_km || 16;
  $('refineRow').classList.toggle('hidden', !(+$('refineRatio').value));
  const tr = s.terrain || {};
  $('terrainKind').value = tr.on ? (tr.kind || 'real') : '';
  $('terrainScale').value = tr.scale ?? 1;
  $('terrainH').value = tr.height_m ?? 800;
  $('terrainA').value = tr.half_width_km ?? 10;
  $('terrainX').value = tr.x_km ?? 0;
  $('terrainY').value = tr.y_km ?? 0;
  $('terrainAngle').value = tr.angle_deg ?? 0;
  $('terrainLen').value = tr.length_km ?? 0;
  showTerrain();
  showDomain();
  $('physSuite').value = s.physics.suite || '';
  const mpWant = String(s.physics.mp_physics || 28);
  if (![...$('physMp').options].some(o => o.value === mpWant))    // a setup with a scheme no longer listed
    $('physMp').add(new Option(`Scheme ${mpWant} (no longer listed)`, mpWant));
  $('physMp').value = mpWant;
  $('soilMoist').value = s.physics.soil_moisture ?? 0.25;
  $('vegFrac').value = s.physics.vegetation ?? 50;
  showSuite();
  const gm = s.grid_motion || 'rm';
  $('gridMotion').value = Array.isArray(gm) ? 'custom' : gm;
  if (Array.isArray(gm)) { $('gridU').value = gm[0]; $('gridV').value = gm[1]; }
  $('gridFollowMin').value = String(s.grid_follow_min || 10);
  showGridMotion();
  $('optCor').checked = s.physics.coriolis !== false;
  $('optDrag').checked = s.physics.surface_drag !== false;
  $('optLes').checked = !!s.physics.les;
  $('optSteady').checked = !!(s.engine && s.engine.steady_environment);
  $('optFastDiff').checked = !(s.engine && s.engine.fast_diffusion === false);
  $('persist').value = s.persistence; $('persistVal').textContent = (+s.persistence).toFixed(2);
  $('graupelEcho').value = Math.round(100 * (s.physics.graupel_echo ?? 1));
  const hw = s.physics.hook_wrap || {};
  $('optHookWrap').checked = !!hw.on; $('hookWrapGain').value = hw.gain || 1;
  const hsl = s.hook_slim || {};
  $('optHookSlim').checked = !!hsl.on; $('hookSlimStrength').value = hsl.strength || 1;
  $('hookSlimStyle').value = HOOK_STYLES.includes(hsl.style) ? hsl.style : 'slim';
  $('hookSlimLen').value = +hsl.length_km || 0;
  const sh = s.physics.surface_heat || {};
  $('optSfcHeat').checked = !!sh.on; $('sfcHeatScale').value = sh.scale || 0.8;
  $('speed').value = String(s.speed_limit || 0);
  $('frameEvery').value = String(s.frame_interval || 60);
  // the sounding's own changes, so reloading it (loadSounding reads them from the form) keeps them
  $('lsW').value = (s.large_scale || {}).w_cms || 0;
  $('lsTop').value = (s.large_scale || {}).top_km || 10;
  $('lsRh').value = Math.round(100 * ((s.large_scale || {}).rh_max || 0.99));
  $('lsEnd').value = (s.large_scale || {}).end_min || 0;
  $('lsDry').value = Math.round(100 * ((s.large_scale || {}).rh_after || 0));
  const heat = (s.sounding || {}).heating || {};
  $('heatHours').value = heat.hours || 0;
  $('heatFlux').value = heat.flux || 300;
  const mix = (s.sounding || {}).mix;
  $('mixOn').checked = !!(mix && mix.depth);
  if (mix && mix.depth) { $('mixDepth').value = mix.depth; $('mixHeat').value = mix.heat || 0; }
  const moist = (s.sounding || {}).moist || {};
  $('moistDtd').value = moist.dtd || 0;
  $('moistDepth').value = moist.depth || 100;
  const mid = (s.sounding || {}).mid_moist || {};
  $('midRh').value = mid.rh || 0;
  $('midBottom').value = mid.bottom || 750;
  $('midTop').value = mid.top || 450;
  const eml = (s.sounding || {}).eml || {};
  $('emlOn').checked = !!eml.on;
  $('emlBase').value = eml.base || 800;
  $('emlTop').value = eml.top || 550;
  $('emlLapse').value = eml.lapse || 8.5;
  $('emlInv').value = eml.inversion ?? 2;
  $('emlRh').value = eml.rh || 30;
  const cap = (s.sounding || {}).cap || {};
  $('capCin').value = cap.cin || 0;
  $('capBase').value = cap.base || 100;
  $('windScale').value = (s.sounding || {}).wind_scale || 1;
  $('iceCap').checked = (s.sounding || {}).ice_cap !== false;
  const jet = (s.sounding || {}).llj || {};
  $('lljSpeed').value = jet.speed || 0;
  $('lljHeight').value = jet.height || 750;
  const aloft = (s.sounding || {}).aloft || {};
  $('aloftSpeed').value = aloft.speed || 0;
  $('aloftBase').value = (aloft.base || 5000) / 1000;
  applyAutoToForm();
  Syn.apply(s.synoptic);
  Trop.apply(s);
  renderLists();
}

function readSetupFromForm() {
  const s = S.setup;
  // a new outbreak every run (the server draws a seed, kept in settings.json), unless asked to repeat the last
  if (!$('keepSeed').checked) delete s.seed;
  s.map = { lat0: +$('lat0').value, lon0: +$('lon0').value };
  s.start_time = ($('startTime').value || '2011-04-27T20:00') + ':00Z';
  s.grid = $('grid').value;
  s.domain = { mode: $('domainMode').value, size_km: domainKm(), size_km_y: domainKmY(), max_km: domainMaxKm(),
    shape: $('domainShape').value };
  if (s.domain.shape === 'custom') {
    if (S.domainPolygon && S.domainPolygon.length >= 3) s.domain.polygon = S.domainPolygon;
    else s.domain.shape = 'rect';
  }
  s.grid_motion = gridMotionFromForm();
  s.grid_follow_min = +$('gridFollowMin').value;
  s.large_scale = ascentFromForm();
  s.refine = { ratio: +$('refineRatio').value, size_km: Math.min(400, Math.max(4, +$('refineKm').value || 40)),
    max: Math.min(12, Math.max(1, Math.round(+$('refineMax').value || 2))),
    inner_ratio: +$('refineInner').value, inner_km: Math.min(200, Math.max(2, +$('refineInnerKm').value || 16)) };
  const tk = $('terrainKind').value;
  s.terrain = tk ? { on: true, kind: tk, scale: Math.min(5, Math.max(0, +$('terrainScale').value || 0)),
    height_m: Math.min(4000, Math.max(0, +$('terrainH').value || 0)),
    half_width_km: Math.min(100, Math.max(1, +$('terrainA').value || 10)),
    x_km: +$('terrainX').value || 0, y_km: +$('terrainY').value || 0,
    angle_deg: +$('terrainAngle').value || 0, length_km: Math.max(0, +$('terrainLen').value || 0) } : { on: false };
  s.physics = { coriolis: $('optCor').checked, surface_drag: $('optDrag').checked, z0: 0.1,
    mp_physics: +$('physMp').value, suite: $('physSuite').value || null, les: $('optLes').checked,
    soil_moisture: +$('soilMoist').value, vegetation: +$('vegFrac').value,
    graupel_echo: Math.min(1, Math.max(0, ($('graupelEcho').value === '' ? 100 : +$('graupelEcho').value) / 100)),
    hook_wrap: { on: $('optHookWrap').checked, gain: Math.min(1.5, Math.max(0.5, +$('hookWrapGain').value || 1)) },
    surface_heat: { on: $('optSfcHeat').checked,
      scale: Math.min(1.5, Math.max(0.25, +$('sfcHeatScale').value || 0.8)) } };
  s.engine = { steady_environment: $('optSteady').checked, fast_diffusion: $('optFastDiff').checked };
  s.persistence = +$('persist').value;
  s.hook_slim = hookSlimFromForm();
  s.speed_limit = +$('speed').value;
  s.frame_interval = +$('frameEvery').value;
  s.auto_storms = readAutoForm();
  s.synoptic = Syn.read();
  s.hurricane = Trop.read();
  s.cyclones = s.cyclones || [];
  return s;
}

// a fixed-size domain: one square that follows its storms but never grows (engine.Engine.fixed);
// an unlimited one whose patches grow up to a largest size (engine.Engine.cap), 0 = no limit
const domainKm = () => { const v = parseFloat($('domainSize').value); return isFinite(v) ? Math.max(48, v) : 160; };
const domainKmY = () => { const v = parseFloat($('domainSizeY').value); return isFinite(v) ? Math.max(48, v) : domainKm(); };
const domainMaxKm = () => { const v = parseFloat($('domainMax').value); return isFinite(v) && v > 0 ? Math.max(48, v) : 0; };

function domainCells(km, g, kmY) {
  // the engine rounds each side up to whole 16-cell blocks; cell_bytes is its GPU memory per cell
  const n = Math.max(32, Math.ceil(km * 1000 / g.dx / 16) * 16);
  const ny = Math.max(32, Math.ceil((kmY || km) * 1000 / g.dx / 16) * 16);
  const gb = n * ny * g.nz * (S.defaults.cell_bytes || 600) / 2 ** 30;
  return `${n}×${ny} cells at ${g.label}: about ${gb < 1 ? gb.toFixed(2) : gb.toFixed(1)} GB of GPU memory`;
}

// a fixed domain's outline drawn on the map (Draw the shape): its corners in km while drawing
function finishDomainShape() {
  const P = (S.shapeDraft || []).filter((p, i, a) => !i || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 0.5);
  S.shapeDraft = null;
  setTool('pan');
  if (P.length < 3) { alert('The shape needs at least three corners.'); return; }
  const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const w = Math.max(48, x1 - x0), h = Math.max(48, y1 - y0);
  S.domainPolygon = P.map(([x, y]) => [+((x - x0) / w).toFixed(4), +((y - y0) / h).toFixed(4)]);
  S.domainShapeAt = [x0, y0, w, h];
  $('domainSize').value = Math.round(w); $('domainSizeY').value = Math.round(h);
  $('domainShape').value = 'custom';
  showDomain(); map.redraw();
}

function drawDomainShape(g, m) {
  const line = (pts, closed) => {
    g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = m.toScreen(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    if (closed) g.closePath(); g.stroke();
  };
  g.save(); g.lineWidth = 2; g.strokeStyle = 'rgba(120,200,255,.85)';
  if (S.shapeDraft && S.shapeDraft.length) { g.setLineDash([4, 3]); line(S.shapeDraft, false); }
  const run = S.run, p0 = run && run.domain_shape && run.patches && run.patches[0];
  if (p0) {                                    // the running fixed domain's shape, in its box
    const w = p0.x1 - p0.x0, h = p0.y1 - p0.y0;
    g.setLineDash([]); line(run.domain_shape.map(([fx, fy]) => [(p0.x0 + fx * w) / 1000, (p0.y0 + fy * h) / 1000]), true);
  } else if (!runActive() && S.domainPolygon && S.domainShapeAt && $('domainShape').value === 'custom') {
    const [x0, y0, w, h] = S.domainShapeAt;         // where it was drawn (the run puts it on its storms)
    g.setLineDash([8, 6]); line(S.domainPolygon.map(([fx, fy]) => [x0 + fx * w, y0 + fy * h]), true);
  }
  g.restore();
}

// the grid's motion (CM1's umove/vmove): a named motion, "follow", or [umove, vmove] in m/s
function gridMotionFromForm() {
  const v = $('gridMotion').value;
  if (v !== 'custom') return v;
  const n = id => { const x = parseFloat($(id).value); return Number.isFinite(x) ? Math.max(-60, Math.min(60, x)) : 0; };
  return [n('gridU'), n('gridV')];
}

function showGridMotion() {
  const v = $('gridMotion').value;
  $('gridFollowRow').classList.toggle('hidden', v !== 'follow');
  $('gridCustomRow').classList.toggle('hidden', v !== 'custom');
  if (v === 'custom' && $('gridU').value === '' && $('gridV').value === '') {
    // start from the motion the grid has now, or the sounding's Bunkers right mover
    const m = (runActive() && S.run.grid_motion) || (S.snd && S.snd.diag && S.snd.diag.rm) || [0, 0];
    $('gridU').value = (+m[0]).toFixed(1);
    $('gridV').value = (+m[1]).toFixed(1);
  }
  renderGridNow();
}

// the running run's large-scale ascent now, and the buttons that change it (sim._set_large_scale)
function renderAscentNow() {
  const st = runActive() && !S.detached ? S.run : null;
  $('lsNowRow').classList.toggle('hidden', !st || !!st.synoptic);
  if (!st || st.synoptic) return;
  const a = st.large_scale;
  let txt;
  if (!a) txt = 'This run has no large-scale ascent: set one above and Use for this run to start it (it comes in over 10 min).';
  else {
    const now = a.now_cms, mins = st.t / 60;
    const state = now <= 0.005 ? 'stopped' : a.end_min > 0 && a.end_min > mins
      ? `stops at +${Math.round(a.end_min)} min` + (a.end_min - mins <= 10.01 ? ' (tapering off)' : '')
      : (a.on !== undefined && a.on < 1 ? 'coming in' : 'all run');
    txt = `This run's ascent: ${now.toFixed(1)} of ${a.w_cms.toFixed(1)} cm/s, ${state}. Lifted ${(a.lift_m / 1000).toFixed(1)} km so far ` +
      `(5 km is ${a.dth_5km >= 0 ? '+' : ''}${(+a.dth_5km).toFixed(1)} K); humidity held to ${Math.round(100 * a.rh_now)} %` +
      (a.rh_after < a.rh_max ? `, drying back to ${Math.round(100 * a.rh_after)} % after it stops` : '') + '.';
  }
  if ($('lsNow').textContent !== txt) $('lsNow').textContent = txt;
  $('lsStop').disabled = !a || a.now_cms <= 0.005 || (a.end_min > 0 && a.end_min - st.t / 60 <= 10.01);
}

const HOOK_STYLES = ['hp', 'stubby', 'wrapped', 'classic'];     // radar.HOOK_STYLES besides slim
function hookSlimFromForm() {
  return { on: $('optHookSlim').checked, strength: Math.min(2, Math.max(0.25, +$('hookSlimStrength').value || 1)),
    style: HOOK_STYLES.includes($('hookSlimStyle').value) ? $('hookSlimStyle').value : 'slim',
    length_km: Math.min(15, Math.max(0, +$('hookSlimLen').value || 0)) };
}

function ascentFromForm() {
  return { w_cms: Math.max(0, +$('lsW').value || 0), top_km: Math.min(16, Math.max(4, +$('lsTop').value || 10)),
           rh_max: Math.min(99, Math.max(80, +$('lsRh').value || 99)) / 100,
           end_min: Math.max(0, +$('lsEnd').value || 0),
           rh_after: (+$('lsDry').value > 0 ? Math.min(99, Math.max(80, +$('lsDry').value)) : 0) / 100 };
}

// what the running run's grid does now, and the button that hands it the motion chosen above
function renderGridNow() {
  const st = runActive() && !S.detached ? S.run : null;
  $('gridNowRow').classList.toggle('hidden', !st || !st.grid_motion);
  if (!st || !st.grid_motion) return;
  const [u, v] = st.grid_motion;
  const sp = Math.hypot(u, v), dir = Math.round((Math.atan2(u, v) * 180 / Math.PI + 360) % 360);
  let txt = `This run's grid: ${sp.toFixed(1)} m/s toward ${dir}° (umove ${u.toFixed(1)}, vmove ${v.toFixed(1)})`;
  const f = st.follow;
  if (st.ground_fixed) {
    const dm = st.domain_motion;
    txt += ', fixed to the ground by its physics suite; ' + (dm
      ? `the domain moves instead at ${Math.hypot(dm[0], dm[1]).toFixed(1)} m/s toward ${Math.round((Math.atan2(dm[0], dm[1]) * 180 / Math.PI + 360) % 360)}°.`
      : 'the domain follows its storms.');
  }
  else if (f) {
    const next = Math.max(0, f.next - st.t);
    txt += f.measured ? `, following the storms (measured ${Math.hypot(...f.measured).toFixed(1)} m/s toward ` +
      `${Math.round((Math.atan2(f.measured[0], f.measured[1]) * 180 / Math.PI + 360) % 360)}°)` :
      ', following the storms (measuring: needs 15 min of a deep updraft)';
    txt += next > 0 ? `; next check in ${Math.ceil(next / 60)} min.` : '; checking at the next re-fit.';
  } else txt += '; a domain at its size limit moves with it.';
  setHTML('gridNow', esc(txt));
  $('gridApply').disabled = false;          // a suite's run: sets how its domain moves
}

// ------------------------------------------------------------------ panel helpers
// a drop-down's body sliding open or shut: its height between 0 and its own, fading in or out (show() makes it
// visible first, done() hides it after); at once with reduced motion or no Web Animations
function slide(el, open, show, done) {
  if (open) show();
  const still = !el.animate || matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (el._slide) { el._slide.onfinish = null; el._slide.cancel(); }
  if (still) { if (!open && done) done(); return; }
  const h = el.scrollHeight, cs = getComputedStyle(el), pt = cs.paddingTop, pb = cs.paddingBottom;
  const shut = { height: '0px', paddingTop: '0px', paddingBottom: '0px', opacity: 0 }, full = { height: h + 'px', paddingTop: pt, paddingBottom: pb, opacity: 1 };
  el.style.overflow = 'hidden';
  el._slide = el.animate(open ? [shut, full] : [full, shut], { duration: Math.min(320, 140 + h * 0.4), easing: 'cubic-bezier(.2, .7, .2, 1)' });
  el._slide.onfinish = () => { el._slide = null; el.style.overflow = ''; if (!open && done) done(); };
}
// Each section of a tab (an h3 and what follows it, up to the next h3) folds away with a click on its heading;
// which ones are folded is remembered in this browser.
function makeCollapsible() {
  let folded = new Set();
  try { folded = new Set(JSON.parse(localStorage.getItem('arht.folded') || '[]')); } catch (e) { /* none */ }
  const save = () => { try { localStorage.setItem('arht.folded', JSON.stringify([...folded])); } catch (e) { /* private window */ } };
  for (const h of document.querySelectorAll('.panel-main .tab h3')) {
    const body = document.createElement('div');
    body.className = 'sec-body';
    let n = h.nextSibling;
    while (n && !(n.nodeType === 1 && n.tagName === 'H3')) { const next = n.nextSibling; body.appendChild(n); n = next; }
    h.after(body);
    const key = h.closest('.tab').id + '/' + h.textContent.trim();
    h.classList.add('fold');
    h.tabIndex = 0;
    h.title = 'Click to fold or unfold this section';
    const set = on => { h.classList.toggle('folded', on); body.classList.toggle('hidden', on); };
    set(folded.has(key));
    const toggle = () => {
      const on = !h.classList.contains('folded');
      h.classList.toggle('folded', on);
      slide(body, !on, () => body.classList.remove('hidden'), () => body.classList.add('hidden'));
      if (on) folded.add(key); else folded.delete(key);
      save();
    };
    h.addEventListener('click', toggle);
    h.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
  }
}

// One line over Launch run: what the next run will be, each part a link to its tab (warnings in amber).
function setupSummary() {
  const el = $('setupSummary');
  if (!el || !S.setup) return;
  const s = S.setup, parts = [];
  const add = (tab, text, warn) => parts.push(`<a data-go="${tab}"${warn ? ' class="warn"' : ''}>${text}</a>`);
  const env = $('envSource').value;
  if ($('hurOn').checked) add('tropics', 'Hurricane mode');
  else if (env === 'sounding') add('atmos', ($('sndTitle').textContent || 'Sounding').replace(/\s+/g, ' ').trim().slice(0, 30));
  else add(env === 'sim' ? 'weather' : 'atmos', { hrrr: 'HRRR soundings', era5: 'ERA5 reanalysis', sim: 'Simulated weather' }[env] || env);
  const tk = $('terrainKind').value;
  add('domain', $('grid').value.replace(/^([\d.]+)(k?m)$/, '$1 $2') + (tk ? ` · ${tk === 'real' ? 'real terrain' : tk}` : ''));
  const nStorms = (s.storms || []).length, nZones = (s.zones || []).length;
  const storms = [];
  if ($('olOn').checked) storms.push('auto outbreak');
  if (nStorms) storms.push(`${nStorms} cell${nStorms > 1 ? 's' : ''}`);
  if (nZones) storms.push(`${nZones} zone${nZones > 1 ? 's' : ''}`);
  const fed = env !== 'sounding' || $('hurOn').checked;          // the weather / sea starts its own storms
  add('storms', storms.length ? storms.join(' + ') : fed ? 'storms from the weather' : 'no storms yet', !storms.length && !fed);
  const nb = (s.boundaries || []).length;
  if (nb) add('fronts', `${nb} front${nb > 1 ? 's' : ''}`);
  const nr = (s.radars || []).length;
  add('radars', nr ? `${nr} radar${nr > 1 ? 's' : ''}` : 'no radar', !nr);
  add('physics', ($('physMp').selectedOptions[0]?.text || '').split(/[(,]/)[0].trim());
  const html = parts.join('<span class="sep">·</span>');
  if (el.innerHTML !== html) el.innerHTML = html;
}

async function resetSetup() {
  if (!confirm('Reset every setting to the defaults for the next run?\n\nThe sounding, place, grid, physics, storms, fronts and radars all go back to how the viewer starts. A run that is going is not touched. (Save the setup first if you want to keep it.)')) return;
  await useSetup(S.defaults.settings);
  setupSummary();
}

function showTerrain() {
  const k = $('terrainKind').value;
  $('terrainRealRow').classList.toggle('hidden', k !== 'real');
  $('terrainIdealRow').classList.toggle('hidden', k !== 'ridge' && k !== 'hill');
  $('terrainAngleLbl').classList.toggle('hidden', k !== 'ridge');
  $('terrainLenLbl').classList.toggle('hidden', k !== 'ridge');
}

function showDomain() {
  const fixed = $('domainMode').value === 'fixed';
  $('domainSizeRow').classList.toggle('hidden', !fixed);
  $('domainMaxRow').classList.toggle('hidden', fixed);
  const g = S.defaults && S.defaults.grids[$('grid').value];
  const cap = domainMaxKm();
  if (g) {
    $('domainMem').textContent = domainCells(domainKm(), g, domainKmY());
    $('domainMaxMem').textContent = cap ? 'Each patch at most ' + domainCells(cap, g) : '';
  }
  $('domainHint').textContent = fixed
    ? `One fixed ${{ rect: domainKm() === domainKmY() ? 'square' : 'rectangle', ellipse: 'ellipse',
        custom: 'hand-drawn domain' }[$('domainShape').value]} that follows its storms. Storms start only inside it.` +
      ($('domainShape').value === 'custom' && !(S.domainPolygon && S.domainPolygon.length >= 3) ? ' Draw its shape first.' : '')
    : cap ? `Unlimited, with storm areas up to ${cap} km wide.`
    : 'Unlimited: storms can go anywhere on the map.';
}

// ------------------------------------------------------------------ library
// Soundings and color tables on this computer (library.py): its folders, the computer scan and
// imported files.  The server looks through the folders in the background; the lists are
// reloaded when it is done.
let libBusy = true;                   // the server starts by looking through its folders
let libCount = -1;                    // soundings + color tables last shown
const esc = v => String(v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function refreshLibraryLists() {
  S.soundingFiles = await getJSON('/api/soundings');
  fillSoundingList($('sndFilter').value);
  fillPocketList($('pkFilter').value);
  S.palettes = await getJSON('/api/palettes');
  fillPaletteSelect();
}

async function libraryPoll(force) {
  if (!force && !libBusy && !$('tab-files').classList.contains('on')) return;
  let d;
  try { d = await getJSON('/api/library'); } catch (e) { return; }
  const busy = d.status.state !== 'idle';
  // a look-through just finished, or (first one on a new PC) more folders are done
  if ((libBusy && !busy) || (busy && d.soundings + d.palettes !== libCount)) await refreshLibraryLists();
  libCount = d.soundings + d.palettes;
  libBusy = busy;
  renderLibrary(d);
}

function renderLibrary(d) {
  const st = d.status;
  $('libStatus').textContent = st.state === 'scanning'
    ? `Scanning this computer… ${st.dirs.toLocaleString()} folders, ${st.found.toLocaleString()} files found`
    : st.state === 'indexing' ? 'Looking through the library folders…'
    : `${d.soundings.toLocaleString()} soundings and ${d.palettes.toLocaleString()} color tables` +
      (/^(Scanned|Stopped)/.test(st.message) ? ` · ${st.message}` : '');
  $('libScan').textContent = st.state === 'scanning' ? 'Stop the scan' : 'Scan this computer';
  const tag = { app: 'built-in', yours: 'added', usual: 'usual place', found: 'found by the scan' };
  const shown = d.roots.filter(r => r.origin === 'yours' || (r.exists && (r.origin === 'app' || r.soundings || r.palettes)));
  setHTML('libFolders', shown.map(r =>
    `<div class="item"><div><b>${esc(r.label)}</b> <span class="meta">${tag[r.origin]} · ${r.soundings} soundings · ` +
    `${r.palettes} color tables${r.exists ? '' : ' · folder missing'}<br>${esc(r.path)}</span></div>` +
    (r.origin === 'yours' || r.origin === 'found' ? `<button data-libremove="${esc(r.path)}">Remove</button>` : '') +
    '</div>').join(''));
}

async function libraryCall(path, body) {
  try { renderLibrary(await getJSON(path, body)); libBusy = true; }
  catch (e) { alert('Library: ' + e.message); }
}

// copy opened files into the library (data/imported) so runs and later sessions find them
async function importFiles(kind, files) {
  const done = [], failed = [];
  for (const f of files) {
    try {
      if (f.size > 3e6) throw new Error('larger than 3 MB');
      done.push(await getJSON('/api/library/import', { kind, name: f.name, text: await f.text() }));
    } catch (e) { failed.push(`${f.name}: ${e.message}`); }
  }
  if (failed.length) alert('Not imported:\n' + failed.join('\n'));
  await refreshLibraryLists();
  libraryPoll(true);
  return done;
}

// ------------------------------------------------------------------ OutbreakLab mode
// storms form on their own from the setup (sim._warm_sector_step, boundaries, _start_storm)
const runActive = () => !!(S.run && !['stopped', 'error'].includes(S.run.status));

function autoCfg() {                  // the run's while it runs, else the setup's
  const a = runActive() ? S.run.settings && S.run.settings.auto_storms : S.setup && S.setup.auto_storms;
  return { ...((S.defaults && S.defaults.settings.auto_storms) || {}), ...(a || {}) };
}

function applyAutoToForm() {
  const a = autoCfg();
  $('olOn').checked = !!a.on; $('olTowers').checked = a.towers !== false; $('olMergers').checked = a.mergers !== false;
  $('olRate').value = a.rate; $('olArea').value = a.area_km;
  $('olStart').value = a.start_min; $('olEnd').value = a.end_min;
  $('olPush').value = a.push; $('olRadius').value = a.radius_km;
  $('olTexture').value = a.texture === undefined ? 1 : a.texture;
}

function readAutoForm() {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  return { on: $('olOn').checked, towers: $('olTowers').checked, mergers: $('olMergers').checked, rate: num('olRate', 0, 50, 1.2),
           area_km: num('olArea', 50, 3000, 400), start_min: num('olStart', 0, 1e5, 15), end_min: num('olEnd', 0, 1e5, 270),
           push: num('olPush', 3, 20, 10), radius_km: num('olRadius', 4, 20, 12), texture: num('olTexture', 0, 3, 1) };
}

async function onAutoChange() {
  const a = readAutoForm();
  try {
    if (runActive()) await api('/api/run/auto', a);
    else S.setup.auto_storms = a;
  } catch (e) { alert('OutbreakLab mode: ' + e.message); }
  map.redraw();
}

// ------------------------------------------------------------------ physics menu
function fillPhysics(d) {
  const mp = $('physMp');
  for (const m of d.microphysics || []) mp.add(new Option(m.label, m.id));
  const sel = $('physSuite');
  sel.add(new Option('Built-in core', ''));
  const groups = {};
  for (const s of d.suites || []) (groups[s.maturity || 'other'] = groups[s.maturity || 'other'] || []).push(s);
  const order = ['wrf-matched-run', 'wrf-matched-run-candidate', 'supported', 'implemented-unverified', 'experimental-runtime'];
  const names = { 'wrf-matched-run': 'ArWen suites: matched to WRF', 'wrf-matched-run-candidate': 'ArWen suites: WRF-match candidates',
    'supported': 'ArWen suites: supported', 'implemented-unverified': 'ArWen suites: implemented, unverified',
    'experimental-runtime': 'ArWen suites: experimental' };
  for (const key of order.concat(Object.keys(groups).filter(k => !order.includes(k)))) {
    if (!groups[key]) continue;
    const og = document.createElement('optgroup'); og.label = names[key] || ('ArWen suites: ' + key);
    for (const s of groups[key]) og.appendChild(new Option(s.label, s.id));
    sel.appendChild(og);
  }
  S.suites = d.suites || [];
  sel.onchange = showSuite;
}

// the sounding's Surface heating is skipped for a land-surface suite without the steady environment (sim._double_heating)
function showHeatHint() {
  const s = (S.suites || []).find(x => x.id === $('physSuite').value);
  $('heatHint').classList.toggle('hidden', !(s && s.surface && !$('optSteady').checked && +$('heatHours').value > 0));
}

function showSuite() {
  showHeatHint();
  const id = $('physSuite').value;
  const s = (S.suites || []).find(x => x.id === id);
  $('physMp').disabled = !!s;
  if (s) $('physMp').value = String(s.mp_physics);
  $('landRow').classList.toggle('hidden', !(s && s.surface));
  $('lesRow').classList.toggle('hidden', !(s && s.surface));   // the built-in core has no PBL scheme to switch off
  // a suite with surface physics runs on a ground-fixed grid (sim.py): say so where the grid motion is set
  const locked = !!(s && s.surface);
  $('gridMotion').disabled = locked;
  $('gridLockHint').classList.toggle('hidden', !locked);
  const info = $('suiteInfo');
  info.classList.toggle('hidden', !s);
  if (s) {
    const c = s.components || {};
    info.textContent = `PBL ${c.pbl || '—'} · surface layer ${c.surface_layer || '—'} · land ${c.land_surface || '—'} · ` +
      `radiation ${c.radiation || '—'}` + (c.cumulus && c.cumulus !== 'off' ? ` · cumulus ${c.cumulus} (off below 3 km)` : '') +
      (s.surface ? '. Runs on a ground-fixed grid (its surface layer needs ground-relative wind).' : '');
  }
}

function fillSoundingList(filter) {
  const sel = $('sndList');
  sel.innerHTML = '';
  const f = filter.toLowerCase();
  let group = null, og = null, n = 0;
  for (const it of S.soundingFiles) {
    if (f && !(it.name.toLowerCase().includes(f) || it.group.toLowerCase().includes(f))) continue;
    if (it.group !== group) { group = it.group; og = document.createElement('optgroup'); og.label = group; sel.appendChild(og); }
    og.appendChild(new Option(it.name, it.path));
    if (++n > 1500) break;
  }
}

// The Atmosphere tab's changes to a sounding (mix, scale winds; under Advanced: moisten, cap, ice
// saturation, jet, winds aloft), applied on top of its file, text or analytic profile every time it loads
const SOUNDING_MODS = ['heating', 'mix', 'moist', 'eml', 'mid_moist', 'cap', 'wind_scale', 'ice_cap', 'llj', 'aloft'];
const baseSpec = spec => { const b = { ...(spec || {}) }; for (const k of SOUNDING_MODS) delete b[k]; return b; };

function soundingMods() {
  const m = {};
  const hh = +$('heatHours').value;
  if (hh > 0) m.heating = { hours: hh, flux: +$('heatFlux').value || 300, bowen: 1.0 };
  if ($('mixOn').checked) m.mix = { depth: +$('mixDepth').value, heat: +$('mixHeat').value };
  const dtd = +$('moistDtd').value;
  if (dtd > 0) m.moist = { dtd, depth: +$('moistDepth').value || 100 };
  if ($('emlOn').checked) {
    m.eml = { on: true, base: +$('emlBase').value || 800, top: +$('emlTop').value || 550,
              lapse: +$('emlLapse').value || 8.5, inversion: Math.max(+$('emlInv').value || 0, 0), rh: +$('emlRh').value || 30 };
  }
  const rh = +$('midRh').value;
  if (rh > 0) m.mid_moist = { rh, bottom: +$('midBottom').value || 750, top: +$('midTop').value || 450 };
  const cin = Math.abs(+$('capCin').value);
  if (cin > 0) m.cap = { cin, base: +$('capBase').value || 100 };
  const scale = +$('windScale').value;
  if (scale > 0 && scale !== 1) m.wind_scale = scale;
  if (!$('iceCap').checked) m.ice_cap = false;
  const jet = +$('lljSpeed').value;
  if (jet > 0) m.llj = { speed: jet, height: +$('lljHeight').value || 750 };
  const up = +$('aloftSpeed').value;
  if (up !== 0 && Number.isFinite(up)) {      // negative weakens the upper winds
    const base = (+$('aloftBase').value || 5) * 1000;
    m.aloft = { speed: up, base, full: base + 4000 };
  }
  return m;
}

// every change off but the ice-saturation limit (the sounding editor or Skew-T Lab baked them into its profile;
// ``heating``: the surface heating too, which is in a baked profile as well).  Returns what they were
// (restoreSoundingMods puts them back)
const MOD_SWITCHES = ['heatHours', 'mixOn', 'moistDtd', 'midRh', 'capCin', 'emlOn', 'windScale', 'lljSpeed', 'aloftSpeed'];
function clearSoundingMods(opts) {
  const was = Object.fromEntries(MOD_SWITCHES.map(id => [id, $(id).type === 'checkbox' ? $(id).checked : $(id).value]));
  $('mixOn').checked = false; $('moistDtd').value = 0; $('midRh').value = 0; $('capCin').value = 0; $('emlOn').checked = false;
  $('windScale').value = 1; $('lljSpeed').value = 0; $('aloftSpeed').value = 0;
  if (opts && opts.heating) { $('heatHours').value = 0; showHeatHint(); }
  return was;
}
function restoreSoundingMods(was) {
  for (const [id, v] of Object.entries(was || {})) { if ($(id).type === 'checkbox') $(id).checked = v; else $(id).value = v; }
  showHeatHint();
}

// the Atmosphere tab's changes that are on now, in words (Skew-T Lab and the sounding editor say which are in a profile)
const MOD_NAMES = { heating: 'surface heating', mix: 'mixed boundary layer', moist: 'moistening', eml: 'EML',
  mid_moist: 'mid-level moisture', cap: 'cap', wind_scale: 'scaled winds', llj: 'low-level jet', aloft: 'winds aloft' };
const soundingModNames = () => Object.keys(soundingMods()).filter(k => MOD_NAMES[k]).map(k => MOD_NAMES[k]);

async function loadSounding(spec, onError) {
  try {
    spec = baseSpec(spec);
    if (spec.file && !/^[A-Za-z]:/.test(spec.file)) {
      const hit = S.soundingFiles.find(f => f.path.replace(/\\/g, '/').endsWith(spec.file.replace(/^data\/soundings\//, '')));
      if (hit) spec.file = hit.path;
    }
    Object.assign(spec, soundingMods());
    const d = await getJSON('/api/sounding/load', { spec });
    S.snd = d;
    S.setup.sounding = spec;
    showSounding();
    return true;
  } catch (e) { if (onError) onError(e); else alert('Sounding: ' + e.message); return false; }
}

// the parameters under the skew-T (and in the sounding editor, with the change from ``ref``)
const DIAG = [
  ['MLCAPE', g => g.mlcape, 0], ['MUCAPE', g => g.mucape, 0], ['MLCIN', g => g.mlcin, 0],
  ['LCL m', g => g.lcl, 0], ['0–1 SRH', g => g.srh1, 0], ['0–3 SRH', g => g.srh3, 0],
  ['0–6 shear kt', g => g.shear6 / 0.5144, 0], ['STP', g => g.stp, 1], ['SCP', g => g.scp, 1],
  ['RM kt', g => Math.hypot(...g.rm) / 0.5144, 0], ['PW mm', g => g.pw_mm, 0], ['T/Td °C', g => g.t2m, 0, g => g.td2m],
  ['0–0.5 SRH', g => g.srh05, 0], ['DCAPE', g => g.dcape, 0], ['SR 9–11 km m/s', g => g.sr_anvil, 0],
];

function diagHTML(g, ref) {
  const num = v => typeof v === 'number' && isFinite(v);
  const f = (v, n) => num(v) ? v.toFixed(n) : '—';
  return DIAG.map(([k, val, n, second]) => {
    const a = val(g);
    let s = f(a, n) + (second ? '/' + f(second(g), n) : '');
    const b = ref && !second ? val(ref) : null;
    if (num(a) && num(b) && Math.abs(a - b) >= 0.5 * 10 ** -n) {
      s += ` <i class="${a > b ? 'up' : 'dn'}">${a > b ? '+' : '−'}${Math.abs(a - b).toFixed(n)}</i>`;
    }
    return `<div><b>${k}</b>${s}</div>`;
  }).join('');
}

function showSounding() {
  const d = S.snd;
  if (!d) return;
  $('sndTitle').textContent = d.sounding.title;
  SkewT.drawSkewT($('skewt'), d.sounding);
  SkewT.drawHodo($('hodo'), d.sounding, d.diag);
  $('diag').innerHTML = diagHTML(d.diag);
}

// ------------------------------------------------------------------ map data
// the map shows the run's projection, until a new center is picked after the run has ended: then
// the next run's (S.detached), and the ended run's frames, drawn around the old center, go away
function mapCentre() {
  const run = S.run && !S.detached ? S.run : null;
  return run ? [run.proj.lat0, run.proj.lon0] : [S.setup.map.lat0, S.setup.map.lon0];
}
async function reloadMap() {
  const run = S.run && !S.detached ? S.run : null;
  const [lat0, lon0] = mapCentre();
  const key = `${lat0},${lon0}`;
  if (key === S.mapKey) return;
  S.mapKey = key;
  const proj = run ? run.proj : await projFor(lat0, lon0);
  map.setProjection(proj);
  if (Init.showing()) Init.render();                // real data is sampled round the map's centre
  const [lines, sites, cities] = await Promise.all([
    getJSON(`/api/map?lat0=${lat0}&lon0=${lon0}`),
    getJSON(`/api/sites?lat0=${lat0}&lon0=${lon0}`),
    getJSON(`/api/cities?lat0=${lat0}&lon0=${lon0}&minpop=5000`),
  ]);
  S.sites = sites; S.cities = cities;
  map.setLines(lines);
  if (!S.centered) { map.center(0, 0, 1.6); S.centered = true; }
}

// The model's map is a Lambert projection about its centre: north is up only near it.  Storms placed thousands of
// km away (Spain, 6600 km from a map centred on Oklahoma) ran on a grid turned ~50 degrees from true north, with
// the base map turned with it.  A launch whose storms are all far off moves the centre onto them first.
const RECENTRE_KM = 1000;

// the setup's placed things kept where they are on the ground when the map's centre moves to (lat0, lon0): every
// point through latitude / longitude into the new projection (boxes: the box round their moved corners)
async function reprojectSetup(lat0, lon0) {
  const s = S.setup, from = { proj: await projFor(s.map.lat0, s.map.lon0) }, to = { proj: await projFor(lat0, lon0) };
  const km = (x, y) => map.fwd.call(to, ...map.inv.call(from, x, y));          // km -> km
  const m = (x, y) => km(x / 1000, y / 1000).map(v => v * 1000);                // m -> m
  const box = (x0, y0, x1, y1, f) => {
    const c = [f(x0, y0), f(x1, y0), f(x0, y1), f(x1, y1)];
    return [Math.min(...c.map(q => q[0])), Math.min(...c.map(q => q[1])), Math.max(...c.map(q => q[0])), Math.max(...c.map(q => q[1]))];
  };
  const turn = (x, y, v) => {          // a grid-relative vector at (x, y) m, turned as the grid turns there
    const a = m(x, y), b = m(x, y + 1000), ang = Math.atan2(b[0] - a[0], b[1] - a[1]);
    return [v[0] * Math.cos(ang) + v[1] * Math.sin(ang), -v[0] * Math.sin(ang) + v[1] * Math.cos(ang)];
  };
  for (const q of s.storms || []) [q.x, q.y] = m(q.x, q.y);
  for (const q of s.cyclones || []) [q.x, q.y] = m(q.x, q.y);
  for (const z of s.zones || []) [z.x0, z.y0, z.x1, z.y1] = box(z.x0, z.y0, z.x1, z.y1, m);
  if (s.fire_area) s.fire_area = box(...s.fire_area, m);
  for (const b of [...(s.boundaries || []), ...(s.wind_brushes || [])]) {
    if (b.vel && b.vel.length === b.points.length) b.vel = b.vel.map((v, i) => turn(b.points[i][0], b.points[i][1], v));
    b.points = b.points.map(([x, y]) => m(x, y));
  }
  for (const q of s.sounding_pockets || []) [q.x_km, q.y_km] = km(q.x_km, q.y_km).map(v => +v.toFixed(2));
  const [tx, ty] = km(+$('terrainX').value || 0, +$('terrainY').value || 0);
  $('terrainX').value = tx.toFixed(1); $('terrainY').value = ty.toFixed(1);
  if (S.domainShapeAt) { const [a, b] = km(S.domainShapeAt[0], S.domainShapeAt[1]); S.domainShapeAt = [a, b, S.domainShapeAt[2], S.domainShapeAt[3]]; }
  $('lat0').value = lat0.toFixed(2); $('lon0').value = lon0.toFixed(2);
  s.map = { lat0: +lat0.toFixed(2), lon0: +lon0.toFixed(2) };
}

// before a launch: storms (and surface lows) all over RECENTRE_KM from the centre -> the centre onto them
async function recentreOnStorms() {
  const s = S.setup;
  if (s.synoptic && s.synoptic.on) return false;        // the simulated weather is its own map
  const pts = [...(s.storms || []), ...(s.cyclones || [])].map(q => [q.x / 1000, q.y / 1000]);
  if (!pts.length || pts.some(([x, y]) => Math.hypot(x, y) < RECENTRE_KM)) return false;
  const from = { proj: await projFor(s.map.lat0, s.map.lon0) }, was = [s.map.lat0, s.map.lon0];
  const ll = pts.map(([x, y]) => map.inv.call(from, x, y));
  const lat = ll.reduce((a, q) => a + q[0], 0) / ll.length;
  const lon = Math.atan2(ll.reduce((a, q) => a + Math.sin(q[1] * Math.PI / 180), 0),
                         ll.reduce((a, q) => a + Math.cos(q[1] * Math.PI / 180), 0)) * 180 / Math.PI;
  await reprojectSetup(lat, lon);
  readSetupFromForm();
  s.recentred_from = was;                  // (the run's Log says so)
  S.centered = false; await recenterSetup();
  renderLists(); renderPockets(); map.redraw();
  return true;
}

// Lambert parameters computed the same way as the server (geo.Lambert)
async function projFor(lat0, lon0) {
  const d2r = Math.PI / 180, R = 6370000;
  const t1 = lat0 >= 0 ? lat0 - 5 : lat0 + 5, t2 = lat0 >= 0 ? lat0 + 5 : lat0 - 5;
  const p1 = t1 * d2r, p2 = t2 * d2r;
  const n = Math.log(Math.cos(p1) / Math.cos(p2)) / Math.log(Math.tan(Math.PI / 4 + p2 / 2) / Math.tan(Math.PI / 4 + p1 / 2));
  const F = Math.cos(p1) * Math.pow(Math.tan(Math.PI / 4 + p1 / 2), n) / n;
  const rho0 = R * F / Math.pow(Math.tan(Math.PI / 4 + lat0 * d2r / 2), n);
  return { lat0, lon0, n, F, rho0, R };
}

// GR2Analyst's polling URLs: this PC's (the page's own address when it is opened through another
// name, a tunnel say) and, when the viewer shares the feed (--lan), other computers'
function showPollLinks(p) {
  const loopback = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
  $('pollUrl').textContent = loopback && p ? p.local : location.origin + '/poll/';
  $('placeUh').textContent = $('pollUrl').textContent + 'uhtrack.txt';
  $('placeWind').textContent = 'windtrack.txt';
  $('placeWarn').textContent = $('pollUrl').textContent + 'warnings.txt';
  $('placeMetar').textContent = $('pollUrl').textContent + 'metars.txt';
  $('placeLightning').textContent = $('pollUrl').textContent + 'lightning.txt';
  $('placeReports').textContent = $('pollUrl').textContent + 'reports.txt';
  const el = $('pollLan');
  el.textContent = '';
  const lan = (p && p.lan) || [];
  if (!lan.length) {
    el.textContent = 'Other computers: this PC has no network address right now.';
    return;
  }
  el.append('Other computers: ');
  lan.forEach((u, i) => {
    if (i) el.append(' or ');
    const c = document.createElement('code');
    c.textContent = u;
    el.append(c);
  });
  el.append(' (only the feed is shared).');
}

// ------------------------------------------------------------------ polling
async function poll() {
  setupSummary();                      // storms, radars and fronts are added on the map too, not only in forms
  let st;
  try { st = await getJSON('/api/state'); } catch (e) { setStatus('error', 'Server offline'); return; }
  if (!st.status || st.status === 'none') {
    setStatus(st.notice ? 'error' : 'idle', st.notice ? 'Restarted after a GPU error' : 'No run');
    $('status').title = st.notice || '';
    return;
  }
  const firstAdopt = !S.run || S.run.run_id !== st.run_id;
  S.run = st;
  Syn.onPoll(st);
  Survey.onPoll(st);
  if (reportOpen !== null) reportCard(reportOpen);      // the open tornado report card follows its tornado
  reportPhotos();
  if (firstAdopt) {
    S.detached = false;
    S.mapKey = ''; await reloadMap(); S.lastFrameCount = -1; S.frames = [];
    if (st.sounding) { S.snd = { sounding: st.sounding, diag: st.diag }; showSounding(); }
  }
  setStatus(st.status === 'waiting' ? 'idle' : st.status,
    st.status === 'running' ? 'Running' : st.status === 'waiting' ? 'Waiting for storms'
      : st.status[0].toUpperCase() + st.status.slice(1));
  if (st.status === 'error') {
    console.error(st.error);
    $('status').title = st.error || '';
    $('status').textContent = 'Error: ' + String(st.error || '').split(/\r?\n/)[0].slice(0, 90);
  }
  const t = st.model_ms ? new Date(st.model_ms) : null;
  $('clock').textContent = t ? t.toISOString().replace('T', ' ').slice(0, 19) + 'Z' : '';
  if (st.t !== undefined) {
    const cells = (st.cells / 1e6).toFixed(1);
    if (!st.patches.length) {
      // no patches = nothing to compute: the speed is meaningless, say what is missing instead
      const nothing = !(st.starts || []).length && !(st.zones || []).length && !(st.boundaries || []).length &&
        !(st.settings.auto_storms && st.settings.auto_storms.on) && !st.synoptic;
      $('perf').textContent = `+${fmtDur(st.t)}  ·  ` + (st.synoptic && !st.memory_full
        ? 'the simulated weather is evolving: storms form where it lets them (Weather tab: Where storms can form)'
        : nothing
        ? 'no storms yet: turn on Auto outbreak, place a cell, drag out an initiation zone or draw a front'
        : st.memory_full ? 'GPU memory is full: new storms cannot start (see Log)' : 'waiting for storms to start');
    } else {
      const layout = st.fixed_cells ? `fixed ${(st.fixed_cells * st.dx / 1000).toFixed(0)}` +
        (st.fixed_cells_y && st.fixed_cells_y !== st.fixed_cells ? ` × ${(st.fixed_cells_y * st.dx / 1000).toFixed(0)}` : '') + ' km domain'
        : `${st.patches.length} patch${st.patches.length === 1 ? '' : 'es'}` +
          (st.max_side ? ` (up to ${(st.max_side * st.dx / 1000).toFixed(0)} km)` : '');
      // the run's real speed over the last ~20 s (radar, frames and every other job between the steps included);
  // the model steps' own in the tooltip
  $('perf').title = st.step_speed ? `The model steps alone: ${st.step_speed.toFixed(0)}× real time. The figure shown ` +
    'is the real one: the radar sweeps, frames, warnings and patch re-fits between the steps included.' : '';
  $('perf').textContent = `+${fmtDur(st.t)}  ·  ${st.speed ? (st.speed >= 100 ? st.speed.toFixed(0) : st.speed.toFixed(1)) : '–'}× real time  ·  dt ${(+st.dt).toFixed(1)} s  ·  ` +
        `${layout}, ${cells} M cells` + (st.gpu_bytes ? `, GPU ${(st.gpu_bytes / 2 ** 30).toFixed(1)} GB` : '') +
        (st.uh_peak ? `  ·  run-max UH ${Math.round(st.uh_peak.value)} m²/s² (+${fmtDur(st.uh_peak.t).slice(0, -3)})` : '') +
        (st.memory_full ? '  ·  GPU memory full: new storms wait' : '');
    }
  }
  $('btnPause').textContent = st.status === 'paused' ? 'Resume' : 'Pause';
  Presets.update();
  if ($('l2dir')) $('l2dir').textContent = 'output\\runs\\' + st.run_id;
  renderLog(st.events || []);
  renderLists();
  Trop.onPoll();
  Metar.onPoll();
  renderGridNow();
  renderAscentNow();
  fillRadarSelect();
  if (!S.detached && st.frames !== S.lastFrameCount) {
    S.lastFrameCount = st.frames;
    S.frames = await getJSON('/api/frames');
    $('rpSlider').max = Math.max(0, S.frames.length - 1);
    if (S.live) { S.frameIdx = S.frames.length - 1; $('rpSlider').value = S.frameIdx; showFrame(); }
  }
  map.redraw();
}

function setStatus(cls, text) {
  const el = $('status');
  el.className = 'status ' + cls;
  el.textContent = text;
}

const fmtDur = s => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };

// ------------------------------------------------------------------ products
function isRadarProduct(p) { return RADAR_PRODUCTS.some(r => r[0] === p); }

async function paletteFor(product) {
  const fam = Colors.PRODUCT_PALETTE[product];
  const sel = $('palette').value;
  const built = (Colors.BUILTIN_PALETTES[fam] || []).find(b => b.key === sel);
  if (built) return built.pal;
  if (sel && sel !== 'default' && (Colors.PAL_FAMILY[fam] || []).length) {
    const key = JSON.stringify([fam, sel]);
    if (!S.palCache[key]) {
      const pal = await getJSON('/api/palette?path=' + encodeURIComponent(sel));
      S.palCache[key] = Colors.adaptGR(pal, fam);
    }
    return S.palCache[key];
  }
  return Colors.DEFAULT_PALETTES[fam];
}

function fillPaletteSelect() {
  const fam = Colors.PRODUCT_PALETTE[S.product];
  const keys = Colors.PAL_FAMILY[fam] || [];
  const sel = $('palette'), cur = S.paletteChoices[fam] || 'default';
  sel.innerHTML = '';
  sel.add(new Option((Colors.DEFAULT_PALETTES[fam] || {}).name || 'Default colors', 'default'));
  const built = Colors.BUILTIN_PALETTES[fam] || [];
  for (const b of built) sel.add(new Option(b.name, b.key));
  for (const p of S.palettes) {
    if (!keys.length) break;
    if (p.product && !keys.includes(p.product)) continue;
    sel.add(new Option(p.name, p.path));
  }
  // a family with built-in tables (the IR) keeps its own choice (switching to reflectivity and back keeps it)
  let want = cur;
  if (built.length) { try { want = localStorage.getItem('pal.' + fam) || 'default'; } catch (e) { want = 'default'; } }
  sel.value = [...sel.options].some(o => o.value === want) ? want : 'default';
  sel.disabled = !keys.length && !built.length;
  const lbl = $('palProduct');
  if (lbl) lbl.textContent = Forecast.LABEL[S.product] || (RADAR_PRODUCTS.find(r => r[0] === S.product) || [, S.product])[1];
  syncPalRemove();
}
// Remove: only a .pal from the library (not the default or a built-in table)
function syncPalRemove() {
  const b = $('palRemove'), v = $('palette').value;
  if (b) b.disabled = !v || v === 'default' || v.startsWith('builtin:');
}
// take the selected .pal off the list (server: an imported copy is deleted, one in the user's folders hidden); every
// family that used it goes back to its default
async function removePalette() {
  const path = $('palette').value;
  if (!path || path === 'default' || path.startsWith('builtin:')) return;
  const name = ($('palette').selectedOptions[0] || {}).text || path;
  if (!confirm(`Remove the colour table "${name}" from the list?`)) return;
  try {
    await getJSON('/api/library/remove_palette', { path });
  } catch (e) { alert('Not removed: ' + e.message); return; }
  for (const [fam, chosen] of Object.entries(S.paletteChoices)) if (chosen === path) S.paletteChoices[fam] = 'default';
  for (const k of Object.keys(S.palCache)) if (JSON.parse(k)[1] === path) delete S.palCache[k];
  S.palettes = await getJSON('/api/palettes');
  fillPaletteSelect();
  showFrame();
}

// the table picked for a product family is kept on the PC (palettes.choose), so every device uses it; a view-only
// device changes only its own page
function onPaletteChange() {
  const family = Colors.PRODUCT_PALETTE[S.product], path = $('palette').value;
  syncPalRemove();
  S.paletteChoices[family] = path;
  showFrame();
  if (family && S.role !== 'watch') api('/api/palette_choices', { family, path }).catch(() => {});
}

// One frame request at a time.  A change made while one loads (another product, radar, color table
// or frame) is drawn as soon as it is done; it used to be dropped, and the frame that was loading
// could come out with the new product's legend or the old one's colors.
async function showFrame() {
  if (Init.showing()) return;                   // the real data (the Weather tab) owns the map until switched off,
  if (Trop.showingPreview()) return;            // and so does the Tropics tab's SST map
  if (!S.frames.length) return;
  if (S.fetching) { S.frameAgain = true; return; }
  S.fetching = true;
  try {
    do {
      S.frameAgain = false;
      await drawFrame();
    } while (S.frameAgain && S.frames.length);
  } finally { S.fetching = false; }
}

async function drawFrame() {
  const i = S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1);
  const fr = S.frames[i], product = S.product, radar = isRadarProduct(product);
  $('rpTime').textContent = `${new Date(fr.ms).toISOString().slice(11, 19)}Z  (+${fmtDur(fr.t)})  ${i + 1}/${S.frames.length}`;
  if (window.Vol) Vol.followTime(S.live ? null : fr.t);      // the 3-D view's replay goes with the map's
  try {
    const pal = await paletteFor(product);
    if (radar) {
      map.setRaster(null); S.rasterInfo = null; Forecast.clear();
      const icao = S.radar || (fr.radars && fr.radars[0]);
      if (!icao) { map.setPPI(null); S.ppiInfo = null; return; }
      const buf = await (await api(`/api/ppi?i=${i}&icao=${icao}&moment=${product}`)).arrayBuffer();
      const { header, data } = unpack(buf);
      const lut = Colors.buildLUT(pal, header.scale, header.offset);
      S.ppiInfo = { meta: header, codes: data };
      map.setPPI({ meta: header, codes: data, lut, smooth: $('smooth').checked });
      drawLegend(pal, Colors.PRODUCT_PALETTE[product]);
    } else {
      map.setPPI(null); S.ppiInfo = null;
      let siteQuery = '';
      if (product === 'vel1km') {
        const icao = S.radar || (fr.radars && fr.radars[0]);
        if (!icao) { map.setRaster(null); S.rasterInfo = null; return; }
        siteQuery = `&icao=${encodeURIComponent(icao)}`;
      }
      // a model-viewer entry may shade one product and draw others over it (forecast.js COMPOSE)
      const fetchProduct = async name => unpack(await (await api(`/api/frame?i=${i}&product=${name}`)).arrayBuffer());
      const buf = await (await api(`/api/frame?i=${i}&product=${Forecast.base(product)}${siteQuery}`)).arrayBuffer();
      const fill = $('smooth').checked;
      const info = packedToRaster(buf, pal, fill ? Forecast.band(Colors.PRODUCT_PALETTE[product]) : null);
      await Forecast.load(product, fr, fetchProduct);
      S.rasterInfo = info;
      map.setRaster({ patches: info.patches, smooth: fill, gl: info.gl,
                      bg: product === 'ir' ? clearSky(info, pal) : null });
      drawLegend(pal, Colors.PRODUCT_PALETTE[product]);
    }
  } catch (e) {
    if (radar) { map.setPPI(null); S.ppiInfo = null; }
    else {
      map.setRaster(null); S.rasterInfo = null; Forecast.clear();
      if (/no product/.test(e.message || '')) {
        // a product this frame has not got (the EF swath before any tornado): an empty map, with its legend
        try { drawLegend(await paletteFor(product), Colors.PRODUCT_PALETTE[product]); } catch (e2) { /* no legend */ }
      }
    }
  }
}

// a packed map product (products.pack_frame_product) as one canvas per patch in the palette's colors; ``band``
// (a number, 0 for none): smooth filled contours in bands that wide (forecast.js), else one pixel per cell.  A
// banded palette with outlines (the EF swath) is always drawn cell by cell
function packedToRaster(buf, pal, band = null, fam = Colors.PRODUCT_PALETTE[S.product]) {
  const { header, data } = unpack(buf);
  const [scale, offset] = header.codec;
  const lut = Colors.buildLUT(pal, scale, offset);
  // code 0 is "below the range" (no echo, no rain ...), smoothed into as a low value; the SST's 0 is land and a
  // velocity's 0 is no echo: no data (blended as the low end, -64 m/s, a velocity's echo edges came out in a bright
  // inbound fringe)
  const zeroLow = !['sst', 'vel'].includes(fam);
  // the band outlines look across a patch's edge into the patch next to it (the EF swath's world-fixed tiles, at
  // different spacings): a tile seam inside a band is no edge
  const across = pal.edges ? nextPatchCodes(header.patches, data) : null;
  const patches = header.patches.map(p => {
    const codes = data.subarray(p.offset, p.offset + p.nx * p.ny);
    if (band !== null && !pal.edges) {       // map.js draws these on the GPU (GridGL), else makes this canvas
      return { x0: p.x0 / 1000, y0: p.y0 / 1000, x1: p.x1 / 1000, y1: p.y1 / 1000, nx: p.nx, ny: p.ny, canvas: null, codes,
               makeCanvas: () => Forecast.filledCanvas(codes, p.nx, p.ny, lut, scale, offset, band, zeroLow) };
    }
    const cv = document.createElement('canvas');
    cv.width = p.nx; cv.height = p.ny;
    const g = cv.getContext('2d'), img = g.createImageData(p.nx, p.ny);
    // patch row 0 (south) goes to canvas row 0: map.js draws with a y-flipped transform,
    // which puts canvas row 0 at the patch's south edge
    // Both views use the same byte order, so one packed copy preserves all four channels.
    const rgba = new Uint32Array(lut.buffer, lut.byteOffset, 256);
    const pixels = new Uint32Array(img.data.buffer, img.data.byteOffset, codes.length);
    for (let k = 0; k < codes.length; k++) pixels[k] = rgba[codes[k]];
    if (pal.edges) bandEdges(img.data, codes, p.nx, p.ny, pal, scale, offset, (i, j) => across(p, i, j));
    g.putImageData(img, 0, 0);
    return { x0: p.x0 / 1000, y0: p.y0 / 1000, x1: p.x1 / 1000, y1: p.y1 / 1000, nx: p.nx, ny: p.ny, canvas: cv, codes };
  });
  const gl = band !== null && !pal.edges ? { lut, scale, offset, band, zeroLow } : null;   // smooth (map.js GridGL)
  return { header, patches, scale, offset, gl };
}

// the code at pixel (i, j) of patch p when that is outside it: from the patch that holds that point, 0 if none
function nextPatchCodes(list, data) {
  return (p, i, j) => {
    const x = p.x0 + (i + 0.5) * (p.x1 - p.x0) / p.nx, y = p.y0 + (j + 0.5) * (p.y1 - p.y0) / p.ny;
    for (const q of list) {
      if (q === p || x < q.x0 || x >= q.x1 || y < q.y0 || y >= q.y1) continue;
      const a = Math.floor((x - q.x0) / (q.x1 - q.x0) * q.nx), b = Math.floor((y - q.y0) / (q.y1 - q.y0) * q.ny);
      return data[q.offset + b * q.nx + a];
    }
    return 0;
  };
}

// the IR satellite's clear sky outside a run's grids: the colour of the grids' own edges (clear air round the storms
// in a normal run's patches, the warm ground or sea) -- their median code; none for a hurricane run (one domain over
// the sea, the base map round it)
function clearSky(info, pal) {
  if (S.run && S.run.settings && (S.run.settings.hurricane || {}).on) return null;
  const edge = [];
  for (const p of info.patches) {
    const c = p.codes, nx = p.nx, ny = p.ny, step = Math.max(1, Math.floor((nx + ny) / 200));
    for (let i = 0; i < nx; i += step) { edge.push(c[i], c[(ny - 1) * nx + i]); }
    for (let j = 0; j < ny; j += step) { edge.push(c[j * nx], c[j * nx + nx - 1]); }
  }
  const ok = edge.filter(c => c > 0).sort((a, b) => a - b);
  if (!ok.length) return null;
  const rgba = Colors.colorAt(pal.stops, (ok[ok.length >> 1] - info.offset) / info.scale);
  return rgba ? `rgba(${rgba[0]},${rgba[1]},${rgba[2]},${(rgba[3] ?? 255) / 255})` : null;
}

// a banded palette's outlines (the EF swath): a pixel of a band next to a weaker one (or to nothing) goes white,
// as on a damage survey's EF map; ``outside(i, j)``: the code past the patch's edge (its neighbour's), else nothing
function bandEdges(px, codes, nx, ny, pal, scale, offset, outside) {
  const band = new Int8Array(256);
  for (let c = 1; c < 256; c++) {
    const v = (c - offset) / scale;
    let b = 0;
    for (const s of pal.stops) if (v >= s.v) b++;
    band[c] = b;
  }
  const at = (i, j) => (i < 0 || j < 0 || i >= nx || j >= ny) ? (outside ? band[outside(i, j)] : 0) : band[codes[j * nx + i]];
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const b = band[codes[j * nx + i]];
      if (!b) continue;
      if (at(i - 1, j) < b || at(i + 1, j) < b || at(i, j - 1) < b || at(i, j + 1) < b) {
        const o = (j * nx + i) * 4;
        px[o] = px[o + 1] = px[o + 2] = 255; px[o + 3] = 255;
      }
    }
  }
}

// the "PC explosion" details' warning before one is placed or switched to (size: the box, km); true to go on
function pcConfirm(det, size) {
  if (det !== 'pc10' && det !== 'pc1') return true;
  return confirm(det === 'pc1'
    ? 'PC EXPLOSION (1 m): a debris-scale grid ' + size.toFixed(2) + ' km a side, about ' + Math.round(size * 1000) + ' x ' + Math.round(size * 1000) +
      ' cells on ~1 m levels. Expect minutes of real time per model SECOND, and many GB of GPU memory (the box is made smaller to fit). Go?'
    : 'PC explosion (10 m): a suction-vortex-scale grid ' + size.toFixed(2) + ' km a side, about ' + Math.round(size * 100) + ' x ' + Math.round(size * 100) +
      ' cells on ~8 m levels. Far slower than real time, several GB of GPU memory. Go?');
}

// the running tornado zoom switched to another detail where it is (no redrawing): the levels both share are kept
async function changeZoomDetail() {
  const tz = S.run && S.run.tornado, det = $('tornadoDetail').value;
  if (!runActive() || !tz || tz.detail === det) return;
  const usual = { nest: 25, lite: 20, medium: 14, high: 10, ultra: 6, extreme: 4, pc10: 2, pc1: 0.3 };
  if (!pcConfirm(det, tz.size_km * usual[det] / usual[tz.detail])) { $('tornadoDetail').value = tz.detail; return; }
  try { await api('/api/run/tornado/detail', { detail: det }); }
  catch (e) { alert('Tornado zoom: ' + e.message); $('tornadoDetail').value = tz.detail; }
}

// the tornado zoom's vortex core as asked: off, ~10 or ~20 m, and its box (km)
function coreAsk() {
  const v = $('tornadoCore').value, km = Math.min(3, Math.max(0.2, +$('tornadoCoreKm').value || 0.8));
  return { core: v !== 'off', core_dx: v === 'off' ? null : +v, core_km: km };
}

// a grid spacing in m for a label: whole metres from 10 m, two figures under (the pc grids: 6.2, 0.83)
function fmtM(m) { return m >= 10 ? String(Math.round(m)) : String(+m.toPrecision(2)); }

function unpack(buf) {
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  return { header, data: new Uint8Array(buf, 4 + hl) };
}

// ------------------------------------------------------------------ the Outputs tab: which maps the run makes
// Kept in the setup (outputs_off: the menu entries off; map_outputs: the run's products the rest draw,
// Forecast.needs), so a saved setup and the next run keep them; a run going now gets them from its next frame
const OUT_KEEP = 'cref';                       // never off: the map needs something to show
function outputsOff() { return new Set(S.setup.outputs_off || []); }
function mapOutputs(off) {
  const want = new Set();
  for (const [, items] of Forecast.MENU) for (const [k] of items) if (!off.has(k)) Forecast.needs(k).forEach(p => want.add(p));
  return [...want].sort();
}
function buildOutputs() {
  const box = $('outList');
  if (!box || !box.append) return;                   // the page's DOM stand-in in the tests
  box.textContent = '';
  for (const [group, items] of Forecast.MENU) {
    const g = document.createElement('div'); g.className = 'out-group';
    const head = document.createElement('label'); head.className = 'chk';
    const all = document.createElement('input'); all.type = 'checkbox'; all.className = 'out-switch'; all.setAttribute('role', 'switch'); all.dataset.group = group;
    head.append(all, ' ' + group);
    const list = document.createElement('div'); list.className = 'out-items';
    for (const [k, l] of items) {
      const row = document.createElement('label'); row.className = 'chk';
      const cb = document.createElement('input'); cb.type = 'checkbox'; cb.className = 'out-switch'; cb.setAttribute('role', 'switch'); cb.dataset.out = k;
      if (k === OUT_KEEP) { cb.disabled = true; row.title = 'Always made: the map needs one product'; }
      cb.onchange = () => setOutputs(cb.checked ? [...outputsOff()].filter(x => x !== k) : [...outputsOff(), k]);
      row.append(cb, ' ' + l); list.appendChild(row);
    }
    all.onchange = () => {
      const keys = items.map(([k]) => k).filter(k => k !== OUT_KEEP), off = outputsOff();
      keys.forEach(k => all.checked ? off.delete(k) : off.add(k));
      setOutputs([...off]);
    };
    g.append(head, list); box.appendChild(g);
  }
  $('outAll').onclick = () => setOutputs([]);
  $('outNone').onclick = () => setOutputs(Forecast.MENU.flatMap(([, items]) => items.map(([k]) => k)).filter(k => k !== OUT_KEEP));
  applyOutputs();
}
// the tab's boxes, the product menus (the entries off are left out) and the run's product list, from S.setup
function applyOutputs() {
  const off = outputsOff();
  off.delete(OUT_KEEP);
  S.setup.outputs_off = [...off];
  S.setup.map_outputs = mapOutputs(off);
  const watch = S.role === 'watch', box = $('outList');
  if (box && box.querySelectorAll) {
    for (const cb of box.querySelectorAll('input[data-out]')) { cb.checked = !off.has(cb.dataset.out); cb.disabled ||= watch; }
    for (const all of box.querySelectorAll('input[data-group]')) {
      const items = (Forecast.MENU.find(([g]) => g === all.dataset.group) || [, []])[1];
      const n = items.filter(([k]) => !off.has(k)).length;
      all.checked = n === items.length; all.indeterminate = n > 0 && n < items.length; all.disabled = watch;
    }
  }
  const note = $('outNote');
  if (note) note.textContent = off.size ? `${off.size} map${off.size > 1 ? 's' : ''} off; the run makes ` +
    `${S.setup.map_outputs.length} products.` : '';
  const sel = $('product');
  if (sel && sel.querySelectorAll) {
    for (const o of sel.querySelectorAll('option')) o.hidden = off.has(o.value);
    for (const og of sel.querySelectorAll('optgroup')) og.hidden = [...og.children].every(o => o.hidden);
  }
  const menu = $('wfMenu');
  if (menu && menu.querySelectorAll) {
    for (const b of menu.querySelectorAll('button[data-product]')) b.hidden = off.has(b.dataset.product);
    for (const c of menu.querySelectorAll('.wf-cat')) {
      const shown = [...c.querySelectorAll('button[data-product]')].filter(b => !b.hidden).length;
      c.hidden = !shown;
      const n = c.querySelector('.wf-cat-count');
      if (n) n.textContent = shown;
    }
  }
  if (off.has(S.product) && sel) { sel.value = OUT_KEEP; sel.onchange && sel.onchange(); }
}
async function setOutputs(off) {
  S.setup.outputs_off = off;
  applyOutputs();
  if (runActive() && S.role !== 'watch') {
    try { await api('/api/run/outputs', { off: S.setup.outputs_off, products: S.setup.map_outputs }); }
    catch (e) { console.warn(e); }
  }
}

// ------------------------------------------------------------------ the Maps tab and the time pill
// the products by group (Forecast.MENU, then the selected radar site's), each group folding open
function buildProductBrowser() {
  const box = $('wfMenu');
  if (!box || !box.append) return;                   // no Maps tab (the page's DOM stand-in in the tests)
  box.textContent = '';
  for (const [group, items] of Forecast.MENU.concat([['Radar (selected site)', RADAR_PRODUCTS]])) {
    const cat = document.createElement('div');
    cat.className = 'wf-cat';
    const head = document.createElement('button');
    head.type = 'button'; head.className = 'wf-cat-head';
    const name = document.createElement('span'), count = document.createElement('span');
    name.className = 'wf-cat-name'; name.textContent = group;
    count.className = 'wf-cat-count'; count.textContent = items.length;
    head.append(name, count);
    const list = document.createElement('div');
    head.onclick = () => {
      const open = !cat.classList.contains('open');
      slide(list, open, () => cat.classList.add('open'), () => cat.classList.remove('open'));
    };
    list.className = 'wf-items';
    for (const [k, l] of items) {
      const b = document.createElement('button');
      b.type = 'button'; b.dataset.product = k; b.textContent = l;
      b.onclick = () => { if ($('product').value !== k) { $('product').value = k; $('product').onchange(); } };
      list.appendChild(b);
    }
    cat.append(head, list);
    box.appendChild(cat);
  }
  markProduct();
}
function markProduct() {
  const p = $('product').value, box = $('wfMenu');
  if (!box || !box.querySelectorAll) return;
  for (const c of box.querySelectorAll('.wf-cat')) c.classList.remove('has-on');
  for (const b of box.querySelectorAll('button[data-product]')) {
    const on = b.dataset.product === p;
    b.classList.toggle('on', on);
    if (on) b.closest('.wf-cat').classList.add('open', 'has-on');     // the dot: where the map shown is, folded or not
  }
}
// the frame's forecast hour and valid time over the map, the run's init and grid in the Maps tab
function updateTimePill(dxKm) {
  const fr = S.frames[S.frameIdx], pill = $('timePill');
  if (!pill || !pill.classList) return;
  if (!fr || Init.showing()) { pill.classList.add('hidden'); return; }   // real data has its own title block
  const valid = new Date(fr.ms), init = new Date(fr.ms - fr.t * 1000);
  const dmy = d => `${d.toLocaleDateString('en-US', { weekday: 'short', timeZone: 'UTC' })} ` +
    `${d.toISOString().slice(5, 7)}/${d.toISOString().slice(8, 10)}/${d.toISOString().slice(2, 4)}`;
  const hm = d => d.toISOString().slice(11, 16) + 'Z';
  const fh = `F${String(Math.floor(fr.t / 3600)).padStart(2, '0')}:${String(Math.floor(fr.t / 60) % 60).padStart(2, '0')}`;
  const txt = `${fh} · ${dmy(valid)} ${hm(valid)}`;
  if (pill.textContent !== txt) pill.textContent = txt;
  pill.classList.remove('hidden');
  const set = (id, v) => { if ($(id).textContent !== v) $(id).textContent = v; };
  set('wfRun', S.run && S.run.run_id ? S.run.run_id : 'This run');
  set('wfInit', `${init.toISOString().slice(0, 10)} ${hm(init)}`);
  set('wfHour', fh);
  if (dxKm) set('wfGrid', dxKm >= 1 ? `${+dxKm.toFixed(1)} km` : `${Math.round(dxKm * 1000)} m`);
}

// the colour bar: upright on the map's right edge, low values at the bottom, its ticks to the left
function drawLegend(pal, fam) {
  const [lo, hi, step] = LEGEND_RANGE[fam] || [0, 1, 0.25];
  const cv = $('legendBar'), g = cv.getContext('2d'), n = 512;
  if (cv.width !== 1 || cv.height !== n) { cv.width = 1; cv.height = n; }
  const bw = $('smooth').checked && !isRadarProduct(S.product) ? Forecast.band(fam) : 0;   // the map's bands
  const at = i => lo + (hi - lo) * (n - 1 - i) / (n - 1);                                  // row i's value (row 0 on top)
  const cols = Array.from({ length: n }, (_, i) =>
    Colors.colorAt(pal.stops, bw ? Math.floor(at(i) / bw + 1e-6) * bw : at(i)) || [0, 0, 0, 0]);
  g.clearRect(0, 0, 1, n);
  for (let i = 0; i < n; i++) {
    const c = cols[i];
    g.fillStyle = `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${(c[3] === undefined ? 255 : c[3]) / 255})`;
    g.fillRect(0, i, 1, 1);
  }
  const pos = v => ((v - lo) / (hi - lo) * 100).toFixed(1);
  const ticks = [];
  if (pal.efTicks) {                 // the EF swath: each band's name and lowest gust (mph) at its start
    for (const [nm, v, mph] of pal.efTicks) ticks.push(`<span style="bottom:${pos(v)}%">${nm} ${mph}</span>`);
  } else {
    for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(`<span style="bottom:${pos(v)}%">${+v.toFixed(3)}</span>`);
  }
  if (pal.units) ticks.push(`<b class="lg-unit">${pal.units.replace('m2/s2', 'm²/s²')}</b>`);
  $('legendTicks').innerHTML = ticks.join('');
}

// ------------------------------------------------------------------ lightning on the map
// Cloud-to-ground strikes (lightning.py).  Each new strike shows as a bolt for LIGHTNING_LIFE seconds (the last 3 fading out) and is gone,
// so a storm is not buried in a thousand of them; they come in batches, so each one's start is put off by up to LIGHTNING_SPREAD s (by its
// own place and time) to flash one by one.  "Total lightning" keeps the whole last hour on the map instead, as PlacefileNation draws it:
// yellow for the last 20 minutes, orange for the 20 before, red for the 20 before that, a ring round the newest minute's.
// Polled every few seconds while the layer is on.
const LIGHTNING_LIFE = 10, LIGHTNING_SPREAD = 4, LIGHTNING_FADE = 3, LIGHTNING_NEW = 75;
const LIGHTNING = { strikes: [], busy: false, seen: new Map(), model: 0 };
let BOLT = null;                    // the strike icon (Path2D: made on first draw, the page's only)
const STRIKE_COL = [[1200, '#ffe94a'], [2400, '#ff9a2e'], [3600, '#ff3d3d']];
const strikeKey = (x, y, tm) => `${x}|${y}|${tm}`;
const strikeJitter = key => { let h = 2166136261; for (let i = 0; i < key.length; i++) { h ^= key.charCodeAt(i); h = Math.imul(h, 16777619); } return ((h >>> 0) % 1000) / 1000; };
async function fetchLightning() {
  if (LIGHTNING.busy || !$('showLightning').checked || !runActive() || S.detached || !S.live) return;
  LIGHTNING.busy = true;
  try {
    const d = await (await api('/api/lightning/strikes')).json();
    const now = performance.now(), live = new Set();
    for (const [x, y, age, ts] of d.strikes) {
      const key = strikeKey(x, y, ts);
      live.add(key);
      if (!LIGHTNING.seen.has(key))       // a strike we have not seen: its flash starts now (a little later), unless it is old news
        LIGHTNING.seen.set(key, age > LIGHTNING_NEW ? -1e12 : now + strikeJitter(key) * LIGHTNING_SPREAD * 1000);
    }
    for (const k of LIGHTNING.seen.keys()) if (!live.has(k)) LIGHTNING.seen.delete(k);
    LIGHTNING.strikes = d.strikes.map(([x, y, age, ts]) => [x, y, age, LIGHTNING.seen.get(strikeKey(x, y, ts))]);
    map.redraw();
  } catch (e) { /* no run yet, or the lock is busy: the next poll */ }
  LIGHTNING.busy = false;
}
// is any flash still showing (to keep the map redrawing while they fade)
function lightningFlashing() {
  if (!LIGHTNING.strikes.length || $('showLightningAll').checked) return false;
  const now = performance.now();
  return LIGHTNING.strikes.some(s => now - s[3] < LIGHTNING_LIFE * 1000);
}
function drawLightning(g, m, list) {
  if (!list || !list.length) return;
  const all = $('showLightningAll').checked, now = performance.now();
  g.save();
  const big = m.scale >= 1.2, size = Math.min(1.1, Math.max(0.55, m.scale / 9));       // the bolt's size by zoom
  for (let i = list.length - 1; i >= 0; i--) {                                        // oldest first, the newest on top
    const [x, y, age, start] = list[i];
    let alpha = 1, col, ring = false;
    if (all) {
      col = (STRIKE_COL.find(c => age <= c[0]) || STRIKE_COL[2])[1]; ring = age < 60;
    } else {
      const shown = (now - start) / 1000;                                             // s since its flash began
      if (shown < 0 || shown > LIGHTNING_LIFE) continue;
      alpha = shown > LIGHTNING_LIFE - LIGHTNING_FADE ? (LIGHTNING_LIFE - shown) / LIGHTNING_FADE : 1;
      col = shown < 1.2 ? '#ffffff' : '#ffe94a'; ring = shown < 1.2;                // white at the flash, then yellow
    }
    const [px, py] = m.toScreen(x, y);
    if (px < -12 || py < -12 || px > m.W + 12 || py > m.H + 12) continue;
    g.globalAlpha = alpha;
    if (!big) { g.fillStyle = col; g.fillRect(px - 1.5, py - 1.5, 3, 3); continue; }  // zoomed out: a dot
    g.save(); g.translate(px, py); g.scale(size, size);
    if (ring) { g.strokeStyle = 'rgba(255,255,255,.8)'; g.lineWidth = 1.5; g.beginPath(); g.arc(0, 0, 11, 0, 7); g.stroke(); }
    g.fillStyle = col; g.strokeStyle = 'rgba(0,0,0,.85)'; g.lineWidth = 1.4;
    BOLT ||= new Path2D('M2 -9 L-4 1 L0 1 L-2 9 L4 -2 L0 -2 Z'); g.stroke(BOLT); g.fill(BOLT);
    g.restore();
  }
  g.globalAlpha = 1;
  g.restore();
}

// ------------------------------------------------------------------ overlays
function drawOverlay(g, m) {
  const run = S.run;
  if (!S.setup) return;
  // the simulated weather (synoptic mode), then fronts and air masses, under everything else (not under real data)
  const real = Init.showing();
  if (!real) { g.save(); Syn.draw(g, m); g.restore(); }
  // the model viewer's contours, highs and lows, wind barbs and title over the shaded product (forecast.js)
  let dxKm = 0;
  if (S.rasterInfo && (real || !isRadarProduct(S.product))) {
    const dx = Math.min(...S.rasterInfo.patches.map(p => (p.x1 - p.x0) / p.nx));
    dxKm = isFinite(dx) ? dx : 0;
    g.save(); Forecast.draw(g, m, real ? Init.composeKey() : S.product, dxKm); g.restore();
  }
  updateTimePill(dxKm);
  if (real) { g.save(); Init.draw(g, m); g.restore(); }
  g.save(); Fronts.draw(g, m); g.restore();
  if ($('showLightning').checked && run && !S.detached && S.live) drawLightning(g, m, LIGHTNING.strikes);      // the last hour's strikes, under the warnings
  // the automatic warnings in force (warnings_auto.py), NWS colours in a black casing
  if ($('showWarnings').checked && run && run.warnings) drawWarnings(g, m, run.warnings);
  drawBrushes(g, m);
  {                                                    // the cold pool and inflow brushes' strokes still working
    const live = runActive() ? run : null;
    $('cpClear').classList.toggle('hidden', !live || !(live.cold_brushes || []).length);
    $('ibClear').classList.toggle('hidden', !live || !(live.inflow_brushes || []).length);
    if (live) { drawColdBrushes(g, m, live); drawInflowBrushes(g, m, live); }
  }
  drawPockets(g, m);
  drawDomainShape(g, m);
  // the storm firing area: orange dashes
  const fa = (S.run && S.run.settings && S.run.settings.fire_area) || S.setup.fire_area;
  if (fa) {
    const [ax, ay] = m.toScreen(fa[0] / 1000, fa[1] / 1000), [bx, by] = m.toScreen(fa[2] / 1000, fa[3] / 1000);
    g.save(); g.strokeStyle = 'rgba(249,115,22,.9)'; g.lineWidth = 2; g.setLineDash([10, 6]);
    g.strokeRect(Math.min(ax, bx), Math.min(ay, by), Math.abs(bx - ax), Math.abs(by - ay));
    g.fillStyle = 'rgba(249,115,22,.95)'; g.font = '11px Segoe UI';
    g.fillText('storm firing area', Math.min(ax, bx) + 4, Math.min(ay, by) + 14); g.restore();
  }
  // patches
  if ($('showPatches').checked && run && run.patches && !S.detached) {
    g.strokeStyle = 'rgba(120,180,255,.55)'; g.setLineDash([6, 5]); g.lineWidth = 1;
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(160,200,255,.8)';
    for (const p of run.patches) {
      const [a, b] = m.toScreen(p.x0 / 1000, p.y1 / 1000), [c, d] = m.toScreen(p.x1 / 1000, p.y0 / 1000);
      g.strokeRect(a, b, c - a, d - b);
      const held = p.held < 0 ? '  · locked' : p.held > 0 ? `  · held ${Math.ceil(p.held / 60)} min` : '';
      g.fillText(`${run.fixed_cells ? 'domain' : 'patch ' + p.id}  ${p.nx}×${p.ny}${held}`, a + 4, b + 13);
    }
    // refinement nests: solid, with their spacing
    // (white: the warnings' yellow, red and moccasin sit on the same storms)
    g.strokeStyle = 'rgba(255,255,255,.85)'; g.setLineDash([]); g.lineWidth = 1.5; g.fillStyle = 'rgba(255,255,255,.9)';
    for (const p of (run.nests || [])) {
      const [a, b] = m.toScreen(p.x0 / 1000, p.y1 / 1000), [c, d] = m.toScreen(p.x1 / 1000, p.y0 / 1000);
      g.strokeRect(a, b, c - a, d - b);
      g.fillText(`nest ${p.id}  ${fmtM(p.dx)} m${p.hand ? ' (yours)' : ''}`, a + 4, b + 13);
    }
    // a patch or nest being dragged with the Move tool
    if (S.moveGhost) {
      const q = S.moveGhost, [a, b] = m.toScreen(q.x0, q.y1), [c, d] = m.toScreen(q.x1, q.y0);
      g.save(); g.strokeStyle = '#f2b84b'; g.lineWidth = 2; g.setLineDash([8, 4]);
      g.fillStyle = 'rgba(242,184,75,.08)'; g.fillRect(a, b, c - a, d - b); g.strokeRect(a, b, c - a, d - b);
      g.fillStyle = '#f2b84b'; g.font = '12px Segoe UI'; g.fillText(q.label, a + 4, b - 5); g.restore();
    }
    g.strokeStyle = 'rgba(120,180,255,.55)'; g.setLineDash([6, 5]); g.lineWidth = 1; g.fillStyle = 'rgba(160,200,255,.8)';
    // a fixed-size domain: where new storms can start
    const sa = runActive() && run.start_area;
    if (sa && sa[2] > sa[0] && sa[3] > sa[1]) {
      const [a, b] = m.toScreen(sa[0] / 1000, sa[3] / 1000), [c, d] = m.toScreen(sa[2] / 1000, sa[1] / 1000);
      g.strokeStyle = 'rgba(120,180,255,.3)'; g.setLineDash([2, 4]);
      g.strokeRect(a, b, c - a, d - b);
    }
    g.setLineDash([]);
  }
  // OutbreakLab mode: the square where warm-sector storms can form
  const ao = autoCfg();
  if (ao.on) {
    const h = ao.area_km / 2, [a, b] = m.toScreen(-h, h), [c, d] = m.toScreen(h, -h);
    g.strokeStyle = 'rgba(255,190,90,.6)'; g.setLineDash([10, 6]); g.lineWidth = 1.2;
    g.strokeRect(a, b, c - a, d - b); g.setLineDash([]);
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(255,200,120,.85)';
    g.fillText('OutbreakLab mode: storms form in the warm sector here', a + 4, d - 6);
  }
  // cities
  if (m.scale > 1.5) {
    g.font = '11px Segoe UI'; g.fillStyle = 'rgba(220,226,235,.75)';
    const minpop = m.scale > 6 ? 5000 : m.scale > 3 ? 25000 : 100000;
    for (const c of S.cities) {
      if (c.pop < minpop) continue;
      const [x, y] = m.toScreen(c.x, c.y);
      if (x < -50 || y < -20 || x > m.W + 50 || y > m.H + 20) continue;
      g.fillRect(x - 1.5, y - 1.5, 3, 3); g.fillText(c.name, x + 4, y - 3);
    }
  }
  // radar sites while choosing
  if (S.tool === 'radar') {
    const want = +$('radarKind').value;
    g.fillStyle = want === 3 ? '#f2913a' : want === 4 ? '#9b6cf2' : '#4aa3ff'; g.font = '10px Segoe UI';
    for (const s of S.sites) {
      if (!siteOfKind(s, want)) continue;
      const [x, y] = m.toScreen(s.x, s.y);
      g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill(); g.fillText(s.icao, x + 5, y + 3);
    }
  }
  if ($('showTorTracks').checked && run && run.tornado_tracks && !S.detached) drawTornadoTracks(g, m, run.tornado_tracks);
  REPORT_HIT = [];
  if (run && !S.detached && S.live) { drawStormReports(g, m, run.storm_reports); drawTornadoReports(g, m, run.tornado_reports); }   // chasers' reports
  // radars, storm starts and zones: the run's while it runs, else the setup's (what the next run gets)
  const live = runActive() ? run : null;
  const radars = live ? live.radars : S.setup.radars.map(r => {
    if (r.kind === 'dow') return r.x !== undefined ? r : null;             // parked where it was clicked
    const s = S.sites.find(q => q.icao === r.icao); return s ? { ...r, x: s.x * 1000, y: s.y * 1000 } : null;
  }).filter(Boolean);
  for (const r of radars) {
    const [x, y] = m.toScreen(r.x / 1000, r.y / 1000);
    const dow = r.kind === 'dow';
    g.strokeStyle = r.icao === S.radar ? '#ffffff' : dow ? '#f2b84b' : '#9fc3ff'; g.lineWidth = 1.5;
    if (dow) { g.strokeRect(x - 5, y - 4, 10, 8); } else { g.beginPath(); g.arc(x, y, 5, 0, 7); g.stroke(); }
    g.fillStyle = '#fff'; g.font = 'bold 11px Segoe UI'; g.fillText(r.icao, x + 7, y - 6);
    g.strokeStyle = dow ? 'rgba(242,184,75,.35)' : 'rgba(160,190,230,.25)'; g.lineWidth = 1;
    for (const rk of dow ? [30, 60] : [100, 230]) { g.beginPath(); g.arc(x, y, rk * m.scale, 0, 7); g.stroke(); }
  }
  // storm starts (the cell markers, hidden with the map bar's Cell markers box; not the latch pushes,
  // nor the seed vortices: the cyclones draw their own L)
  const starts = !$('showCells').checked ? []
    : live && live.starts ? live.starts.filter(s => s.why !== 'latch' && s.why !== 'thermal' && s.kind !== 'vortex') : S.setup.storms;
  for (const s of starts) {
    const [x, y] = m.toScreen(s.x / 1000, s.y / 1000);
    g.strokeStyle = '#f2b84b'; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(x - 6, y); g.lineTo(x + 6, y); g.moveTo(x, y - 6); g.lineTo(x, y + 6); g.stroke();
    if (s.vx !== undefined && (s.vx || s.vy)) {
      const L = 15 * 60 / 1000 * m.scale;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + s.vx * L, y - s.vy * L); g.stroke();
    }
  }
  // zones
  const zones = live && live.zones ? live.zones : S.setup.zones;
  g.strokeStyle = 'rgba(242,184,75,.7)'; g.setLineDash([4, 4]);
  for (const z of zones) {
    const [a, b] = m.toScreen(z.x0 / 1000, z.y1 / 1000), [c, d] = m.toScreen(z.x1 / 1000, z.y0 / 1000);
    g.strokeRect(a, b, c - a, d - b);
  }
  g.setLineDash([]);
  // nudger cells: each one's planned path, from its start to where it meets the storm; while a storm
  // is being picked, the storms' deep updrafts (interactions.Tracks)
  if (live) {
    for (const n of $('showCells').checked ? live.nudgers || [] : []) {
      const [a, b] = m.toScreen(n.start[0] / 1000, n.start[1] / 1000);
      const [c, d] = m.toScreen(n.meet_point[0] / 1000, n.meet_point[1] / 1000);
      const over = ['merged', 'missed', 'no updraft', 'storm gone'].includes(n.status);
      g.strokeStyle = over ? 'rgba(200,160,255,.35)' : 'rgba(200,160,255,.9)'; g.lineWidth = 1.5;
      g.setLineDash([5, 4]); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([]);
      g.beginPath(); g.arc(c, d, 4, 0, 7); g.stroke();
      g.fillStyle = 'rgba(220,195,255,.9)'; g.font = '11px Segoe UI';
      g.fillText(`nudger #${n.id}: ${n.status}`, a + 6, b + 4);
    }
    if (S.tool === 'nudger') {
      g.font = '10px Segoe UI';
      for (const t of live.tracks || []) {
        const [x, y] = m.toScreen(t.x / 1000, t.y / 1000);
        g.strokeStyle = '#ff9ad5'; g.lineWidth = 1.5;
        g.beginPath(); g.arc(x, y, 3 + Math.min(t.w, 80) / 10, 0, 7); g.stroke();
        g.fillStyle = '#ffd0ea'; g.fillText(`storm ${t.id} · ${t.w.toFixed(0)} m/s`, x + 9, y - 6);
      }
    }
  }
  if (!S.detached) Metar.draw(g, m);
  drawTornadoZoom(g, m, run);
  Vol.drawBox(g, m);
  Trop.draw(g, m);
}

// the tornado zoom (tornado.py): its finest nest's box, the vortex it follows, and the surface pressure minimum's
// track (orange, like the "surface pressure minima" line of a research rendering)
function drawTornadoZoom(g, m, run) {
  const tz = run && !S.detached ? run.tornado : null;
  $('tornadoView').classList.toggle('hidden', !tz);
  $('tornadoRemove').classList.toggle('hidden', !tz);
  if (!tz) return;
  g.save();
  const tr = tz.track || [];
  if (tr.length > 1) {
    g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = 4; g.beginPath();
    tr.forEach((p, i) => { const [a, b] = m.toScreen(p[1] / 1000, p[2] / 1000); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    g.stroke();
    g.strokeStyle = '#ff8a1e'; g.lineWidth = 2; g.stroke();
  }
  if (tz.box) {
    const [a, b] = m.toScreen(tz.box[0] / 1000, tz.box[3] / 1000), [c, d] = m.toScreen(tz.box[2] / 1000, tz.box[1] / 1000);
    g.strokeStyle = '#ffb02e'; g.lineWidth = 1.5; g.strokeRect(a, b, c - a, d - b);
    g.font = '11px Segoe UI'; g.fillStyle = '#ffd38a';
    const f = tz.found;
    g.fillText(`tornado zoom ${fmtM(tz.dx)} m` + (tz.dz0 ? ` (${fmtM(tz.dz0)} m lowest layer)` : '') +
      (f ? ` · ${(f.dp).toFixed(0)} hPa · ${Math.round(f.vmax)} m/s` : ''), a + 4, b - 5);
  } else {
    const [a, b] = m.toScreen(tz.x / 1000, tz.y / 1000);
    g.fillStyle = '#ffd38a'; g.font = '11px Segoe UI';
    g.fillText(tz.waiting ? `tornado zoom: ${tz.waiting}` : 'tornado zoom: placing…', a + 8, b);
  }
  const [x, y] = m.toScreen(tz.x / 1000, tz.y / 1000);
  g.strokeStyle = '#ffb02e'; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(x - 6, y); g.lineTo(x + 6, y); g.moveTo(x, y - 6); g.lineTo(x, y + 6); g.stroke();
  g.restore();
}

// tornado tracks (Simulation.tornado_tracks): each path colored by its estimated EF rating along it, up to
// the frame on screen when replaying; smoothed again on screen (Chaikin corner cutting) so it reads as a path
const EF_COLORS = ['#7fdcff', '#3ccf7a', '#f5d33a', '#f2913a', '#e8413c', '#c13ae8'];
function chaikin(p, n) {
  for (let k = 0; k < n && p.length > 2; k++) {
    const q = [p[0]];
    for (let i = 0; i < p.length - 1; i++) {
      const [x0, y0, e0] = p[i], [x1, y1, e1] = p[i + 1];
      q.push([0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1, e0], [0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1, e1]);
    }
    q.push(p[p.length - 1]);
    p = q;
  }
  return p;
}
function drawTornadoTracks(g, m, tracks) {
  const fr = S.frames.length ? S.frames[S.frameIdx < 0 ? S.frames.length - 1 : Math.min(S.frameIdx, S.frames.length - 1)] : null;
  const tNow = fr && !S.live ? fr.t : Infinity;
  g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
  for (const tr of tracks) {
    const pts = tr.pts.filter(p => p[0] <= tNow + 1);
    if (pts.length < 2) continue;
    const scr = chaikin(pts.map(p => { const [x, y] = m.toScreen(p[1] / 1000, p[2] / 1000); return [x, y, Math.max(p[3], 0)]; }), 3);
    // a dark casing, then each piece in its EF color and width
    g.strokeStyle = 'rgba(0,0,0,.55)';
    g.lineWidth = 4 + 1.2 * Math.max(...scr.map(p => p[2]));
    g.beginPath(); g.moveTo(scr[0][0], scr[0][1]); for (const p of scr) g.lineTo(p[0], p[1]); g.stroke();
    for (let i = 0; i < scr.length - 1; i++) {
      const ef = Math.round(scr[i][2]);
      g.strokeStyle = EF_COLORS[ef]; g.lineWidth = 2 + 1.2 * ef;
      g.beginPath(); g.moveTo(scr[i][0], scr[i][1]); g.lineTo(scr[i + 1][0], scr[i + 1][1]); g.stroke();
    }
    const efMax = Math.max(...pts.map(p => p[3]));
    const [sx, sy] = scr[0], [ex, ey] = scr[scr.length - 1];
    g.fillStyle = '#fff'; g.beginPath(); g.arc(sx, sy, 3, 0, 7); g.fill();
    if (tr.active && tNow === Infinity) { g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(ex, ey, 6, 0, 7); g.stroke(); }
    const rr = tNow === Infinity && (S.run && S.run.tornado_reports || []).find(q => q.tid === tr.id);
    const label = `T${tr.id} EF${efMax} (est.)` + (rr ? ` · ${rr.stage}` : '');
    g.font = '600 11px Inter, Segoe UI, sans-serif';
    const w = g.measureText(label).width;
    g.fillStyle = 'rgba(10,14,20,.8)'; g.fillRect(ex + 8, ey - 16, w + 10, 17);
    g.fillStyle = EF_COLORS[Math.max(efMax, 0)]; g.fillText(label, ex + 13, ey - 4);
  }
  g.restore();
}

// ------------------------------------------------------------------ the chasers' reports (reports.py)
// tornado reports (each tornado's stage and its chasers' words), hail and wind reports, wall clouds and funnel clouds
const STAGE_COL = { Forming: '#7fdcff', Intensifying: '#ff9a2e', Mature: '#ff2b2b', Weakening: '#ffd24a', 'Roping out': '#ff4fd8', Dissipated: '#9aa6b6' };
const STORM_COL = { hail: '#2ecc71', wind: '#4aa3ff', wall: '#9fb3c8', rotwall: '#ff9a2e', funnel: '#ffe066' };
const STORM_NAME = { hail: 'Hail report', wind: 'Wind report', wall: 'Wall cloud', rotwall: 'Rotating wall cloud', funnel: 'Funnel cloud' };
const REP_SWITCH = [['repTornado', 'tornado'], ['repHail', 'hail'], ['repWind', 'wind'], ['repWall', 'wall'], ['repFunnel', 'funnel']];
const REP_ON = (() => {                                // which kinds show (the map bar's Reports menu), kept per browser
  let k = {};
  try { k = JSON.parse(localStorage.getItem('arht.repKinds') || '{}'); } catch (e) { /* private window */ }
  return Object.fromEntries(REP_SWITCH.map(([, n]) => [n, k[n] !== false]));
})();
const repKind = q => (q.kind === 'rotwall' ? 'wall' : q.kind);
let REPORT_HIT = [], reportOpen = null, reportKey = '', photoBusy = false;

function stormIcon(g, x, y, s, kind) {
  const col = STORM_COL[kind];
  g.save(); g.translate(x, y);
  g.fillStyle = 'rgba(8,10,14,.92)'; g.strokeStyle = col; g.lineWidth = 1.8;
  g.beginPath(); g.arc(0, 0, s, 0, 7); g.fill(); g.stroke();
  g.fillStyle = '#fff'; g.strokeStyle = '#fff'; g.lineCap = 'round'; g.lineWidth = 1.3;
  if (kind === 'hail') { for (const [dx, dy, r] of [[-3.2, -2.5, 1.9], [2.8, -1.6, 1.9], [-0.4, 3, 2.2]]) { g.beginPath(); g.arc(dx, dy, r, 0, 7); g.fill(); } }
  else if (kind === 'wind') { for (const [yy, w] of [[-3.4, 7], [0, 9], [3.4, 6]]) { g.beginPath(); g.moveTo(-5, yy); g.lineTo(-5 + w, yy); g.stroke(); } }
  else if (kind === 'funnel') {                                               // a funnel that stops short of the ground
    g.beginPath(); g.moveTo(-5.5, -4); g.lineTo(5.5, -4); g.stroke();
    g.beginPath(); g.moveTo(-3.6, -2.6); g.lineTo(3.6, -2.6); g.lineTo(0.9, 2.2); g.lineTo(-0.3, 4.2); g.lineTo(-0.9, 2.2); g.closePath(); g.fill();
  } else {                                                                    // a wall cloud: a block lowered under the cloud base (rotating: an arrow round it)
    g.beginPath(); g.moveTo(-6, -3.5); g.lineTo(6, -3.5); g.stroke();
    g.fillRect(-3, -3.5, 6, 4.4);
    if (kind === 'rotwall') { g.strokeStyle = col; g.lineWidth = 1.3; g.beginPath(); g.arc(0, 0.6, 5.2, 0.4, 4.6); g.stroke();
      g.fillStyle = col; g.beginPath(); g.moveTo(-3.6, 4.2); g.lineTo(-6.4, 4.4); g.lineTo(-4.4, 1.8); g.closePath(); g.fill(); }
  }
  g.restore();
}
function drawStormReports(g, m, list) {
  list = (list || []).filter(q => REP_ON[repKind(q)]);
  if (!list.length) return;
  g.save(); g.textBaseline = 'middle';
  const key = q => (q.storm ?? 'r' + q.rot) + q.kind, newest = new Map();
  for (const q of list) if (!newest.has(key(q)) || q.t > newest.get(key(q)).t) newest.set(key(q), q);
  for (const q of list) {
    const [x, y] = m.toScreen(q.x / 1000, q.y / 1000);
    if (x < -40 || y < -40 || x > m.W + 40 || y > m.H + 40) continue;
    const last = newest.get(key(q)) === q;
    g.globalAlpha = last ? 1 : 0.55;
    stormIcon(g, x, y, last ? 10 : 8, q.kind);
    if (last) {
      const t = q.kind === 'hail' ? `${q.hail.toFixed(2)} in` : q.kind === 'wind' ? `${q.mph} mph` : STORM_NAME[q.kind];
      g.font = '700 10px Inter, Segoe UI, sans-serif';
      const w = g.measureText(t).width + 10;
      g.fillStyle = 'rgba(8,10,14,.88)'; g.fillRect(x + 12, y - 8, w, 16);
      g.fillStyle = STORM_COL[q.kind]; g.fillText(t, x + 17, y + 0.5);
    }
    REPORT_HIT.push({ x, y, storm: q });
    g.globalAlpha = 1;
  }
  g.restore();
}
// a tornado icon: a dark tile with the stage's colour round it and a white funnel under a cloud base
function tornadoIcon(g, x, y, s, col, lead) {
  g.save(); g.translate(x, y);
  g.fillStyle = 'rgba(8,10,14,.92)'; g.strokeStyle = col; g.lineWidth = lead ? 2.6 : 1.8;
  g.beginPath(); g.roundRect ? g.roundRect(-s, -s, 2 * s, 2 * s, 5) : g.rect(-s, -s, 2 * s, 2 * s); g.fill(); g.stroke();
  const k = s / 11;
  g.fillStyle = '#fff'; g.strokeStyle = '#fff'; g.lineWidth = 1.2 * k; g.lineCap = 'round';
  g.beginPath(); g.moveTo(-8 * k, -6.5 * k); g.lineTo(8 * k, -6.5 * k); g.stroke();                 // the cloud base
  g.beginPath(); g.moveTo(-6 * k, -4.5 * k); g.lineTo(6 * k, -4.5 * k); g.lineTo(2.2 * k, 0); g.lineTo(3 * k, 3.4 * k);
  g.lineTo(0.2 * k, 7 * k); g.lineTo(-1.2 * k, 3.6 * k); g.lineTo(-2.6 * k, 0); g.closePath(); g.fill();       // the funnel
  g.fillStyle = col; g.fillRect(-4 * k, 7.2 * k, 8 * k, 1.4 * k);                                           // the debris cloud
  g.restore();
}
// each chaser's latest report where they stand, a dashed line to the tornado; the newest one labelled
function drawTornadoReports(g, m, list) {
  if (!REP_ON.tornado || !list || !list.length) return;
  g.save(); g.textBaseline = 'middle'; g.lineJoin = 'round';
  const off = (x, y) => x < -60 || y < -60 || x > m.W + 60 || y > m.H + 60;
  for (const r of list) {
    if (!r.reports.length) continue;                                 // only a reported tornado gets icons
    const col = STAGE_COL[r.stage] || '#ff2b2b', [tx, ty] = m.toScreen(r.x / 1000, r.y / 1000);
    const newest = r.reports[r.reports.length - 1], byChaser = new Map();
    for (const q of r.reports) byChaser.set(q.cid || 1, q);
    for (const q of byChaser.values()) {
      const [x, y] = m.toScreen(q.x / 1000, q.y / 1000);
      if (off(x, y) && off(tx, ty)) continue;
      const lead = q === newest, s = lead ? 11 : 9;
      g.globalAlpha = r.active ? (lead ? 1 : 0.85) : 0.6;
      g.setLineDash([4, 4]); g.strokeStyle = col; g.lineWidth = lead ? 1.2 : 0.8; g.beginPath(); g.moveTo(x, y); g.lineTo(tx, ty); g.stroke(); g.setLineDash([]);
      tornadoIcon(g, x, y, s, col, lead);
      if (lead) {
        const head = `#${r.tid} ${r.stage}`, desc = r.desc ? (r.desc.length > 46 ? r.desc.slice(0, 45) + '…' : r.desc) : '';
        g.font = '700 11px Inter, Segoe UI, sans-serif';
        const w1 = g.measureText(head).width;
        g.font = 'italic 10px Inter, Segoe UI, sans-serif';
        const w2 = desc ? g.measureText(desc).width : 0, wd = Math.max(w1, w2) + 12, hh = desc ? 31 : 17, lx = x - wd / 2, ly = y + s + 5;
        g.fillStyle = 'rgba(8,10,14,.88)'; g.fillRect(lx, ly, wd, hh);
        g.fillStyle = col; g.fillRect(lx, ly, 3, hh);
        g.font = '700 11px Inter, Segoe UI, sans-serif'; g.fillStyle = '#fff'; g.fillText(head, lx + 7, ly + 9);
        if (desc) { g.font = 'italic 10px Inter, Segoe UI, sans-serif'; g.fillStyle = '#ffe9a8'; g.fillText(desc, lx + 7, ly + 23); }
      }
      REPORT_HIT.push({ x, y, tid: r.tid });
      g.globalAlpha = 1;
    }
  }
  g.restore();
}
// the report under a click on the map (world km), or null
function reportAt(x, y) {
  const [px, py] = map.toScreen(x, y);
  const hit = REPORT_HIT.map(h => [Math.hypot(h.x - px, h.y - py), h]).filter(h => h[0] <= 16).sort((p, q) => p[0] - q[0])[0];
  return hit ? hit[1] : null;
}
function rptCard(head, body) {
  const c = $('rptCard');
  c.innerHTML = `<div class="cyc-head">${head}<button class="cyc-x" title="Close">✕</button></div>${body}`;
  c.querySelector('.cyc-x').onclick = () => { reportOpen = null; c.classList.add('hidden'); };
  c.classList.remove('hidden');
}
function stormCard(q) {
  reportOpen = null;
  const why = q.kind === 'hail' || q.kind === 'wind'
    ? '<div class="rpt-meta">Reports like this make the severe thunderstorm warning an observed one (hail of 1 in or more, gusts of 58 mph or more).</div>'
    : q.vrot_kt ? `<div class="rpt-meta">The model's low-level rotation under it: ${q.vrot_kt} kt</div>` : '';
  rptCard(`<b style="color:${STORM_COL[q.kind]}">${STORM_NAME[q.kind] || 'Report'}</b>`,
    `<div class="rpt-desc">${esc(q.desc)}</div><div class="rpt-meta"><b>${esc(q.name)}</b> · ${esc(q.who)}</div>
     <div class="rpt-meta">${q.road ? 'On the road near' : 'Near'} ${esc(q.town)} · ${Math.round(q.t / 60)} min</div>${why}`);
}
function reportCard(tid) {                  // a tornado's card: its stage, the photo, every chaser's reports (newest first)
  const r = S.run && (S.run.tornado_reports || []).find(q => q.tid === tid);
  if (!r) { $('rptCard').classList.add('hidden'); reportOpen = null; return; }
  const key = JSON.stringify([r.stage, r.mph, r.active, r.reports.map(q => [q.id, q.photo])]);
  if (key === reportKey && reportOpen === tid && !$('rptCard').classList.contains('hidden')) return;
  reportOpen = tid; reportKey = key;
  const ph = r.reports.find(q => q.photo), mins = Math.max(0, ((r.t || 0) - (r.t0 || 0)) / 60).toFixed(1);
  rptCard(`<b style="color:${STAGE_COL[r.stage] || 'inherit'}">#${r.tid} Tornado</b> · ${esc(r.stage)}`,
    (ph ? `<img src="/api/reports/photo?id=${ph.id}" alt="3-D view of the tornado">` : '<div class="rpt-nophoto">A photo attaches when the 3-D view is open on this tornado</div>') +
    `<div class="rpt-meta">EF${r.ef} · ${r.mph} mph · ${mins} min on the ground${r.active ? '' : ' · lifted'}</div>
     <div class="rpt-desc">${esc(r.desc || '')}</div>` +
    r.reports.slice(-10).reverse().map(q => `<div class="rpt-line"><b>${esc(q.name || q.who)}</b> <i>${esc(q.who)}</i> · ${esc(q.desc)}<br>
      <span>tornado ${q.off_mi} mi ${esc(q.toward)} of them, ${q.road ? 'on the road near' : 'near'} ${esc(q.town)} · ${Math.round(q.t / 60)} min</span></div>`).join(''));
}
async function reportPhotos() {             // a photo of each reported tornado, from the 3-D view when it is up on it
  const run = S.run;
  if (photoBusy || !run || !run.tornado_reports || !window.Vol || !Vol.photoReady()) return;
  const b = Vol.state().box;
  for (const r of run.tornado_reports) {
    const q = r.reports.find(x => !x.photo);
    if (!q || !r.active) continue;
    const x = r.x / 1000, y = r.y / 1000;
    if (x < b[0] - 1 || x > b[2] + 1 || y < b[1] - 1 || y > b[3] + 1) continue;
    photoBusy = true;
    try { const url = Vol.snapshot(); if (url) { await api('/api/reports/photo', { id: q.id, data: url }); q.photo = true; } }
    catch (e) { /* the next try */ }
    photoBusy = false;
    return;
  }
}

// a nudger cell from the Storms tab (sim._send_nudger / _plan_nudger)
function nudgerForm() {
  const num = (id, lo, hi, d) => { const v = parseFloat($(id).value); return isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  return { motion: $('ndMotion').value, lead_min: num('ndLead', 10, 60, 20), aim_km: num('ndAim', -40, 40, 0),
           strength: num('ndStrength', 3, 20, 8), radius_km: num('ndRadius', 3, 15, 6) };
}

// the Move tool: what is under (x, y) km -- a nest (the smallest first, they sit inside patches), else a patch
function moveHit(x, y) {
  const run = runActive() ? S.run : null;
  if (!run) return null;
  const inside = p => x * 1000 >= p.x0 && x * 1000 <= p.x1 && y * 1000 >= p.y0 && y * 1000 <= p.y1;
  const nests = (run.nests || []).filter(n => inside(n) && !n.pinned)          // the tornado zoom's follow its vortex
    .sort((a, b) => (a.x1 - a.x0) - (b.x1 - b.x0));
  if (nests.length) return { kind: 'nest', p: nests[0] };
  const p = (run.patches || []).find(inside);
  return p ? { kind: 'patch', p } : null;
}

// dragging one: its outline follows the mouse (S.moveGhost, drawn by drawOverlay), dropped where it is let go;
// let go without moving: a click (a nest added on the storm there)
function moveGrab(x, y) {
  const hit = moveHit(x, y);
  if (!hit) return null;
  const p = hit.p, w = (p.x1 - p.x0) / 1000, h = (p.y1 - p.y0) / 1000;
  const cx = (p.x0 + p.x1) / 2000, cy = (p.y0 + p.y1) / 2000;
  let moved = false, shift = !!map.shiftLatch;      // the map bar's Shift button on a touch screen
  const at = (a, b) => ({ x: cx + a - x, y: cy + b - y });
  const onKey = e => { shift = e.shiftKey || !!map.shiftLatch; };
  window.addEventListener('keydown', onKey); window.addEventListener('keyup', onKey);
  return {
    move(a, b) {
      if (Math.hypot(a - x, b - y) * map.scale > 4) moved = true;
      const c = at(a, b);
      S.moveGhost = { x0: c.x - w / 2, y0: c.y - h / 2, x1: c.x + w / 2, y1: c.y + h / 2,
        label: `${hit.kind} ${p.id}` + (hit.kind === 'patch' ? (shift ? ': lock here' : ': hold here 15 min') : '') };
      map.redraw();
    },
    async end(a, b) {
      window.removeEventListener('keydown', onKey); window.removeEventListener('keyup', onKey);
      S.moveGhost = null; map.redraw();
      if (!moved) { await addNestAt(x, y); return; }
      const c = at(a, b);
      try {
        if (hit.kind === 'nest') await api('/api/run/nest/move', { id: p.id, x: c.x, y: c.y });
        else await api('/api/run/patch/move', { id: p.id, x: c.x, y: c.y, lock: shift });
      } catch (e) { alert('Move: ' + e.message); }
    },
  };
}

async function addNestAt(x, y) {
  const run = runActive() ? S.run : null;
  if (!run) { alert('Moving patches and nests works on a running model.'); return; }
  try { await api('/api/run/nest/add', { x, y }); } catch (e) { alert('Nest: ' + e.message); }
}

// the Radar kind menu: 1 WSR-88D, 3 TDWR, 4 the world's other radars (types 4 S band and 5 C band)
const siteOfKind = (s, want) => want === 4 ? (s.type === 4 || s.type === 5) : s.type === want;

// ------------------------------------------------------------------ map tools
// ---------------------------------------------------------------- phones and touch screens
const TOUCH = !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
const PHONE = () => !!(window.matchMedia && window.matchMedia('(max-width: 820px)').matches);

// a hint written for a mouse and keyboard, in a touch screen's words
function touchWords(s) {
  if (!TOUCH) return s;
  return s.replace(/double-click or Enter/g, 'double-tap').replace(/, Esc to cancel/g, ', tap the tool again to cancel')
    .replace(/Shift when dropping a patch/g, "the map bar's Shift on when dropping a patch")
    .replace(/Hold the mouse and paint/g, 'Paint with a finger').replace(/\bClick/g, 'Tap').replace(/\bclick/g, 'tap');
}

// the phone layout's settings panel, over the map (the header's ☰)
function showPanel(on) {
  if (!PHONE()) return;
  document.body.classList.toggle('panel-open', on);
  $('panelToggle').setAttribute('aria-expanded', String(on));
}

function bindTouch() {
  $('panelToggle').onclick = () => showPanel(!document.body.classList.contains('panel-open'));
  $('shiftLatch').onclick = () => {
    map.shiftLatch = !map.shiftLatch;
    $('shiftLatch').setAttribute('aria-pressed', String(map.shiftLatch));
  };
  $('newRun').addEventListener('click', () => showPanel(false));
}

// ---------------------------------------------------------------- who is looking (server: Handler._role)
// "local": this PC. Another device signs in with a PIN (login.html): "control" gets the whole viewer, "watch" the
// view-only one -- no settings panel, no run controls or tools that change anything (the server refuses those too).
async function applyRole() {
  let role = 'local';
  try { role = (await getJSON('/api/session')).role || 'local'; } catch (e) { /* an older server: this PC */ }
  S.role = role;
  document.body.classList.toggle('view-only', role === 'watch');
  if (window.PcDash) PcDash.init(role);                 // the PC dashboard: other devices only
  if (role === 'local') return;
  $('roleBadge').textContent = role === 'watch' ? 'View only' : 'Control';
  $('roleBadge').className = 'role-badge ' + role;
  $('signOut').classList.remove('hidden');
  $('signOut').onclick = async () => {
    try { await api('/api/session/logout', {}); } catch (e) { /* signed out anyway */ }
    location.replace('/');
  };
}

function setTool(t) {
  S.tool = S.tool === t ? 'pan' : t;
  map.tool = S.tool;
  if (S.tool !== 'front') Fronts.cancelDraft();
  if (S.tool !== 'domshape') S.shapeDraft = null;
  for (const [id, name] of [['toolStorm', 'storm'], ['toolZone', 'zone'], ['toolRadar', 'radar'], ['pickCenter', 'center'],
                            ['toolFront', 'front'], ['toolFire', 'fire'], ['toolBrush', 'brush'], ['ndSend', 'nudger'],
                            ['synSndTool', 'synsnd'], ['synDomainTool', 'fire'], ['toolLow', 'tclow'], ['toolVolume', 'volume'], ['toolTornado', 'tornado'], ['toolColdBrush', 'coldbrush'], ['toolInflowBrush', 'inflowbrush'], ['toolMove', 'move'], ['toolDow', 'dow'], ['toolPocket', 'pocket'], ['toolDomShape', 'domshape']]) {
    $(id).classList.toggle('on', S.tool === name);
  }
  $('cpPanel').classList.toggle('hidden', S.tool !== 'coldbrush');     // a brush's settings while it is in use
  $('ibPanel').classList.toggle('hidden', S.tool !== 'inflowbrush');
  $('map').classList.toggle('crosshair', S.tool !== 'pan');
  const hints = { storm: 'Click to start a storm', zone: 'Drag a rectangle for random storm starts',
    nudger: 'Click a storm (its updraft is circled) to send a nudger at it',
    radar: 'Click near a radar site to add it', dow: 'Click where the DOW parks',
    center: 'Click the new map center (before launching a run)',
    front: 'Click points along the boundary — double-click or Enter to finish, Esc to cancel',
    fire: 'Drag a rectangle: new storms only fire inside it',
    volume: 'Drag a box around a storm: its 3-D view',
    tornado: 'Drag a small box (2-10 km) around a tornado or the low-level mesocyclone: a ~100 m grid follows it',
    move: 'Drag a patch or a nest to move it (Shift when dropping a patch: lock it there) · click a storm: add a nest on it',
    synsnd: 'Click anywhere: the simulated sounding there (Weather tab)',
    tclow: 'Click over warm water to place a surface low (Tropics tab settings)',
    brush: 'Hold the mouse and paint: the low-level winds under the stroke change (Atmosphere tab settings)',
    coldbrush: 'Hold the mouse and paint (or click a spot): the air under the stroke is cooled as set in the map bar. Press ❄ Cold pool brush again to put it away',
    inflowbrush: 'Hold the mouse and paint from where the air comes toward the storm (or click a spot): the low-level air under the stroke is warmed, moistened and pushed along it as set in the map bar. Press 🌬 Inflow brush again to put it away',
    pocket: 'Click the map: the sounding picked in the Atmosphere tab becomes a pocket there',
    domshape: 'Click the corners of the domain\'s outline — double-click or Enter to finish, Esc to cancel' };
  $('toolhint').textContent = touchWords(hints[S.tool] || '');
  if (S.tool !== 'pan') showPanel(false);                  // a phone: the map, to use the tool on
  $('toolhint').classList.toggle('hidden', S.tool === 'pan');
  map.redraw();
}

async function onMapClick(x, y) {
  if (S.tool === 'front') { Fronts.addPoint(x, y); return; }
  if (S.tool === 'tclow') { try { await Trop.place(x, y); } catch (e) { alert('Surface low: ' + e.message); } return; }
  if (S.tool === 'pan') {
    const rep = reportAt(x, y);
    if (rep) { if (rep.storm) stormCard(rep.storm); else { reportKey = ''; reportCard(rep.tid); } return; }
    const st = Metar.hit(x, y);
    if (st) { Metar.card(st.icao); return; }
    Trop.card(Trop.hit(x, y));
    return;
  }
  if (S.tool === 'synsnd') { Syn.soundingAt(x, y); return; }
  if (S.tool === 'move') { await addNestAt(x, y); return; }
  if (S.tool === 'pocket') { await placePocket(x, y); return; }
  if (S.tool === 'domshape') { (S.shapeDraft = S.shapeDraft || []).push([x, y]); map.redraw(); return; }
  if (S.tool === 'storm') {
    const st = {
      x: x * 1000, y: y * 1000, kind: $('stormKind').value, motion: $('stormMotion').value,
      strength: +$('stormStrength').value, radius: +$('stormRadius').value * 1000,
    };
    const a = runActive() && S.run.start_area;          // a fixed-size domain takes storms only inside it
    if (a && (st.x < a[0] || st.x > a[2] || st.y < a[1] || st.y > a[3]) &&
        !confirm('This run has a fixed-size domain: storms start only inside the dotted box. It shifts to take ' +
                 'one outside it only if its storms still fit (the Log says if not). Try anyway?')) return;
    if (runActive()) await api('/api/run/storm', st);
    else { S.setup.storms.push(st); renderLists(); }
  } else if (S.tool === 'nudger') {
    if (!runActive()) { alert('Nudgers go at the storms of a running run.'); return; }
    await api('/api/run/nudger', { ...nudgerForm(), target: { x: x * 1000, y: y * 1000 } });
    setTool('pan');
  } else if (S.tool === 'radar') {
    let best = null, bd = 1e9;
    const want = +$('radarKind').value;
    for (const s of S.sites) { const d = Math.hypot(s.x - x, s.y - y); if (d < bd && siteOfKind(s, want)) { bd = d; best = s; } }
    if (!best || bd > 150) { alert(`No ${want === 3 ? 'TDWR' : want === 4 ? 'international radar' : 'WSR-88D'} within 150 km of that point.`); return; }
    const legacy = $('radarEra').value === 'legacy' && want === 1;        // a 1990s WSR-88D (radar.LEGACY_VCPS)
    const r = { icao: best.icao, kind: want === 3 ? 'tdwr' : best.type === 5 ? 'cband' : legacy ? 'legacy' : 'wsr88d',
      vcp: +$('radarVcp').value, sails: legacy ? 0 : +$('radarSails').value,
      dealias: $('radarDealias').checked, volume_min: +$('radarVolume').value, floor: +$('radarFloor').value,
      noise: $('radarNoise').checked, clear_air: Math.max(0, Math.min(3, +$('radarClearAir').value || 0)), export: true };
    if (runActive()) await api('/api/run/radar', r);
    // a radar added during a run stays for the next run too
    S.setup.radars = S.setup.radars.filter(q => q.icao !== r.icao).concat([r]);
    renderLists(); fillRadarSelect();
    S.radar = r.icao;
  } else if (S.tool === 'dow') {
    setTool('pan');
    await deployDow(x, y);
  } else if (S.tool === 'center') {
    if (runActive()) { alert('Stop the run before moving the map.'); return; }
    const [lat, lon] = map.inv(x, y);
    $('lat0').value = lat.toFixed(2); $('lon0').value = lon.toFixed(2);
    readSetupFromForm(); await recenterSetup(); setTool('pan');
  }
  map.redraw();
}

// a new map center for the next run (none is running): the map moves there, and an ended run's
// frames, drawn around its own center, leave the map (reloadMap)
async function recenterSetup() {
  const r = S.run;
  if (r && (r.proj.lat0 !== S.setup.map.lat0 || r.proj.lon0 !== S.setup.map.lon0)) {
    S.detached = true; S.frames = []; S.lastFrameCount = -1;
    map.setRaster(null); map.setPPI(null); S.rasterInfo = null; S.ppiInfo = null; Forecast.clear();
  }
  S.centered = false; S.mapKey = ''; await reloadMap();
}

async function onZoneDrawn(x0, y0, x1, y1) {
  if (S.tool === 'fire') { await setFireArea([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000]); setTool('pan'); return; }
  if (S.tool === 'volume') { setTool('pan'); Vol.open([x0, y0, x1, y1]); return; }
  if (S.tool === 'tornado') {
    setTool('pan');
    if (!runActive()) { alert('The tornado zoom works on a running model: start a run first.'); return; }
    // any size: the server keeps it to 0.05-60 km and what the card holds (it says so in the Log when a level won't fit)
    const size = Math.min(60, Math.max(0.05, Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0))));
    const det = $('tornadoDetail').value;
    if (!pcConfirm(det, size)) return;
    try { await api('/api/run/tornado', { x: (x0 + x1) / 2, y: (y0 + y1) / 2, size_km: size, detail: det, ...coreAsk() }); }
    catch (e) { alert('Tornado zoom: ' + e.message); }
    return;
  }
  const z = { x0: x0 * 1000, y0: y0 * 1000, x1: x1 * 1000, y1: y1 * 1000, rate: +$('zoneRate').value,
    spacing: +$('zoneSpacing').value * 1000, t_start: +$('zoneStart').value * 60, t_end: +$('zoneEnd').value * 60 };
  if (runActive()) {
    z.t_start += S.run.t; z.t_end += S.run.t;
    await api('/api/run/zone', z);
  } else { S.setup.zones.push(z); renderLists(); }
  setTool('pan');
}

// each warning code's colour (S.warnColors: warnings_auto.colors, the Radar tab's pickers), line width and casing
const WARN_STYLE = { SPS: ['SPS', 2, 1], SVR: ['SVR', 2, 1], SVRC: ['SVR', 3, 2], SVRD: ['SVR', 3, 3],
  TOR: ['TOR', 2, 1], TORR: ['TORR', 3, 2], TORP: ['TORP', 3, 3], TORE: ['TORE', 4, 3] };
const WARN_COLOR_KINDS = [['SPS', 'Special weather statement'], ['SVR', 'Severe thunderstorm'],
  ['TOR', 'Tornado (radar indicated)'], ['TORR', 'Tornado (observed)'], ['TORP', 'Tornado (PDS)'],
  ['TORE', 'Tornado emergency']];
const hexColor = c => '#' + c.map(v => v.toString(16).padStart(2, '0')).join('');

function applyWarnColors(d) {
  for (const [k] of WARN_COLOR_KINDS) S.warnColors[k] = hexColor(d.colors[k]);
  setHTML('warnColors', WARN_COLOR_KINDS.map(([k, l]) =>
    `<label>${l} <input type="color" data-warn="${k}" value="${S.warnColors[k]}"></label>`).join(''));
  map.redraw();
}

async function saveWarnColors(body) {
  try { applyWarnColors(await getJSON('/api/warning_colors', body)); }
  catch (e) { alert('Could not save the warning colors: ' + e.message); }
}

function drawWarnings(g, m, list) {
  const order = { SPS: 0, SVR: 1, TOR: 2 };
  for (const w of list.filter(w => w.active).sort((a, b) => order[a.kind] - order[b.kind])) {
    const [kind, wd, cs] = WARN_STYLE[w.code] || WARN_STYLE.SVR, col = S.warnColors[kind];
    const pts = w.poly.map(([x, y]) => m.toScreen(x, y));
    g.save(); g.lineJoin = 'round';
    for (const [c, lw] of [['#000', wd + 2 * cs], [col, wd]]) {
      g.strokeStyle = c; g.lineWidth = lw; g.beginPath();
      pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath(); g.stroke();
    }
    g.restore();
  }
}

// hodograph brush strokes (boundaries.WindBrush): world-metre paths with their wind change
function brushList() { return (S.setup.wind_brushes = S.setup.wind_brushes || []); }

async function onBrushPainted(path) {
  if (S.tool === 'coldbrush') { await sendColdBrush(path); return; }
  if (S.tool === 'inflowbrush') { await sendInflowBrush(path); return; }
  brushList().push({ points: path.map(([x, y]) => [x * 1000, y * 1000]), radius: +$('brSize').value * 1000,
    back: +$('brBack').value, add: +$('brAdd').value, depth: +$('brDepth').value });
  await pushBrushes();
}

async function pushBrushes() {
  if (runActive()) {
    try { await api('/api/run/brushes', { brushes: brushList() }); }
    catch (e) { alert('Could not change the winds: ' + e.message); }
  }
  renderBrushes(); map.redraw();
}

function renderBrushes() {
  const el = $('brushList');
  if (!el) return;
  el.innerHTML = brushList().map((b, i) => `<div class="item"><div>Stroke ${i + 1} <span class="meta">${b.back > 0 ? 'backed ' + b.back + '°' : b.back < 0 ? 'veered ' + -b.back + '°' : 'same direction'}` +
    `, ${b.add >= 0 ? '+' : ''}${b.add} m/s below ${b.depth} m, ${b.radius / 1000} km wide</span></div>` +
    `<button data-brush="${i}" title="Remove this stroke">✕</button></div>`).join('');
}

function drawBrushes(g, m) {
  const list = (S.run && S.run.settings && S.run.settings.wind_brushes) || S.setup.wind_brushes || [];
  for (const b of list) {
    const pts = b.points.map(([x, y]) => m.toScreen(x / 1000, y / 1000));
    const wpx = Math.max(4, 2 * b.radius / 1000 * m.scale);
    g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [f, a] of [[1, 0.10], [0.6, 0.14], [0.3, 0.18]]) {            // feathered toward the edge
      g.strokeStyle = `rgba(167,139,250,${a})`; g.lineWidth = wpx * f;
      g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    }
    g.restore();
  }
}

// the cold pool brush (coldpool.ColdBrush, the user 2026-11-17: "a live brush ... you can set the strength too and the
// size"): a stroke (or a click) painted during a run, sent with the map bar's settings; the run keeps the strokes
function coldBrushForm() {
  const num = (id, lo, hi, d) => Math.max(lo, Math.min(hi, +$(id).value || d));
  return { dT: num('cpDT', 0.5, 12, 5), size_km: num('cpSize', 2, 80, 15), depth: num('cpDepth', 300, 3000, 1500),
    minutes: num('cpMinutes', 2, 120, 20), keep: $('cpKeep').checked, rain_only: $('cpRain').checked, moves: $('cpMoves').value };
}
async function sendColdBrush(path) {
  if (!runActive()) { alert('The cold pool brush works on a running run.'); return; }
  try { await api('/api/run/coldpool', { points: path, ...coldBrushForm() }); }
  catch (e) { alert('Cold pool brush: ' + e.message); }
  map.redraw();
}
function drawColdBrushes(g, m, live) {
  for (const b of live.cold_brushes || []) {
    const pts = b.points.map(([x, y]) => m.toScreen(x / 1000, y / 1000));
    const wpx = Math.max(4, 2 * b.radius / 1000 * m.scale), k = 0.4 + 0.6 * (b.factor ?? 1);
    g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [f, a] of [[1, 0.08], [0.6, 0.12], [0.3, 0.16]]) {
      g.strokeStyle = `rgba(96,165,250,${a * k})`; g.lineWidth = wpx * f;
      g.beginPath();
      if (pts.length === 1) { g.moveTo(pts[0][0] - 0.01, pts[0][1]); g.lineTo(pts[0][0], pts[0][1]); }
      else pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y));
      g.stroke();
    }
    const [lx, ly] = pts[0];
    g.fillStyle = '#bfdbfe'; g.font = '10px Segoe UI';
    g.fillText(`❄ −${b.dT} K${b.left_min == null ? '' : ' · ' + Math.round(b.left_min) + ' min'}`, lx + 6, ly - 6);
    g.restore();
  }
}

// the inflow brush (inflowbrush.InflowBrush, the user 2026-11-18: "an inflow brush and how strong it is and the size"):
// a stroke painted from where the air comes toward the storm (or a click), sent with the map bar's settings
function inflowBrushForm() {
  const num = (id, lo, hi, d) => Math.max(lo, Math.min(hi, +$(id).value || d));
  return { strength: $('ibStrength').value, size_km: num('ibSize', 2, 80, 15), depth: num('ibDepth', 300, 3000, 1000),
    minutes: num('ibMinutes', 2, 120, 20), keep: $('ibKeep').checked, push: $('ibPush').checked, moves: $('ibMoves').value };
}
async function sendInflowBrush(path) {
  if (!runActive()) { alert('The inflow brush works on a running run.'); return; }
  try { await api('/api/run/inflow', { points: path, ...inflowBrushForm() }); }
  catch (e) { alert('Inflow brush: ' + e.message); }
  map.redraw();
}
function drawInflowBrushes(g, m, live) {
  for (const b of live.inflow_brushes || []) {
    const pts = b.points.map(([x, y]) => m.toScreen(x / 1000, y / 1000));
    const wpx = Math.max(4, 2 * b.radius / 1000 * m.scale), k = 0.4 + 0.6 * (b.factor ?? 1);
    g.save(); g.lineCap = 'round'; g.lineJoin = 'round';
    for (const [f, a] of [[1, 0.08], [0.6, 0.12], [0.3, 0.16]]) {
      g.strokeStyle = `rgba(74,222,128,${a * k})`; g.lineWidth = wpx * f;
      g.beginPath();
      if (pts.length === 1) { g.moveTo(pts[0][0] - 0.01, pts[0][1]); g.lineTo(pts[0][0], pts[0][1]); }
      else pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y));
      g.stroke();
    }
    if (b.dir && pts.length > 1) {                     // its push: an arrowhead at the stroke's end
      const [ex, ey] = pts[pts.length - 1], ang = Math.atan2(-b.dir[1], b.dir[0]);
      g.strokeStyle = 'rgba(134,239,172,.9)'; g.lineWidth = 2;
      g.beginPath();
      g.moveTo(ex - 10 * Math.cos(ang - 0.5), ey - 10 * Math.sin(ang - 0.5)); g.lineTo(ex, ey);
      g.lineTo(ex - 10 * Math.cos(ang + 0.5), ey - 10 * Math.sin(ang + 0.5)); g.stroke();
    }
    const [lx, ly] = pts[0];
    g.fillStyle = '#bbf7d0'; g.font = '10px Segoe UI';
    g.fillText(`🌬 ${b.strength}${b.push ? ' +' + b.push + ' m/s' : ''}${b.left_min == null ? '' : ' · ' + Math.round(b.left_min) + ' min'}`, lx + 6, ly - 6);
    g.restore();
  }
}

// sounding pockets (pockets.py): other soundings eased into the run's over a radius
function pocketList() { return (S.setup.sounding_pockets = S.setup.sounding_pockets || []); }

function fillPocketList(filter) {
  const sel = $('pkList');
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = '';
  sel.add(new Option('The sounding loaded above (with its changes)', '__current__'));
  const f = (filter || '').toLowerCase();
  let group = null, og = null, n = 0;
  for (const it of S.soundingFiles) {
    if (f && !(it.name.toLowerCase().includes(f) || it.group.toLowerCase().includes(f))) continue;
    if (it.group !== group) { group = it.group; og = document.createElement('optgroup'); og.label = group; sel.appendChild(og); }
    og.appendChild(new Option(it.name, it.path));
    if (++n > 1500) break;
  }
  sel.value = [...sel.options].some(o => o.value === cur) ? cur : '__current__';
}

async function placePocket(x, y) {
  const sel = $('pkList'), v = sel.value || '__current__';
  let spec, title;
  if (v === '__current__') {
    if (!S.setup.sounding) { alert('Load a sounding first.'); return; }
    spec = JSON.parse(JSON.stringify(S.setup.sounding));
    title = (S.snd && S.snd.title) || 'sounding';
  } else {
    spec = { file: v };
    title = sel.options[sel.selectedIndex].text;
  }
  pocketList().push({ x_km: +x.toFixed(2), y_km: +y.toFixed(2), radius_km: Math.max(10, +$('pkRadius').value || 60),
    sounding: spec, title });
  await pushPockets();
}

async function pushPockets() {
  if (runActive()) {
    try { await api('/api/run/pockets', { pockets: pocketList() }); }
    catch (e) { alert('Could not change the sounding pockets: ' + e.message); }
  }
  renderPockets(); map.redraw();
}

function renderPockets() {
  const el = $('pocketList');
  if (!el) return;
  el.innerHTML = pocketList().map((p, i) => `<div class="item"><div>${esc(p.title || 'Sounding')} <span class="meta">at ` +
    `${Math.round(p.x_km)}, ${Math.round(p.y_km)} km, ${p.radius_km} km radius</span></div>` +
    `<button data-pocket="${i}" title="Remove this pocket">✕</button></div>`).join('');
}

function drawPockets(g, m) {
  const list = (S.run && S.run.settings && S.run.settings.sounding_pockets) || S.setup.sounding_pockets || [];
  for (const p of list) {
    const [cx, cy] = m.toScreen(p.x_km, p.y_km), r = p.radius_km * m.scale;
    g.save();
    g.fillStyle = 'rgba(56,189,248,0.07)';
    g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.fill();
    g.strokeStyle = 'rgba(56,189,248,0.75)'; g.lineWidth = 1.5; g.setLineDash([6, 5]);
    g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.stroke();
    g.setLineDash([]); g.strokeStyle = 'rgba(56,189,248,0.9)';
    g.beginPath(); g.arc(cx, cy, 0.35 * r, 0, 2 * Math.PI); g.stroke();
    g.font = 'bold 11px Segoe UI'; g.fillStyle = '#e0f2fe'; g.strokeStyle = '#000'; g.lineWidth = 3;
    const label = (p.title || 'Sounding').slice(0, 40);
    g.strokeText(label, cx + 5, cy - 5); g.fillText(label, cx + 5, cy - 5);
    g.fillStyle = 'rgba(56,189,248,0.95)'; g.fillRect(cx - 3, cy - 3, 6, 6);
    g.restore();
  }
}

// the storm firing area (sim._start_box): for the next run, and for the running one at once
async function setFireArea(box) {
  S.setup.fire_area = box;
  if (runActive()) {
    try { await api('/api/run/fire_area', { box }); } catch (e) { alert('Could not change the firing area: ' + e.message); }
  }
  showFireNote(); map.redraw();
}

function showFireNote() {
  const fa = S.setup.fire_area;
  $('fireNote').textContent = fa ? `New storms fire only inside the orange area (${Math.round(Math.abs(fa[2] - fa[0]) / 1000)} x ` +
    `${Math.round(Math.abs(fa[3] - fa[1]) / 1000)} km).` : 'No firing area: storms can fire anywhere.';
  $('synDomainNote').textContent = fa ? `Storm domain: ${Math.round(Math.abs(fa[2] - fa[0]) / 1000)} x ` +
    `${Math.round(Math.abs(fa[3] - fa[1]) / 1000)} km (orange box). New storms form only inside it.` : 'No storm domain: storms form anywhere the weather allows.';
}

function onHover(x, y) {
  if (S.tool === 'front') Fronts.hover(x, y);
  let txt = `x ${x.toFixed(1)}  y ${y.toFixed(1)} km`;
  if (map.proj) { const [lat, lon] = map.inv(x, y); txt += `\n${lat.toFixed(3)}°, ${lon.toFixed(3)}°`; }
  const v = valueAt(x, y);
  if (v) txt += `\n${v}`;
  $('readout').textContent = txt;
}

function valueAt(x, y) {
  if (S.ppiInfo) {
    const m = S.ppiInfo.meta, dx = x - m.x / 1000, dy = y - m.y / 1000;
    const r = Math.hypot(dx, dy) / Math.cos(m.elev * Math.PI / 180);
    const gi = Math.floor((r - m.first / 1000) / (m.gate / 1000) + 0.5);
    let az = Math.atan2(dx, dy) * 57.29578 + (m.conv || 0); if (az < 0) az += 360;
    const ri = Math.floor(az / (360 / m.nrad)) % m.nrad;
    if (gi < 0 || gi >= m.ngate) return null;
    const c = S.ppiInfo.codes[ri * m.ngate + gi];
    return `${m.icao} ${S.product}: ${c ? ((c - m.offset) / m.scale).toFixed(1) : 'no echo'}   az ${az.toFixed(1)}° rng ${r.toFixed(1)} km`;
  }
  if (S.rasterInfo) {
    // the nests come after their parents (finer cells, drawn on top): the last one under the cursor is the finest
    for (const p of [...S.rasterInfo.patches].reverse()) {
      if (x < p.x0 || x >= p.x1 || y < p.y0 || y >= p.y1) continue;
      const i = Math.floor((x - p.x0) / (p.x1 - p.x0) * p.nx), j = Math.floor((y - p.y0) / (p.y1 - p.y0) * p.ny);
      const c = p.codes[j * p.nx + i];
      const units = S.rasterInfo.header.codec[2];
      return c ? `${((c - S.rasterInfo.offset) / S.rasterInfo.scale).toFixed(S.product === 'vort' ? 4 : 1)} ${units}` : 'no data';
    }
  }
  return null;
}

// a Doppler on Wheels parked at (x, y) km: scanning now in a run (else the next run's), its spot into GR2Analyst's list
async function deployDow(x, y) {
  const [lat, lon] = map.inv(x, y);
  const icao = $('dowId').value;
  const r = { icao, kind: 'dow', lat: +lat.toFixed(5), lon: +lon.toFixed(5), gate: +$('dowGate').value,
    dealias: $('radarDealias').checked, floor: +$('radarFloor').value, noise: $('radarNoise').checked,
    clear_air: Math.max(0, Math.min(3, +$('radarClearAir').value || 0)), export: true, x: x * 1000, y: y * 1000 };
  if (runActive()) await api('/api/run/radar', r);
  S.setup.radars = S.setup.radars.filter(q => q.icao !== icao).concat([r]);
  renderLists(); fillRadarSelect();
  S.radar = icao;
  map.redraw();
  if (!$('dowGr2').checked) return;
  const hint = $('toolhint');
  hint.textContent = `${icao}: waiting for the Windows permission prompt (GR2Analyst's site list)...`;
  hint.classList.remove('hidden');
  try {
    const d = await getJSON('/api/gr2/dow', { icao, lat: r.lat, lon: r.lon });
    hint.textContent = d.written
      ? `${icao} is in GR2Analyst's list at ${r.lat.toFixed(3)}, ${r.lon.toFixed(3)}` + (d.gr2_running ? ': restart GR2Analyst to see it there' : '')
      : `${icao}: GR2Analyst's site list was not changed (permission declined?)`;
  } catch (e) { hint.textContent = `${icao}: GR2Analyst's site list: ` + e.message; }
  setTimeout(() => { if (S.tool === 'pan') hint.classList.add('hidden'); }, 12000);
}

// ------------------------------------------------------------------ lists / log
// the Radar tab's era: a 1990s WSR-88D scans VCP 11 or 21 without SAILS (TDWRs and international radars have none)
function radarEraUI() {
  const wsr = $('radarKind').value === '1', legacy = wsr && $('radarEra').value === 'legacy';
  $('radarEra').disabled = !wsr;
  const vcps = legacy ? [[11, '11 (severe, 5 min)'], [21, '21 (6 min)']] : [[212, '212'], [12, '12'], [215, '215'], [35, '35']];
  const sel = $('radarVcp'), was = +sel.value;
  sel.innerHTML = vcps.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  if (vcps.some(([v]) => v === was)) sel.value = was;
  $('radarSails').disabled = legacy;
}

function renderLists() {
  const run = runActive() ? S.run : null;
  const radars = run ? run.radars : S.setup.radars;
  const every = r => { const m = r.volume_min ?? 2.5; return m > 0 ? ` · every ${m < 1 ? Math.round(m * 60) + ' s' : m + ' min'}` : ''; };
  setHTML('radarList', radars.map(r => `<div class="item"><div><b>${r.icao}</b> <span class="meta">` +
    (r.kind === 'dow' ? `DOW, X band, ${r.gate || 75} m gates at ${(+r.lat).toFixed(3)}, ${(+r.lon).toFixed(3)}`
      : `${r.kind === 'legacy' ? '1990s, ' : ''}VCP ${r.vcp}${r.sails && r.kind !== 'legacy' ? ' SAILS×' + r.sails : ''}${every(r)}`) +
    `${r.dealias === false ? ' · aliased' : ''}` +
    `${r.noise === false ? ' · clean' : ''}` +
    `${r.volumes !== undefined ? ' · ' + r.volumes + ' volumes' : ''}</span></div>` +
    `<button data-radar="${r.icao}">${r.kind === 'dow' ? 'Pick up' : 'Remove'}</button></div>`).join('') || '<div class="hint">No radars yet.</div>');
  const starts = run ? (run.starts || []).filter(s => s.why !== 'tower' && s.why !== 'thermal' && s.why !== 'latch') : S.setup.storms;   // not the satellites
  const zones = run ? (run.zones || []) : S.setup.zones;
  setHTML('stormList',
    starts.map((s, i) => `<div class="item"><div>Storm ${s.id || i + 1} <span class="meta">${s.why || s.kind} at ${(s.x / 1000).toFixed(0)}, ` +
      `${(s.y / 1000).toFixed(0)} km${s.t0 !== undefined ? ', +' + fmtDur(s.t0) : ''}` +
      `${s.waiting ? ' · waiting for GPU memory' : ''}</span></div>` +
      (run ? '' : `<button data-storm="${i}">Remove</button>`) + '</div>').join('') +
    zones.map((z, i) => `<div class="item"><div>Zone ${z.id || i + 1} <span class="meta">${z.rate}/h, ` +
      `${((z.x1 - z.x0) / 1000).toFixed(0)}×${((z.y1 - z.y0) / 1000).toFixed(0)} km</span></div>` +
      `<button data-zone="${run ? z.id : i}">Remove</button></div>`).join('') +
    // a run's patches (not a fixed domain's): one in the wrong place can be deleted with its storms
    (run && !run.fixed_cells ? (run.patches || []).map(p => `<div class="item"><div>Patch ${p.id} <span class="meta">` +
      `${p.nx}×${p.ny} cells, ${((p.x1 - p.x0) / 1000).toFixed(0)}×${((p.y1 - p.y0) / 1000).toFixed(0)} km` +
      `${p.held < 0 ? ' · locked' : p.held > 0 ? ` · held ${Math.ceil(p.held / 60)} min` : ''}</span></div>` +
      (p.held ? `<button data-release="${p.id}" title="Follow its storms again now">Follow</button>` : '') +
      `<button data-patch="${p.id}">Delete</button></div>`).join('') : '') +
    // refinement nests: one on the wrong storm can be deleted; that storm gets no automatic nest again.  The
    // tornado zoom's own nests are listed as one row: deleting it removes the whole zoom
    (run ? (run.nests || []).filter(p => !p.pinned).map(p => `<div class="item"><div>Nest ${p.id} <span class="meta">${Math.round(p.dx)} m` +
      `${p.level > 1 ? ' inner' : ''}, ${((p.x1 - p.x0) / 1000).toFixed(0)} km` +
      `${p.track === 'eye' ? ' on the eye' : p.track !== null && p.track !== undefined ? (p.level > 1 ? ' in nest ' : ' on storm ') + p.track : ''}` +
      `${p.hand ? ' · by hand' : ''}</span></div>` +
      `<button data-nest="${p.id}">Delete</button></div>`).join('') : '') +
    (run && run.tornado ? `<div class="item"><div>Tornado zoom <span class="meta">${run.tornado.dx >= 10 ? Math.round(run.tornado.dx) : run.tornado.dx.toFixed(1)} m, ` +
      `${(+run.tornado.size_km).toFixed(1)} km box at ${(run.tornado.x / 1000).toFixed(0)}, ${(run.tornado.y / 1000).toFixed(0)} km` +
      `${run.tornado.waiting ? ' · waiting for GPU memory' : ''}</span></div>` +
      `<button data-tornado="1">Delete</button></div>` : ''));
  // nudger cells: the scheduled ones (the setup's, or the run's), then those this run has sent
  const plans = run ? (run.nudger_plans || []) : (S.setup.nudgers || []);
  const side = a => !+a ? 'into the updraft' : `${Math.abs(a)} km ${a > 0 ? 'ahead of' : 'behind'} it`;
  const sent = S.run && !S.detached ? (S.run.nudgers || []) : [];
  setHTML('nudgerList',
    plans.map((n, i) => `<div class="item"><div>Nudger at +${n.at_min} min <span class="meta">meets the strongest ` +
      `storm ${n.lead_min ?? 20} min later, ${side(n.aim_km)} (${n.motion || 'mean'})${n.sent ? ' · sent' : ''}</span></div>` +
      (n.sent ? '' : `<button data-ndplan="${run ? n.id : i}">Remove</button>`) + '</div>').join('') +
    sent.map(n => `<div class="item"><div>Nudger #${n.id} <span class="meta">at storm ${n.target}, sent +${fmtDur(n.sent)}, ` +
      `meets +${fmtDur(n.meet)} · ${n.status}` + (n.closest != null ? ` · closest ${(n.closest / 1000).toFixed(1)} km at ` +
      `+${fmtDur(n.closest_t)}` : '') + '</span></div></div>').join(''));
  Fronts.render();
  showFireNote();
  renderBrushes();
  renderPockets();
}

function setHTML(id, html) {
  const el = $(id);
  if (el._last !== html) { el.innerHTML = html; el._last = html; }
}

function fillRadarSelect() {
  const sel = $('radarSel');
  const radars = (S.run && !S.detached ? S.run.radars : S.setup.radars).map(r => r.icao);
  // the last radar picked, if this run has it: a radar of an earlier run would select nothing
  const cur = radars.includes(S.radar) ? S.radar : radars[0];
  if ([...sel.options].map(o => o.value).join() !== radars.join()) {
    sel.innerHTML = '';
    for (const r of radars) sel.add(new Option(r, r));
  }
  if (cur) sel.value = cur;
  S.radar = sel.value || null;
}

function renderLog(events) {
  const el = $('log');
  const html = events.slice().reverse().map(e => `<div class="ev-${esc(e.kind)}">+${fmtDur(e.t)}  ${esc(e.kind)}: ${esc(e.text)}</div>`).join('');
  if (el._last !== html) { el.innerHTML = html; el._last = html; }
}

// ------------------------------------------------------------------ bindings
// light (default) or dark: the header's theme button, remembered in this browser
// light or dark: the header's ☾ / ☀ choice (remembered in this browser), else the device's own dark mode, followed
// live (a phone switching at sunset, the Android app)
function applyTheme(dark, remember = true) {
  if (dark) document.documentElement.setAttribute('data-theme', 'dark');
  else document.documentElement.removeAttribute('data-theme');
  const b = $('themeToggle');
  if (b) { b.textContent = dark ? '\u2600' : '\u263e'; b.title = dark ? 'Light mode' : 'Dark mode'; }
  if (remember) try { localStorage.setItem('arht-theme', dark ? 'dark' : 'light'); } catch (e) { /* private window */ }
  if (typeof map !== 'undefined' && map && map.redraw) map.redraw();
}

function followDeviceTheme() {
  const mq = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)');
  if (!mq || !mq.addEventListener) return;
  mq.addEventListener('change', e => {
    let chosen = null;
    try { chosen = localStorage.getItem('arht-theme'); } catch (err) { /* private window */ }
    if (!chosen) applyTheme(e.matches, false);
  });
}

// ------------------------------------------------------------------ direction dials
// Every input marked data-dial (a compass direction, degrees from north, clockwise) shows as a small round dial
// with an arrow to its angle; the input stays, hidden, holding the value the rest of the page reads and sets.
// Drag or click the dial, scroll on it or use the arrow keys (the input's step); a direction that may be left empty
// (a placeholder) is cleared with a double-click.  An input whose max is under 180 is an axis (a ridge's crest):
// its dial draws a line through the centre and takes the angle modulo 180
const SVGNS = 'http://www.w3.org/2000/svg';
function dialize(input) {
  if (input._dial || !document.createElementNS) return;
  const lo = input.min !== '' ? +input.min : 0, hi = input.max !== '' ? +input.max : 359;
  const step = +input.step || 1, axis = hi < 180, span = axis ? 180 : 360;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('viewBox', '-16 -16 32 32'); svg.setAttribute('class', 'dial');
  svg.setAttribute('tabindex', '0'); svg.setAttribute('role', 'slider');
  svg.setAttribute('aria-valuemin', lo); svg.setAttribute('aria-valuemax', hi);
  svg.innerHTML = '<circle class="dial-face" r="14.5"/>' +
    [0, 90, 180, 270].map(a => `<line class="dial-tick${a ? '' : ' n'}" x1="0" y1="-14.5" x2="0" y2="${a ? -11.5 : -10.5}" transform="rotate(${a})"/>`).join('') +
    '<g class="dial-hand">' + (axis ? '<line x1="0" y1="10" x2="0" y2="-10"/><path d="M0 -12.5 L-3.4 -6.5 L3.4 -6.5Z"/><path d="M0 12.5 L-3.4 6.5 L3.4 6.5Z"/>'
      : '<line x1="0" y1="5" x2="0" y2="-8"/><path d="M0 -12.5 L-4 -6 L4 -6Z"/>') + '</g><circle class="dial-hub" r="2"/>';
  const val = document.createElement('span'); val.className = 'dial-val';
  const wrap = document.createElement('span'); wrap.className = 'dial-wrap';
  input.parentNode.insertBefore(wrap, input);
  wrap.append(svg, val, input);
  input.classList.add('dial-src');
  const proto = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(input), 'value');
  const hand = svg.querySelector('.dial-hand');
  const render = () => {
    const raw = proto.get.call(input), has = raw !== '' && isFinite(+raw);
    if (has) hand.setAttribute('transform', `rotate(${+raw})`);
    svg.classList.toggle('empty', !has);
    svg.setAttribute('aria-valuenow', has ? raw : '');
    val.textContent = has ? `${+raw}°` : (input.placeholder || '–');
  };
  // the page sets these inputs in many places (a setup, a boundary picked): the dial follows every one
  Object.defineProperty(input, 'value', { configurable: true, get: () => proto.get.call(input),
    set: v => { proto.set.call(input, v); render(); } });
  const fire = type => input.dispatchEvent(new Event(type, { bubbles: true }));
  let dragged = false;
  // a drag says 'input' as it goes and 'change' once, when let go (what the page sends the run on)
  const put = (deg, drag = false) => {
    let a = ((Math.round(deg / step) * step) % span + span) % span;
    a = Math.min(hi, Math.max(lo, a));
    if (String(a) === proto.get.call(input)) return;
    input.value = a;
    fire('input');
    if (drag) dragged = true; else fire('change');
  };
  const cur = () => { const r = proto.get.call(input); return r !== '' && isFinite(+r) ? +r : lo; };
  const fromPointer = e => {
    const r = svg.getBoundingClientRect();
    put(Math.atan2(e.clientX - (r.left + r.width / 2), -(e.clientY - (r.top + r.height / 2))) * 180 / Math.PI, true);
  };
  svg.addEventListener('pointerdown', e => {
    if (input.disabled) return;
    e.preventDefault(); svg.focus(); svg.setPointerCapture(e.pointerId); fromPointer(e);
    const move = ev => fromPointer(ev);
    const up = () => {
      svg.removeEventListener('pointermove', move); svg.removeEventListener('pointerup', up);
      if (dragged) { dragged = false; fire('change'); }
    };
    svg.addEventListener('pointermove', move); svg.addEventListener('pointerup', up);
  });
  svg.addEventListener('wheel', e => { if (input.disabled) return; e.preventDefault(); put(cur() + (e.deltaY < 0 ? step : -step)); },
    { passive: false });
  svg.addEventListener('keydown', e => {
    const d = { ArrowUp: step, ArrowRight: step, ArrowDown: -step, ArrowLeft: -step, PageUp: 45, PageDown: -45 }[e.key];
    if (d !== undefined && !input.disabled) { e.preventDefault(); put(cur() + d); }
  });
  svg.addEventListener('dblclick', () => {
    if (!input.placeholder || input.disabled) return;
    input.value = '';
    fire('input'); fire('change');
  });
  const label = input.closest('label');
  if (label) svg.setAttribute('aria-label', label.textContent.trim());
  input._dial = render;
  render();
}

function bindUI() {
  document.querySelectorAll('input[data-dial]').forEach(dialize);
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark', false);
  followDeviceTheme();
  $('themeToggle').onclick = () => applyTheme(document.documentElement.getAttribute('data-theme') !== 'dark');
  $('libScan').onclick = () => libraryCall('/api/library/scan', $('libScan').textContent.startsWith('Stop') ? { stop: true } : {});
  $('libRefresh').onclick = () => libraryCall('/api/library/refresh', {});
  $('libAdd').onclick = async () => {
    const path = $('libPath').value.trim();
    if (!path) return;
    await libraryCall('/api/library/folder', { path });
    $('libPath').value = '';
  };
  $('libBrowse').onclick = async () => {
    const d = await getJSON('/api/library/browse', {});         // the system's folder dialog
    if (d.path) { $('libPath').value = d.path; $('libAdd').onclick(); }
  };
  $('libFolders').addEventListener('click', e => {
    const b = e.target.closest('button[data-libremove]');
    if (b) libraryCall('/api/library/folder', { path: b.dataset.libremove, remove: true });
  });
  $('libOpenSnd').onchange = async e => { await importFiles('sounding', [...e.target.files]); e.target.value = ''; };
  $('libOpenPal').onchange = async e => { await importFiles('palette', [...e.target.files]); e.target.value = ''; };
  $('sndOpen').onchange = async e => {
    const got = await importFiles('sounding', [...e.target.files]);
    e.target.value = '';
    if (got.length) { $('sndFilter').value = ''; fillSoundingList(''); $('sndList').value = got[0].path; await loadSounding({ file: got[0].path }); }
  };
  $('palOpen').onchange = async e => {
    const got = await importFiles('palette', [...e.target.files]);
    e.target.value = '';
    const fit = got.find(g => [...$('palette').options].some(o => o.value === g.path));
    if (fit) { $('palette').value = fit.path; onPaletteChange(); }
  };
  for (const id of ['olOn', 'olTowers', 'olMergers', 'olRate', 'olArea', 'olStart', 'olEnd', 'olPush', 'olRadius', 'olTexture']) $(id).onchange = onAutoChange;
  document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
    document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + b.dataset.tab));
  });
  $('sndSource').onchange = () => {
    const v = $('sndSource').value;
    $('sndLibrary').classList.toggle('hidden', v !== 'library');
    $('sndPaste').classList.toggle('hidden', v !== 'paste');
    $('sndWK').classList.toggle('hidden', v !== 'wk');
  };
  SndEdit.init();
  Presets.init();
  Trop.init();
  Init.init();
  Metar.init();
  Vol.init();
  $('saveSetup').onclick = () => Presets.save(false);
  $('resetSetup').onclick = resetSetup;
  makeCollapsible();
  $('setupSummary').addEventListener('click', e => {
    const a = e.target.closest('[data-go]');
    if (a) document.querySelector(`.tabs button[data-tab="${a.dataset.go}"]`).click();
  });
  $('showPresets').onclick = () => document.querySelector('.tabs button[data-tab="files"]').click();
  $('sndEdit').onclick = () => SndEdit.open();
  SkewTLabView.init();
  $('sndSkewtLab').onclick = () => SkewTLabView.open();
  $('skewt').ondblclick = () => SndEdit.open();
  $('sndFilter').oninput = () => fillSoundingList($('sndFilter').value);
  $('sndList').onchange = () => loadSounding({ file: $('sndList').value });
  $('sndParse').onclick = () => loadSounding({ text: $('sndText').value });
  $('wkApply').onclick = () => loadSounding({ analytic: { theta_sfc: +$('wkTh').value, qv0: +$('wkQv').value,
    shear: +$('wkShear').value, hodograph: $('wkHodo').value } });
  $('persist').oninput = () => { $('persistVal').textContent = (+$('persist').value).toFixed(2); };
  $('optSteady').addEventListener('change', showHeatHint);
  $('heatHours').addEventListener('input', showHeatHint);
  $('heatHours').onchange = $('heatFlux').onchange =
  $('mixOn').onchange = $('mixDepth').onchange = $('mixHeat').onchange = $('windScale').onchange =
    $('iceCap').onchange = $('lljSpeed').onchange = $('lljHeight').onchange =
    $('moistDtd').onchange = $('moistDepth').onchange = $('capCin').onchange = $('capBase').onchange =
    $('midRh').onchange = $('midBottom').onchange = $('midTop').onchange =
    $('emlOn').onchange = $('emlBase').onchange = $('emlTop').onchange = $('emlLapse').onchange =
    $('emlInv').onchange = $('emlRh').onchange =
    $('aloftSpeed').onchange = $('aloftBase').onchange = () => loadSounding(S.setup.sounding);
  // the Atmosphere tab's own sub-tabs: Sounding / Advanced
  document.querySelectorAll('.subtabs button').forEach(b => b.onclick = () => {
    b.parentElement.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('#tab-atmos .sub').forEach(s => s.classList.toggle('on', s.id === 'sub-' + b.dataset.sub));
  });
  $('pickCenter').onclick = () => setTool('center');
  $('toolStorm').onclick = () => setTool('storm');
  $('toolZone').onclick = () => setTool('zone');
  $('toolFire').onclick = () => setTool('fire');
  $('toolVolume').onclick = () => setTool('volume');
  $('toolTornado').onclick = () => setTool('tornado');
  $('toolMove').onclick = () => setTool('move');
  $('tornadoView').onclick = () => Vol.openTornado();
  $('tornadoRemove').onclick = async () => {
    Vol.closeTornado();
    if (runActive()) { try { await api('/api/run/tornado/remove', {}); } catch (e) { alert(e.message); } }
  };
  $('toolBrush').onclick = () => { map.brushKm = +$('brSize').value; setTool('brush'); };
  $('toolColdBrush').onclick = () => { map.brushKm = coldBrushForm().size_km; setTool('coldbrush'); };
  $('cpSize').onchange = () => { if (S.tool === 'coldbrush') map.brushKm = coldBrushForm().size_km; };
  $('toolInflowBrush').onclick = () => { map.brushKm = inflowBrushForm().size_km; setTool('inflowbrush'); };
  $('ibSize').onchange = () => { if (S.tool === 'inflowbrush') map.brushKm = inflowBrushForm().size_km; };
  $('ibClear').onclick = async () => {
    if (runActive()) { try { await api('/api/run/inflow/clear', {}); } catch (e) { alert(e.message); } }
  };
  $('cpClear').onclick = async () => {
    if (runActive()) { try { await api('/api/run/coldpool/clear', {}); } catch (e) { alert(e.message); } }
  };
  $('brSize').onchange = () => { map.brushKm = +$('brSize').value; };
  $('brClear').onclick = () => { S.setup.wind_brushes = []; pushBrushes(); };
  $('toolPocket').onclick = () => setTool('pocket');
  $('pkFilter').oninput = () => fillPocketList($('pkFilter').value);
  $('pkClear').onclick = () => { S.setup.sounding_pockets = []; pushPockets(); };
  $('pocketList').addEventListener('click', e => {
    const b = e.target.closest('button[data-pocket]');
    if (b) { pocketList().splice(+b.dataset.pocket, 1); pushPockets(); }
  });
  $('brushList').addEventListener('click', e => {
    const b = e.target.closest('button[data-brush]');
    if (b) { brushList().splice(+b.dataset.brush, 1); pushBrushes(); }
  });
  $('fireClear').onclick = () => setFireArea(null);
  $('synDomainTool').onclick = () => setTool('fire');
  $('synDomainClear').onclick = () => setFireArea(null);
  $('ndSend').onclick = async () => {
    if (!runActive()) { alert('Nudgers go at the storms of a running run: start one, or schedule a nudger in the setup.'); return; }
    if ($('ndTarget').value === 'click') { setTool('nudger'); return; }
    await api('/api/run/nudger', { ...nudgerForm(), target: 'strongest' });
  };
  $('ndPlan').onclick = async () => {
    const n = { ...nudgerForm(), at_min: Math.max(0, +$('ndAt').value || 0) };
    if (runActive()) await api('/api/run/nudger/plan', n);
    else { S.setup.nudgers.push(n); renderLists(); }
  };
  $('toolRadar').onclick = () => setTool('radar');
  $('toolDow').onclick = () => setTool('dow');
  // the phone remote (remote.py): its switch, PINs and addresses
  const rmShow = d => { $('rmOn').checked = !!d.on; $('rmWatch').value = d.watch_pin; $('rmControl').value = d.control_pin;
    $('rmUrl').textContent = (d.viewer_urls || []).join('  or  ') || "http://<this PC's address>:8830/";
    $('rmLite').textContent = (d.urls || [])[0] || '/remote';
    $('rmApk').textContent = ((d.viewer_urls || [])[0] || "http://<this PC's address>:8830/").replace(/\/$/, '') + '/app/OARHT.apk'; };
  const rmSave = async extra => {
    try { rmShow(await getJSON('/api/remote/config', Object.assign({ on: $('rmOn').checked, watch_pin: $('rmWatch').value,
      control_pin: $('rmControl').value }, extra || {}))); } catch (e) { alert('Phone remote: ' + e.message); }
  };
  fetch('/api/remote/config').then(r => r.json()).then(rmShow).catch(() => {});
  $('rmOn').onchange = () => rmSave();
  $('rmWatch').onchange = $('rmControl').onchange = () => rmSave();
  $('rmNew').onclick = () => rmSave({ new_pins: true });
  $('toolLoop').onclick = () => LoopMaker.open(S.detached ? null : (S.run && S.run.run_id));
  $('toolSurvey').onclick = () => Survey.open(S.detached ? null : (S.run && S.run.run_id));
  $('lat0').onchange = $('lon0').onchange = async () => { readSetupFromForm(); if (!runActive()) await recenterSetup(); };
  $('domainMode').onchange = $('domainSize').oninput = $('domainMax').oninput = $('grid').onchange = showDomain;
  $('domainSizeY').oninput = $('domainShape').onchange = showDomain;
  $('toolDomShape').onclick = () => { S.shapeDraft = []; setTool('domshape'); };
  $('refineRatio').onchange = () => $('refineRow').classList.toggle('hidden', !(+$('refineRatio').value));
  $('tornadoDetail').onchange = changeZoomDetail;       // a running zoom switches in place
  $('tornadoCore').onchange = $('tornadoCoreKm').onchange = async () => {   // the running zoom's vortex core
    const tz = S.run && S.run.tornado;
    if (!runActive() || !tz) return;
    const a = coreAsk();
    try { await api('/api/run/tornado/core', { on: a.core, dx: a.core_dx, km: a.core_km }); }
    catch (e) { alert('Vortex core: ' + e.message); }
  };
  $('terrainKind').onchange = showTerrain;
  $('newRun').onclick = async () => {
    readSetupFromForm();
    delete S.setup.recentred_from;
    if (!runActive() || confirm('Stop the current run and start a new one?')) {
      try { await recentreOnStorms(); } catch (e) { console.warn('recentre', e); }
    } else return;
    const s = S.setup;
    if (!(s.storms || []).length && !(s.zones || []).length && !(s.boundaries || []).length && !s.auto_storms.on &&
        !(s.synoptic && s.synoptic.on)) {
      // the viewer only computes the air around storms: an empty run shows nothing
      if (confirm('This run has no cells, initiation zones, fronts or auto outbreak yet, so the map would stay empty.\n\n' +
                  'Start one storm at the map center? (Cancel starts the run empty; you can place storms later.)')) {
        s.storms = [{ x: 0, y: 0, kind: $('stormKind').value, motion: $('stormMotion').value,
                      strength: +$('stormStrength').value, radius: +$('stormRadius').value * 1000 }];
        renderLists();
      }
    }
    if (s.domain.mode === 'fixed' && (s.storms || []).length > 1) {
      // the first storm places the domain; one too far from it for both to fit does not start
      const xs = s.storms.map(q => q.x / 1000), ys = s.storms.map(q => q.y / 1000);
      const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      if (span > s.domain.size_km - 60 && !confirm(`These storms are up to ${span.toFixed(0)} km apart, too far for ` +
          `the fixed ${s.domain.size_km} km domain to hold them all: the ones that do not fit will not start.\n\nStart anyway?`)) return;
    }
    $('newRun').disabled = true;
    try {
      S.run = null; S.frames = []; S.lastFrameCount = -1; S.live = true; S.mapKey = ''; S.detached = false;
      map.setRaster(null); map.setPPI(null);
      await api('/api/run/new', { settings: S.setup, start: true });
      setStatus('building', 'Building… (the first run compiles GPU kernels, ~1 min)');
    } catch (e) { alert('Could not start: ' + e.message); }
    $('newRun').disabled = false;
  };
  $('btnPause').onclick = async () => {
    if (!S.run) return;
    await api(S.run.status === 'paused' ? '/api/run/resume' : '/api/run/pause', {});
  };
  $('btnStop').onclick = async () => { if (S.run && confirm('Stop this run? (frames and Level II files are kept)')) await api('/api/run/stop', {}); };
  $('speed').onchange = async () => { if (S.run) await api('/api/run/speed', { limit: +$('speed').value }); };
  // slim hooks are the radar's picture only: a run takes the change at once
  $('optHookSlim').onchange = $('hookSlimStrength').onchange = $('hookSlimStyle').onchange = $('hookSlimLen').onchange = async () => {
    if (runActive()) { try { await api('/api/run/hook_slim', hookSlimFromForm()); } catch (e) { console.warn(e); } }
  };
  $('gridMotion').onchange = showGridMotion;
  $('gridApply').onclick = async () => {
    if (!runActive()) return;
    try { await api('/api/run/grid', { motion: gridMotionFromForm(), follow_min: +$('gridFollowMin').value }); }
    catch (e) { alert('Could not change the grid motion: ' + e.message); }
  };
  $('lsApply').onclick = async () => {
    if (!runActive()) return;
    try { await api('/api/run/large_scale', ascentFromForm()); }
    catch (e) { alert('Could not change the ascent: ' + e.message); }
  };
  $('lsStop').onclick = async () => {
    if (!runActive()) return;
    try {
      await api('/api/run/large_scale', { stop: true });
      const a = S.run.large_scale;           // the form follows, so a later "Use for this run" keeps it stopped
      if (a) $('lsEnd').value = Math.ceil(S.run.t / 60 + 10 * (a.on ?? 1));
    } catch (e) { alert('Could not stop the ascent: ' + e.message); }
  };
  $('product').onchange = () => { S.product = $('product').value; fillPaletteSelect(); markProduct(); showFrame(); };
  $('radarSel').onchange = () => { S.radar = $('radarSel').value; showFrame(); };
  $('palette').onchange = onPaletteChange;
  // Smooth (Settings tab): on unless turned off in this browser
  try { $('smooth').checked = localStorage.getItem('map.smooth') !== '0'; } catch (e) { /* private window */ }
  $('smooth').onchange = () => {
    try { localStorage.setItem('map.smooth', $('smooth').checked ? '1' : '0'); } catch (e) { /* private window */ }
    if (map.ppi) { map.ppi.smooth = $('smooth').checked; map._ppiCache = null; map.redraw(); }
    else showFrame();                     // grid products: smooth or cells are built when drawn
  };
  $('palRemove').onclick = removePalette;
  $('showPatches').onchange = () => map.redraw();
  $('showCounties').onchange = () => { map.showCounties = $('showCounties').checked; map.redraw(); };
  {
    let b = 'plain';
    try { b = localStorage.getItem('arht.basemap') || 'plain'; } catch (e) { /* private window */ }
    if (![...$('basemap').options].some(o => o.value === b)) b = 'plain';
    $('basemap').value = b; map.setBase(b);
    $('basemap').onchange = () => {
      map.setBase($('basemap').value);
      try { localStorage.setItem('arht.basemap', $('basemap').value); } catch (e) { /* private window */ }
      if (window.volBaseChanged) window.volBaseChanged($('basemap').value);
    };
  }
  $('showTorTracks').onchange = () => map.redraw();
  $('showCycTrack').onchange = () => map.redraw();
  $('showWarnings').onchange = () => map.redraw();
  $('showLightning').onchange = () => { if ($('showLightning').checked) fetchLightning(); else map.redraw(); };
  $('showLightningAll').onchange = () => map.redraw();
  setInterval(fetchLightning, 4000);
  setInterval(() => { if ($('showLightning').checked && lightningFlashing()) map.redraw(); }, 250);       // the flashes fading out
  for (const [id, kind] of REP_SWITCH) {              // the Reports menu: which chasers' reports show
    $(id).checked = REP_ON[kind];
    $(id).onchange = () => {
      REP_ON[kind] = $(id).checked;
      try { localStorage.setItem('arht.repKinds', JSON.stringify(REP_ON)); } catch (e) { /* private window */ }
      map.redraw();
    };
  }  $('showCells').onchange = () => map.redraw();
  $('warnColors').onchange = e => {
    const k = e.target.dataset.warn;
    if (k) saveWarnColors({ colors: { ...S.warnColors, [k]: e.target.value } });
  };
  $('warnColorsReset').onclick = () => saveWarnColors({ reset: true });
  // a TDWR's velocities come folded (its Nyquist is ~20 m/s): dealiasing off by default for one
  // the world radars into GR2Analyst's own site list (gr2sites.py): one Windows permission prompt
  const gr2Note = d => { $('gr2SitesNote').textContent = !d.found ? 'GR2Analyst was not found on this PC.'
    : d.missing ? `${d.missing} of ${d.world} world radars are not in GR2Analyst's site list yet.`
    : `All ${d.world} world radars are in GR2Analyst's site list (restart GR2Analyst if it was open).`; };
  getJSON('/api/gr2/sites', {}).then(gr2Note).catch(() => {});
  $('gr2Sites').onclick = async () => {
    $('gr2SitesNote').textContent = 'Waiting for the Windows permission prompt...';
    try { gr2Note(await getJSON('/api/gr2/sites', { install: true })); }
    catch (e) { $('gr2SitesNote').textContent = 'Could not add them: ' + e.message; }
  };
  $('radarKind').onchange = () => { $('radarDealias').checked = $('radarKind').value !== '3'; radarEraUI(); map.redraw(); };
  $('radarEra').onchange = radarEraUI;
  radarEraUI();
  $('rpSlider').oninput = () => { S.live = false; $('rpLive').classList.remove('on'); S.frameIdx = +$('rpSlider').value; showFrame(); };
  $('rpPrev').onclick = () => step(-1);
  $('rpNext').onclick = () => step(1);
  $('rpLive').onclick = () => { S.live = true; $('rpLive').classList.add('on'); S.frameIdx = S.frames.length - 1; $('rpSlider').value = S.frameIdx; showFrame(); };
  $('rpPlay').onclick = togglePlay;
  for (const id of ['rpLoop', 'rpSpeed']) {             // remembered in this browser
    try { const v = localStorage.getItem('oarht.' + id); if (v !== null && [...$(id).options].some(o => o.value === v)) $(id).value = v; }
    catch (e) { /* private window */ }
    $(id).onchange = () => { try { localStorage.setItem('oarht.' + id, $(id).value); } catch (e) { /* private window */ } $(id).blur(); };
  }
  document.addEventListener('keydown', e => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.code === 'ArrowLeft') step(-1);
    if (e.code === 'ArrowRight') step(1);
    if (e.code === 'Escape') setTool('pan');
    if ((e.code === 'Enter' || e.code === 'NumpadEnter') && S.tool === 'front') Fronts.finish();
    if ((e.code === 'Enter' || e.code === 'NumpadEnter') && S.tool === 'domshape') finishDomainShape();
  });
  document.body.addEventListener('click', async e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.radar) {
      const icao = b.dataset.radar;
      if (runActive()) await api('/api/run/radar/remove', { icao });
      S.setup.radars = S.setup.radars.filter(r => r.icao !== icao);       // the next run's too
      renderLists(); fillRadarSelect();
    } else if (b.dataset.storm !== undefined) {
      S.setup.storms.splice(+b.dataset.storm, 1); renderLists(); map.redraw();
    } else if (b.dataset.ndplan !== undefined) {
      if (runActive()) await api('/api/run/nudger/remove', { id: +b.dataset.ndplan });
      else { S.setup.nudgers.splice(+b.dataset.ndplan, 1); renderLists(); }
    } else if (b.dataset.nest !== undefined) {
      if (runActive() && confirm(`Delete nest ${b.dataset.nest}? Its storm keeps running on the coarser grid ` +
                                 'and gets no automatic nest again in this run.'))
        await api('/api/run/nest/remove', { id: +b.dataset.nest });
    } else if (b.dataset.tornado !== undefined) {
      Vol.closeTornado();
      if (runActive()) await api('/api/run/tornado/remove', {});
    } else if (b.dataset.patch !== undefined) {
      if (runActive() && confirm(`Delete patch ${b.dataset.patch} and the storms in it?`))
        await api('/api/run/patch/remove', { id: +b.dataset.patch });
    } else if (b.dataset.release !== undefined) {
      if (runActive()) await api('/api/run/patch/release', { id: +b.dataset.release });
    } else if (b.dataset.zone !== undefined) {
      if (runActive()) await api('/api/run/zone/remove', { id: +b.dataset.zone });
      else { S.setup.zones.splice(+b.dataset.zone, 1); renderLists(); map.redraw(); }
    }
  });
  fillPaletteSelect();
}

function step(d) {
  if (!S.frames.length) return;
  S.live = false; $('rpLive').classList.remove('on');
  const i = S.frameIdx < 0 ? S.frames.length - 1 : S.frameIdx;
  S.frameIdx = Math.max(0, Math.min(S.frames.length - 1, i + d));
  $('rpSlider').value = S.frameIdx;
  showFrame();
}

// Loop playback (GR2Analyst-style): the newest Loop frames (all with 0) over and over, Speed ms each, holding the
// newest frame a moment before starting over; frames that arrive while it plays join the loop.
function loopRange() {
  const end = S.frames.length - 1, n = +$('rpLoop').value || 0;
  return [n > 0 ? Math.max(0, end - n + 1) : 0, end];
}

function togglePlay() {
  S.playing = !S.playing;
  $('rpPlay').textContent = S.playing ? '❚❚' : '▶';
  if (S.playing) {
    S.live = false; $('rpLive').classList.remove('on');
    const [first] = loopRange();
    if (S.frameIdx < first || S.frameIdx >= S.frames.length - 1) S.frameIdx = first - 1;   // from the loop's start
    const tick = async () => {
      if (!S.playing || !S.frames.length) return;
      const [a, b] = loopRange(), ms = +$('rpSpeed').value || 250;
      S.frameIdx = S.frameIdx < a || S.frameIdx >= b ? a : S.frameIdx + 1;
      $('rpSlider').value = S.frameIdx;
      await showFrame();
      setTimeout(tick, S.frameIdx >= b ? Math.max(1000, 4 * ms) : ms);     // the newest frame holds
    };
    tick();
  }
}

boot();

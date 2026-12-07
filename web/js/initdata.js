'use strict';
// Real data on the map (initdata.py): the GFS or ERA5, worked out at its own 0.25° and drawn the way the run's map
// products are -- smooth filled contours (map.js GridGL's B-spline), isolines with highs and lows, wind barbs
// (forecast.js) -- in place of the run's products while "Show real data on the map" is on (the Weather tab).

const Init = (() => {
  const dam = v => (v / 10).toFixed(0);
  const hpa = v => v.toFixed(0);
  const LINES = { color: 'rgba(255,255,255,.95)', casing: 'rgba(10,12,18,.85)' };
  // isobars every 4 hPa with the highs and lows (each the extreme within 500 km); heights every so many m, labelled in dam
  const MSLP = { product: 'mslp', every: 4, ...LINES, fmt: hpa, centers: 500 };
  const MSLP_THIN = { product: 'mslp', every: 4, color: 'rgba(255,255,255,.75)', casing: 'rgba(10,12,18,.6)', fmt: hpa };
  const Z = (p, every) => ({ product: `z${p}`, every, ...LINES, fmt: dam });
  const W = p => [`u${p}`, `v${p}`];

  // the maps: [group, [[key, label, entry]]]; an entry is what is shaded (base) on which colour table (pal), the lines
  // over it (contour) and the wind barbs (barbs: true for the 10 m wind), as forecast.js COMPOSE has them
  const MENU = [
    ['Surface', [
      ['mslp_wind', 'MSLP (hPa) and 10 m wind (mph)', { base: 'wspd10', pal: 'mph', barbs: true, contour: MSLP }],
      ['t2m', '2 m temperature (°F), MSLP, 10 m wind', { base: 't2m', pal: 't2m', barbs: true, contour: MSLP_THIN }],
      ['td2m', '2 m dewpoint (°F), 10 m wind', { base: 'td2m', pal: 'td2m', barbs: true }],
      ['rh2m', '2 m relative humidity (%), 10 m wind', { base: 'rh2m', pal: 'rh', barbs: true }],
      ['pwat', 'Precipitable water (in), MSLP', { base: 'pwat', pal: 'pwat', contour: MSLP_THIN }],
    ]],
    ['Severe weather', [
      ['sbcape', 'CAPE: surface-based (J/kg), 10 m wind', { base: 'sbcape', pal: 'cape', barbs: true }],
      ['mlcape', 'CAPE: mixed-layer (J/kg), 10 m wind', { base: 'mlcape', pal: 'cape', barbs: true }],
      ['mlcin', 'CIN: mixed-layer (J/kg)', { base: 'mlcin', pal: 'cin' }],
      ['srh1', '0–1 km storm-relative helicity (m²/s²)', { base: 'srh1', pal: 'srh' }],
      ['srh3', '0–3 km storm-relative helicity (m²/s²)', { base: 'srh3', pal: 'srh' }],
      ['shear6', '0–6 km bulk shear (kt)', { base: 'shear6', pal: 'shear' }],
      ['stp', 'Significant tornado parameter', { base: 'stp', pal: 'stp' }],
      ['scp', 'Supercell composite parameter', { base: 'scp', pal: 'scp' }],
    ]],
    ['Upper air', [
      ['t850', '850 hPa temperature (°C), heights, wind', { base: 't850', pal: 't850', barbs: W(850), contour: Z(850, 30) }],
      ['w850', '850 hPa wind (kt) and heights', { base: 'wspd850', pal: 'kt850', barbs: W(850), contour: Z(850, 30) }],
      ['h500', '500 hPa heights (dam) and wind (kt)', { base: 'wspd500', pal: 'kt', barbs: W(500), contour: Z(500, 60) }],
      ['h250', '250 hPa jet (kt) and heights', { base: 'wspd250', pal: 'kt', barbs: W(250), contour: Z(250, 120) }],
    ]],
  ];
  const ENTRY = {}, LABEL = {};
  for (const [, items] of MENU) {
    for (const [key, label, e] of items) {
      ENTRY[key] = e; LABEL[key] = label;
      Forecast.COMPOSE['init:' + key] = { base: e.base, contour: e.contour, barbs: e.barbs };
    }
  }

  const STORE = 'oarht.initdata';
  const st = { on: false, busy: null, again: false, playing: false, shown: null, poll: null, dated: false };
  const pad = (n, w = 2) => String(n).padStart(w, '0');
  const gfs = () => $('idSource').value === 'gfs';
  const lastHour = () => (gfs() ? 120 : 72);

  // the form's hour: source, base time (the GFS run, or ERA5's first hour), hour (no map needed: the page's start
  // shows it before the setup, and so the map centre, has loaded)
  const form = () => ({ source: $('idSource').value, base: `${$('idDate').value}T${pad(+$('idCycle').value)}:00:00Z`,
                        fh: +$('idHour').value });
  // the request: the form's hour round the map's centre
  function query() {
    const [lat0, lon0] = mapCentre();
    return { ...form(), lat0, lon0 };
  }
  const validOf = q => new Date(Date.parse(q.base) + q.fh * 3600e3);
  const when = d => `${d.toLocaleDateString('en-US', { weekday: 'short', timeZone: 'UTC' })} ` +
    `${d.toISOString().slice(0, 10)} ${d.toISOString().slice(11, 13)}Z`;
  const hourText = q => (q.source === 'gfs' ? `F${pad(q.fh, 3)}` : `+${q.fh} h`);

  function cycles() {
    const sel = $('idCycle'), keep = sel.value;
    const hours = gfs() ? [0, 6, 12, 18] : Array.from({ length: 24 }, (_, h) => h);
    sel.innerHTML = '';
    for (const h of hours) sel.add(new Option(`${pad(h)}Z`, String(h)));
    sel.value = hours.includes(+keep) ? keep : String(hours[0]);
    $('idDateLab').textContent = gfs() ? 'Run date (UTC)' : 'Date (UTC)';
    $('idCycleLab').textContent = gfs() ? 'Cycle (UTC)' : 'First hour (UTC)';
    $('idHourLab').textContent = gfs() ? 'Forecast hour' : 'Hours after';
    $('idDate').min = gfs() ? '2021-01-01' : '1940-01-01';
    $('idHour').max = lastHour();
    if (+$('idHour').value > lastHour()) $('idHour').value = lastHour();
    $('idLatest').classList.toggle('hidden', !gfs());
  }

  function showHour() {
    const q = form();
    $('idHourVal').textContent = `${hourText(q)} · valid ${when(validOf(q))}`;
  }

  function store() {
    try {
      localStorage.setItem(STORE, JSON.stringify({ source: $('idSource').value, date: $('idDate').value,
        cycle: $('idCycle').value, hour: $('idHour').value, product: $('idProduct').value }));
    } catch (e) { /* private mode */ }
  }

  // ------------------------------------------------------------ the map
  async function fetchPacked(q, name) {
    return (await api('/api/initdata', { ...q, product: name })).arrayBuffer();
  }

  // the download's progress while a request waits (progress), and which hours are ready (the next few come in the
  // background after each)
  async function pollStatus(q, progress) {
    try {
      const s = await getJSON(`/api/initdata/status?source=${q.source}&base=${encodeURIComponent(q.base)}` +
        `&lat0=${q.lat0}&lon0=${q.lon0}`);
      if (progress && s.progress) $('idStatus').textContent = `${s.progress[1]} (${Math.round(100 * s.progress[0])} %)…`;
      const r = s.ready || [];
      $('idReady').textContent = !r.length ? '' :
        `Ready: ${r.length > 8 ? `${r.length} hours` : r.map(h => hourText({ ...q, fh: h })).join(', ')}`;
    } catch (e) { /* the server is busy */ }
  }

  // draws the form's hour; while one is being drawn, the form's latest once that is done.  The promise settles when
  // the map shows the form as it is (the loop waits on it)
  function render() {
    if (!st.on) return Promise.resolve();
    if (st.busy) { st.again = true; return st.busy; }
    st.busy = (async () => {
      try {
        do { st.again = false; await renderOnce(); } while (st.again && st.on);
      } finally { st.busy = null; }
    })();
    return st.busy;
  }

  async function renderOnce() {
    const q = query(), key = $('idProduct').value, e = ENTRY[key];
    const frame = { t: JSON.stringify(q), ms: 0 };                      // forecast.js's cache key for this hour
    clearInterval(st.poll);
    st.poll = setInterval(() => pollStatus(q, true), 1000);
    if (!(st.shown && st.shown.frame.t === frame.t)) $('idStatus').textContent = 'Getting the data…';
    try {
      const buf = await fetchPacked(q, e.base);
      const pal = Colors.DEFAULT_PALETTES[e.pal];
      const info = packedToRaster(buf, pal, 0, e.pal);
      await Forecast.load('init:' + key, frame, async name => unpack(await fetchPacked(q, name)));
      if (!st.on) return;
      st.shown = { q, key, frame, dx: (info.patches[0].x1 - info.patches[0].x0) / info.patches[0].nx };
      map.setPPI(null); S.ppiInfo = null;
      S.rasterInfo = info;
      map.setRaster({ patches: info.patches, smooth: true, gl: info.gl });
      drawLegend(pal, e.pal);
      $('idStatus').textContent = `${q.source === 'gfs' ? `GFS ${q.base.slice(0, 10)} ${q.base.slice(11, 13)}Z run, ${hourText(q)}` : 'ERA5'}, ` +
        `valid ${when(validOf(q))}: ${LABEL[key]}.`;
    } catch (err) {
      $('idStatus').textContent = 'Could not get the data: ' + err.message;
    } finally {
      clearInterval(st.poll);
      setTimeout(() => { if (st.on && !st.busy) pollStatus(q, false); }, 1500);
    }
    map.redraw();
  }

  async function setOn(on) {
    st.on = on;
    $('idOn').checked = on;
    if (on) {
      if (!st.dated && gfs()) await latest();       // the first time: the newest run (drawn), not one not out yet
      if (!st.dated) render();
      return;
    }
    st.playing = false; $('idPlay').textContent = '▶ Loop';
    st.shown = null;
    clearInterval(st.poll);
    map.setRaster(null); S.rasterInfo = null; Forecast.clear();
    showFrame();
    map.redraw();
  }

  function step(d) {
    let h = +$('idHour').value + d;
    if (h > lastHour()) h = 0;
    if (h < 0) h = lastHour();
    $('idHour').value = h;
    return changed();
  }

  async function togglePlay() {
    st.playing = !st.playing;
    $('idPlay').textContent = st.playing ? '■ Stop' : '▶ Loop';
    if (st.playing && !st.on) setOn(true);
    while (st.playing && st.on) {
      const t0 = Date.now();
      await step(1);
      await new Promise(r => setTimeout(r, Math.max(0, 600 - (Date.now() - t0))));
    }
  }

  function changed() {
    st.dated = true;
    showHour();
    store();
    return render();
  }

  async function latest() {
    $('idStatus').textContent = 'Finding the newest GFS run…';
    try {
      const d = await getJSON('/api/initdata/latest');
      $('idDate').value = d.cycle.slice(0, 10);
      $('idCycle').value = String(+d.cycle.slice(11, 13));
      $('idHour').value = 0;
      $('idStatus').textContent = `Newest GFS run: ${d.cycle.slice(0, 10)} ${d.cycle.slice(11, 13)}Z.`;
      await changed();
    } catch (e) { $('idStatus').textContent = 'Could not reach NOAA’s archive: ' + e.message; }
  }

  // ------------------------------------------------------------ hooks
  // drawFrame's: true while the real data owns the map
  function showing() { return st.on; }
  // the forecast.js entry drawFrame's overlay draws (lines, highs and lows, barbs)
  function composeKey() { return st.shown ? 'init:' + st.shown.key : null; }

  // the title block, top left like a model graphic's: source, map, run / valid time, grid
  function draw(g, m) {
    if (!st.on || !st.shown) return;
    const { q, key } = st.shown;
    const src = q.source === 'gfs' ? 'GFS 0.25°' : 'ERA5 0.25°';
    const top = q.source === 'gfs' ? `Init ${when(new Date(q.base))}  ·  ${hourText(q)}` : 'ECMWF reanalysis';
    const lines = [[`${src}  ·  ${LABEL[key]}`, 'bold 13px Segoe UI', '#fff'],
      [`${top}  ·  Valid ${when(validOf(q))}`, '12px Segoe UI', '#cfd8e6']];
    g.font = lines[0][1];
    const w = Math.max(...lines.map(([t, f]) => { g.font = f; return g.measureText(t).width; })) + 20;
    g.fillStyle = 'rgba(12,16,24,.82)'; g.strokeStyle = 'rgba(255,255,255,.14)'; g.lineWidth = 1;
    g.beginPath(); g.roundRect ? g.roundRect(12, 12, w, 46, 6) : g.rect(12, 12, w, 46); g.fill(); g.stroke();
    lines.forEach(([t, f, c], k) => { g.font = f; g.fillStyle = c; g.fillText(t, 22, 31 + k * 18); });
  }

  function init() {
    const sel = $('idProduct');
    for (const [group, items] of MENU) {
      const og = document.createElement('optgroup'); og.label = group;
      for (const [key, label] of items) og.appendChild(new Option(label, key));
      sel.appendChild(og);
    }
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(STORE) || '{}'); } catch (e) { saved = {}; }
    $('idSource').value = saved.source === 'era5' ? 'era5' : 'gfs';
    cycles();
    const start = (S.setup && S.setup.start_time) || new Date().toISOString();
    $('idDate').value = saved.date || (gfs() ? new Date().toISOString() : start).slice(0, 10);
    st.dated = !!saved.date;
    if (saved.cycle !== undefined) $('idCycle').value = saved.cycle;
    $('idHour').value = saved.hour || 0;
    if (saved.product && ENTRY[saved.product]) sel.value = saved.product;
    showHour();
    $('idOn').addEventListener('change', () => setOn($('idOn').checked));
    $('idSource').addEventListener('change', () => { cycles(); changed(); });
    for (const id of ['idDate', 'idCycle', 'idProduct']) $(id).addEventListener('change', changed);
    $('idHour').addEventListener('input', showHour);
    $('idHour').addEventListener('change', changed);
    $('idPrev').addEventListener('click', () => step(-1));
    $('idNext').addEventListener('click', () => step(1));
    $('idPlay').addEventListener('click', togglePlay);
    $('idLatest').addEventListener('click', latest);
  }

  return { init, showing, composeKey, draw, render };
})();

window.Init = Init;

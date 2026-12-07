const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const source = file => fs.readFileSync(path.join(root, file), 'utf8');

function hodograph() {
  const events = {};
  const canvas = {
    getContext: () => ({}), getBoundingClientRect: () => ({left: 0, top: 0, width: 400, height: 400}),
    addEventListener: (name, fn) => { events[name] = fn; }, setPointerCapture() {}, style: {},
  };
  const ctx = vm.createContext({console, window: {devicePixelRatio: 1}});
  vm.runInContext(source('web/skewt-lab/js/thermo.js'), ctx);
  vm.runInContext(source('web/skewt-lab/js/hodo.js'), ctx);
  const view = new ctx.HodoView(canvas);
  const levels = [0, 250, 500, 750, 1500, 4000].map(z => ({z, dir: 270, spd: 20 + z / 200}));
  view.prof = {levels, zsfc: 0, copyLevels: () => levels.map(l => ({...l}))};
  view.layout();
  view.draw = () => view.layout();
  view.hooks.onEdit = () => view.draw();
  view.pick = () => 1;
  const pointer = (u, v) => ({clientX: view.X(u), clientY: view.Y(v), pointerId: 1, preventDefault() {}});
  const down = () => events.pointerdown(pointer(...ctx.Thermo.uv(levels[1].dir, levels[1].spd)));
  const move = (u, v) => events.pointermove(pointer(u, v));
  return {view, levels, events, down, move, uv: l => ctx.Thermo.uv(l.dir, l.spd)};
}

test('the default wind brush bends nearby levels with decreasing influence', () => {
  const h = hodograph();
  const before = h.levels.map(h.uv);
  h.down(); h.move(before[1][0], before[1][1] + 10);
  const delta = h.levels.map((l, i) => h.uv(l)[1] - before[i][1]);
  assert.ok(Math.abs(delta[1] - 10) < 1e-10);
  assert.ok(delta[0] > delta[3] && delta[3] > 0, 'surrounding levels must follow with distance falloff');
  assert.ok(Math.abs(delta[4]) < 1e-10 && Math.abs(delta[5]) < 1e-10);
  const once = h.levels.map(h.uv);
  h.move(before[1][0], before[1][1] + 10);
  h.levels.forEach((l, i) => assert.ok(Math.abs(h.uv(l)[1] - once[i][1]) < 1e-10, 'dragging uses its original snapshot'));
});

test('turning the brush off still allows editing a single level', () => {
  const h = hodograph(); h.view.opts.brush = 0;
  const before = h.levels.map(h.uv);
  h.down(); h.move(before[1][0] + 6, before[1][1] + 10);
  h.levels.forEach((l, i) => {
    if (i !== 1) assert.deepEqual(h.uv(l), before[i]);
  });
});

test('hodograph autoscaling stays fixed until the drag ends', () => {
  const h = hodograph(); h.down();
  const transform = () => [h.view.ou, h.view.ov, h.view.half, h.view.ppk];
  const before = transform();
  h.move(100, 90);
  assert.deepEqual(transform(), before, 'rescaling mid-drag changes the wind under the pointer');
  h.events.pointerup();
  assert.notDeepEqual(transform(), before);
});

class Element {
  constructor() { this.options = []; this._value = ''; this.disabled = false; this.style = {}; }
  set innerHTML(v) { this.options = []; this._value = ''; }
  get innerHTML() { return ''; }
  add(option) { this.options.push(option); if (this.options.length === 1) this._value = option.value; }
  set value(v) { this._value = this.options.some(o => o.value === v) ? v : ''; }
  get value() { return this._value; }
  addEventListener() {}
}

function viewer() {
  const nodes = new Map();
  const get = id => { if (!nodes.has(id)) nodes.set(id, new Element()); return nodes.get(id); };
  const context = vm.createContext({
    console, TextDecoder, window: {}, fetch: async () => ({ok: true, json: async () => ({found: false})}),
    document: {getElementById: get, querySelectorAll: () => [], documentElement: {getAttribute() {}}, addEventListener() {}, body: {addEventListener() {}}},
    Option: function(text, value) { this.text = text; this.value = value; },
  });
  vm.runInContext(source('web/js/colors.js'), context);
  context.Colors = context.window.Colors;
  vm.runInContext(source('web/js/forecast.js'), context);
  vm.runInContext(source('web/js/app.js').replace(/\nboot\(\);\s*$/, '\n'), context);
  const S = vm.runInContext('S', context);
  S.palettes = [{name: 'Reflectivity', path: 'ref.pal', product: 'BR'},
    {name: 'Velocity', path: 'vel.pal', product: 'BV'}, {name: 'Any', path: 'any.pal'}];
  context.SkewTLabView = {bind() {}, init() {}};
  context.SndEdit = {init() {}};
  context.Fronts = {bind() {}};
  context.Syn = {bind() {}};
  context.Presets = {bind() {}, init() {}};
  context.Trop = {init() {}, apply() {}, read() { return {}; }, onPoll() {}, showingPreview() { return false; }, draw() {}};
  context.Metar = {init() {}, onPoll() {}, draw() {}, hit() { return null; }, card() {}};
  context.Vol = {init() {}, open() {}, drawBox() {}};
  context.Init = {init() {}, showing() { return false; }, composeKey() { return null; }, draw() {}, render() {}};
  context.applyTheme = () => {};
  context.setInterval = () => 0; context.clearInterval = () => {};   // the lightning poll
  context.getJSON = async () => ({found: false});
  // Bind the real product/palette handlers; unrelated controls use inert DOM nodes.
  // app.js's `let map` is a script binding, not a context property: assign it inside the context
  vm.runInContext('map = {setBase() {}, redraw() {}}', context);
  vm.runInContext('bindUI()', context);
  context.showFrame = () => {};
  const select = product => {
    get('product').options = [{value: product}]; get('product').value = product;
    get('product').onchange();
  };
  const choose = palette => { get('palette').value = palette; get('palette').onchange(); };
  select('REF');
  return {context, S, get, select, choose};
}

test('product switches restore the color table for each compatible family', () => {
  const v = viewer(); v.choose('ref.pal');
  v.select('VEL'); v.choose('vel.pal');
  v.select('REF'); assert.equal(v.get('palette').value, 'ref.pal');
  v.select('cref'); assert.equal(v.get('palette').value, 'ref.pal');
  v.select('thp'); assert.equal(v.get('palette').value, 'default');
  v.select('SRV'); assert.equal(v.get('palette').value, 'vel.pal');
  v.choose('default'); v.select('REF'); v.select('VEL');
  assert.equal(v.get('palette').value, 'default', 'an explicit default choice must also be remembered');
});

test('one km products use wind and velocity palettes with remembered velocity tables', () => {
  const v = viewer(); v.select('VEL'); v.choose('vel.pal');
  v.select('vel1km'); assert.equal(v.get('palette').value, 'vel.pal');
  assert.equal(v.context.Colors.PRODUCT_PALETTE.wspd1km, 'wspd');
  v.select('wspd1km'); assert.equal(v.get('palette').value, 'default');
  v.select('vel1km'); assert.equal(v.get('palette').value, 'vel.pal');
});

test('one km velocity requests the selected radar and clears unavailable old rasters', async () => {
  const v = viewer(); v.select('vel1km');
  v.S.frames = [{ms: 0, t: 0, radars: ['KWEST', 'KEAST']}]; v.S.radar = 'KEAST';
  let requested, raster = 'old';
  v.context.fetch = async url => { requested = url; return {ok: false, status: 404, json: async () => ({error: 'missing'})}; };
  v.context.testMap = {setPPI() {}, setRaster: value => { raster = value; }};
  vm.runInContext('map = testMap', v.context);
  await v.context.drawFrame();
  assert.equal(requested, '/api/frame?i=0&product=vel1km&icao=KEAST');
  assert.equal(raster, null);
  requested = null; v.S.radar = null; v.S.frames[0].radars = [];
  await v.context.drawFrame();
  assert.equal(requested, null, 'a frame without radars must not pick a radar from another frame');
});

test('the map menu holds only OARHT maps, each on its colour family', () => {
  const v = viewer(), P = v.context.Colors.PRODUCT_PALETTE;
  const menu = vm.runInContext('Forecast.MENU.flatMap(([, items]) => items.map(([k]) => k))', v.context);
  for (const k of ['t2m', 'qpf', 'simref_uhtrack', 'cref_uhtrack', 'simvel', 'sbcape', 'mslp_wind', 'uhtrack30'])
    assert.ok(!menu.includes(k), k + ' is gone');
  for (const k of menu) assert.ok(P[k], k + ' has a colour table');
  assert.equal(P.vel1km, 'vel', 'the radar velocity stays');
  assert.equal(vm.runInContext("Forecast.needs('cref').join()", v.context), 'cref', 'every map is the one product');
});

test('library refresh preserves the remembered table', () => {
  const v = viewer(); v.choose('ref.pal');
  vm.runInContext('fillPaletteSelect()', v.context);
  assert.equal(v.get('palette').value, 'ref.pal');
});

test('unavailable radar products clear the previous map cursor values', async () => {
  const v = viewer(); v.select('REF');
  v.S.frames = [{ms: 0, t: 0, radars: []}];
  v.S.rasterInfo = {header: {codec: [2, 66, 'dBZ']}, scale: 2, offset: 66,
    patches: [{x0: 0, y0: 0, x1: 1, y1: 1, nx: 1, ny: 1, codes: [100]}]};
  assert.equal(v.context.valueAt(.5, .5), '17.0 dBZ');
  v.context.testMap = {setPPI() {}, setRaster() {}};
  vm.runInContext('map = testMap', v.context);
  await v.context.drawFrame();
  assert.equal(v.context.valueAt(.5, .5), null);
});

test('opening a palette also remembers it across product switches', async () => {
  const v = viewer();
  v.context.importFiles = async () => [{path: 'ref.pal'}];
  await v.get('palOpen').onchange({target: {files: [], value: 'selected-file'}});
  v.select('VEL'); v.select('REF');
  assert.equal(v.get('palette').value, 'ref.pal');
});

test('untyped color tables use the correct units after changing product families', async () => {
  const v = viewer();
  v.context.fetch = async () => ({ok: true, json: async () => ({stops: [{v: 20, c: [1, 2, 3, 255]}]})});
  v.choose('any.pal');
  const ref = await v.context.paletteFor('REF');
  v.select('VEL'); v.choose('any.pal');
  const vel = await v.context.paletteFor('VEL');
  assert.equal(ref.stops[0].v, 20);
  assert.equal(vel.stops[0].v, 20 * 0.514444);
});

test('raster rendering preserves all RGBA bytes, including no-data transparency', async () => {
  const v = viewer(); v.select('cref');
  const codes = Uint8Array.from({length: 512}, (_, i) => i % 256);
  const header = {codec: [2, 66], patches: [{offset: 0, nx: 256, ny: 2, x0: 0, x1: 256000, y0: 0, y1: 2000}]};
  const bytes = new TextEncoder().encode(JSON.stringify(header));
  const buffer = new ArrayBuffer(4 + bytes.length + codes.length);
  new DataView(buffer).setUint32(0, bytes.length, true);
  new Uint8Array(buffer, 4, bytes.length).set(bytes);
  new Uint8Array(buffer, 4 + bytes.length).set(codes);
  v.context.fetch = async () => ({ok: true, arrayBuffer: async () => buffer});
  let rendered;
  v.context.document.createElement = () => ({getContext: () => ({
    createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
    putImageData: img => { rendered = img.data; },
  })});
  v.context.testMap = {setPPI() {}, setRaster() {}};
  vm.runInContext('map = testMap; drawLegend = () => {}', v.context);
  v.get('smooth').checked = false;     // the cell-by-cell renderer
  v.S.frames = [{ms: 0, t: 0}];
  await v.context.drawFrame();
  assert.ok(rendered, 'the real frame renderer must draw a raster');
  const lut = v.context.Colors.buildLUT(v.context.Colors.DEFAULT_PALETTES.dbz, 2, 66);
  codes.forEach((code, i) => {
    for (let channel = 0; channel < 4; channel++) assert.equal(rendered[i * 4 + channel], lut[code * 4 + channel]);
  });
});

test('warning colors come from the saved choices', () => {
  const v = viewer();
  vm.runInContext('map = {redraw() {}}', v.context);
  v.context.applyWarnColors({colors: {SPS: [1, 2, 3], SVR: [255, 255, 0], TOR: [0, 255, 128], TORR: [255, 0, 255],
    TORP: [160, 32, 240], TORE: [255, 255, 255]}});
  assert.equal(v.S.warnColors.TOR, '#00ff80');
  assert.equal(v.S.warnColors.SPS, '#010203');
  const strokes = [];
  const g = {save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fillText() {},
    stroke() { strokes.push(this.strokeStyle); }};
  const m = {toScreen: (x, y) => [x, y]};
  v.context.drawWarnings(g, m, [{active: true, kind: 'TOR', code: 'TORR', poly: [[0, 0], [1, 0], [1, 1]]},
    {active: true, kind: 'TOR', code: 'TORP', poly: [[0, 0], [1, 0], [1, 1]]},
    {active: true, kind: 'TOR', code: 'TORE', poly: [[0, 0], [1, 0], [1, 1]]},
    {active: true, kind: 'TOR', code: 'TOR', poly: [[0, 0], [1, 0], [1, 1]]}]);
  assert.deepEqual(strokes, ['#000', '#ff00ff', '#000', '#a020f0', '#000', '#ffffff', '#000', '#00ff80']);
});

function mapView(webgl2) {
  const canvas2d = () => ({getContext: kind => kind === '2d' ? {} : (webgl2 ? webgl2() : null)});
  const ctx = vm.createContext({console, window: {devicePixelRatio: 1}, requestAnimationFrame() {},
    ResizeObserver: class { observe() {} }, addEventListener() {},
    document: {createElement: () => canvas2d()}});
  ctx.window.addEventListener = () => {};
  vm.runInContext(source('web/js/map.js'), ctx);
  const el = {getContext: () => ({}), addEventListener() {}, clientWidth: 400, clientHeight: 300, style: {}};
  const view = vm.runInContext('(el) => new MapView(el)', ctx)(el);
  view.ppi = {meta: {nrad: 4, ngate: 4}, codes: new Uint8Array(16), lut: new Uint8Array(1024), smooth: false};
  let cpu = 0;
  view._drawPPICPU = () => { cpu++; };
  const g = {save() {}, restore() {}, setTransform() {}, drawImage() {}};
  return {ctx, view, g, cpuCalls: () => cpu};
}

test('radar view falls back to the JavaScript renderer without WebGL 2', () => {
  const m = mapView(null);
  m.view._drawPPI(m.g, 1);
  m.view._drawPPI(m.g, 1);
  assert.equal(m.cpuCalls(), 2);
  assert.equal(m.view._ppiGL, null, 'WebGL 2 is tried once, not on every redraw');
});

test('a lost WebGL context hands the radar view to the JavaScript renderer for good', () => {
  const m = mapView(null);
  let draws = 0;
  m.view._ppiGL = {lost: false, draw() { draws++; this.lost = true; return null; }};
  m.view._drawPPI(m.g, 1);
  m.view._drawPPI(m.g, 1);
  assert.equal(draws, 1);
  assert.equal(m.cpuCalls(), 2);
});

test('the GPU radar view is composited at device pixels without a second JavaScript pass', () => {
  const m = mapView(null);
  const drawn = [];
  m.g.drawImage = (...a) => drawn.push(a);
  const cv = {};
  m.view._ppiGL = {lost: false, draw: () => cv};
  m.view._drawPPI(m.g, 2);
  assert.equal(m.cpuCalls(), 0);
  assert.deepEqual(drawn, [[cv, 0, 0]]);
});

function tropics(run) {
  const els = {};
  const el = id => els[id] || (els[id] = {id, value: '', checked: true, innerHTML: '', options: [], style: {},
    classList: {add() {}, remove() {}, toggle() {}}, addEventListener() {}, add(o) { this.options.push(o); },
    parentElement: {clientWidth: 1000}});
  const calls = [];
  const g = new Proxy({}, {get: (t, k) => k in t ? t[k] : (...a) => calls.push([k, ...a]),
                           set: (t, k, v) => { t[k] = v; return true; }});
  g.measureText = () => ({width: 50});
  const ctx = vm.createContext({console, window: {}, Math, Infinity,
    $: el, S: {setup: {cyclones: [{x: 100000, y: 50000, vmax_kt: 30, rmw_km: 90, r0_km: 500}]}, run, detached: false,
               frames: [], frameIdx: -1, live: false},
    runActive: () => !!(run && run.status === 'running'),
    map: {toScreen: (x, y) => [x, -y], redraw() { calls.push(['redraw']); }, scale: 1}});
  ctx.S.run = run;
  vm.runInContext(source('web/js/tropics.js'), ctx);
  return {ctx, el, g, calls};
}

const finished = {status: 'stopped', cyclones: [{id: 1, x: 0, y: 0, active: true, cat: 'TS', vmax_kt: 40, pmin: 1000,
  rmw_km: 60, motion: [0, 0], pushes: 0, track: [[60, 0, 0, 1000, 40]]}]};

test('a finished run still on the map does not hide the planned surface lows', () => {
  const {ctx, el, g, calls} = tropics(finished);
  ctx.window.Trop.render();
  assert.match(el('lowList').innerHTML, /Low 1/);
  assert.match(el('lowList').innerHTML, /data-lowremove="0"/);
  assert.doesNotMatch(el('lowList').innerHTML, /Cyclone 1/);
  ctx.window.Trop.draw(g, ctx.map);
  const ls = calls.filter(c => c[0] === 'fillText' && c[1] === 'L').map(c => c[2]);
  assert.deepEqual(ls.sort((a, b) => a - b), [0, 100], 'the replayed cyclone and the planned low are both drawn');
  const hitPlanned = ctx.window.Trop.hit(100, 50);
  assert.equal(hitPlanned.live, false);
  assert.equal(hitPlanned.c.i, 0);
});

test('a running run lists its cyclones without planned-low removal', () => {
  const {ctx, el} = tropics({...finished, status: 'running'});
  ctx.window.Trop.render();
  assert.match(el('lowList').innerHTML, /Cyclone 1/);
  assert.doesNotMatch(el('lowList').innerHTML, /data-lowremove|Low 1/);
});

test('removing a planned low from the list drops it from the next run', () => {
  const {ctx, el} = tropics(finished);
  const listeners = {};
  el('lowList').addEventListener = (k, fn) => { listeners.list = fn; };
  el('cycCard').addEventListener = () => {};
  for (const id of ['frameEvery']) el(id).options = [];
  ctx.setTool = () => {}; ctx.api = async () => {};
  try { ctx.window.Trop.init(); } catch (e) { /* unrelated controls need the real page */ }
  assert.ok(listeners.list, 'list click handler bound');
  listeners.list({target: {closest: s => s === 'button[data-lowremove]' ? {dataset: {lowremove: '0'}} : null}});
  assert.deepEqual(ctx.S.setup.cyclones, []);
  assert.match(el('lowList').innerHTML, /No surface lows planned/);
});

test('the hurricane speed estimate uses the measured fixed and per-cell step cost', () => {
  const {ctx, el} = tropics(null);
  ctx.S.defaults = {cell_bytes: 600, cpu: false, settings: {hurricane: {}},
    grids: {'3km': {label: '3 km', dx: 3000, nz: 45, dt: 18}},
    speed: {fixed_s: 0.045, per_cell_s: 45e-9, samples: 4}};
  el('grid').value = '3km'; el('hurGrid').options = [{}]; el('hurGrid').value = '3km';
  el('hurDomain').value = '900'; el('hurDomainY').value = '900'; el('hurShape').options = [];
  ctx.window.Trop.apply({});
  const cells = 304 * 304 * 45, step = 0.045 + 45e-9 * cells;
  assert.match(el('hurDomainInfo').textContent, new RegExp(`roughly ${Math.round(18 / step)}× real time while it organises`));
  assert.match(el('hurDomainInfo').textContent, /from runs on this computer/);
  ctx.S.defaults.cpu = true; ctx.S.defaults.speed.samples = 0;
  ctx.window.Trop.apply({});
  assert.doesNotMatch(el('hurDomainInfo').textContent, /real time/, 'no guess on the CPU backend before a timed run');
});

test('loop playback covers the newest frames, or all of them', () => {
  const { context, S, get } = viewer();
  const loop = get('rpLoop');
  for (const v of ['10', '20', '0']) loop.add({ value: v });
  S.frames = Array.from({ length: 50 }, (_, i) => ({ i }));
  loop.value = '20';
  assert.deepEqual([...vm.runInContext('loopRange()', context)], [30, 49]);
  loop.value = '0';
  assert.deepEqual([...vm.runInContext('loopRange()', context)], [0, 49]);
  S.frames = S.frames.slice(0, 5);
  loop.value = '20';
  assert.deepEqual([...vm.runInContext('loopRange()', context)], [0, 4]);
});

test('a changed page offers a reload on any device; changed server code offers a restart on this PC only', async () => {
  const v = viewer(), doc = v.context.document, notes = [];
  let note = null, html = '';
  const getOld = doc.getElementById;
  doc.getElementById = id => id === 'updateNote' ? note
    : (id === 'updateNow' || id === 'updateLater') && note ? note[id] : getOld(id);
  doc.createElement = () => ({dataset: {}, style: {}, updateNow: {}, updateLater: {},
    set innerHTML(s) { html = s; }, remove() { note = null; }});
  doc.body.appendChild = d => { note = d; notes.push(html); };
  let u = {changed: false, code: 'c1', page: 'p1', busy: false, supervised: true, restart: false};
  v.context.fetch = async () => ({ok: true, json: async () => u});
  await v.context.checkUpdate(true);
  assert.equal(note, null, 'nothing changed since this page loaded');
  u = {...u, page: 'p2'};
  await v.context.checkUpdate(false);
  assert.match(notes.at(-1), /page was updated.*Reload/, 'the page files changed: reload');
  note.updateLater.onclick();
  await v.context.checkUpdate(false);
  assert.equal(note, null, 'Later holds while nothing else changes');
  u = {...u, page: 'p3'};
  await v.context.checkUpdate(false);
  assert.ok(note, 'a newer page change shows again');
  u = {...u, changed: true, code: 'c2', busy: true, restart: false};
  await v.context.checkUpdate(false);
  assert.match(notes.at(-1), /page was updated/, 'another device never gets the restart note');
  u = {...u, restart: true};
  await v.context.checkUpdate(false);
  assert.match(notes.at(-1), /OARHT was updated.*Restart on it now.*ends the run/, 'this PC: restart, the run would end');
});

test('the velocity maps treat no echo as no data, not as -64 m/s smoothed into their edges', () => {
  const v = viewer();
  const header = {codec: [2, 128], patches: [{offset: 0, nx: 2, ny: 2, x0: 0, x1: 2000, y0: 0, y1: 2000}]};
  const bytes = new TextEncoder().encode(JSON.stringify(header));
  const buffer = new ArrayBuffer(4 + bytes.length + 4);
  new DataView(buffer).setUint32(0, bytes.length, true);
  new Uint8Array(buffer, 4, bytes.length).set(bytes);
  new Uint8Array(buffer, 4 + bytes.length).set([0, 140, 150, 0]);
  const pal = {units: 'm/s', stops: [{v: -64, c: [255, 0, 255, 255]}, {v: 64, c: [255, 255, 255, 255]}]};
  for (const [k, low] of [['mrmsvel', false], ['ref1km', true], ['cref', true]]) {
    v.select(k);
    assert.equal(v.context.packedToRaster(buffer, pal, 0).gl.zeroLow, low, k);
  }
});

test('a no-data map cuts its edge on the round B-spline: a lone cell drops out, a block keeps a rounded edge', () => {
  const ctx = vm.createContext({console, document: {createElement: () => {
    const cv = {getContext: () => ({createImageData: (w, h) => (cv.img = {data: new Uint8ClampedArray(w * h * 4)}),
                                    putImageData() {}})};
    return cv;
  }}, window: {}});
  vm.runInContext(source('web/js/forecast.js') + '\nthis.Forecast = Forecast;', ctx);
  const lut = new Uint8Array(256 * 4).fill(255);
  const lit = (codes, n) => {
    const cv = ctx.Forecast.filledCanvas(codes, n, n, lut, 2, 128, 0, false);
    let k = 0; for (let i = 3; i < cv.img.data.length; i += 4) if (cv.img.data[i]) k++;
    return {k, cv};
  };
  const lone = new Uint8Array(36); lone[2 * 6 + 2] = 140;
  assert.equal(lit(lone, 6).k, 0, 'a lone cell is no square of pixels');
  const block = new Uint8Array(64);
  for (let j = 2; j < 6; j++) for (let i = 2; i < 6; i++) block[j * 8 + i] = 140;
  const {k, cv} = lit(block, 8), W = cv.width, up = W / 8, a = cv.img.data;
  assert.ok(k > 0, 'a block shows');
  const at = (x, y) => a[(y * W + x) * 4 + 3];
  const mid = Math.round(4 * up);
  assert.ok(at(mid, mid), 'its middle');
  assert.ok(!at(Math.round(2 * up), Math.round(2 * up)), 'its corner cell is rounded off, not a square');
});

test('a no-data map has no seams near its edge: the value runs on smoothly, pixel to pixel', () => {
  const ctx = vm.createContext({console, document: {createElement: () => {
    const cv = {getContext: () => ({createImageData: (w, h) => (cv.img = {data: new Uint8ClampedArray(w * h * 4)}),
                                    putImageData() {}})};
    return cv;
  }}, window: {}});
  vm.runInContext(source('web/js/forecast.js') + '\nthis.Forecast = Forecast;', ctx);
  const lut = new Uint8Array(256 * 4);
  for (let k = 0; k < 256; k++) { lut[k * 4] = k; lut[k * 4 + 3] = 255; }     // red = the code
  const n = 10, codes = new Uint8Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) if (i + j < 12) codes[j * n + i] = 60 + 15 * i;   // a ramp, cut diagonally
  const cv = ctx.Forecast.filledCanvas(codes, n, n, lut, 2, 128, 0, false), W = cv.width, a = cv.img.data;
  let worst = 0;
  for (let y = 0; y < cv.height; y++) for (let x = 1; x < W; x++) {
    const p = (y * W + x) * 4, q = p - 4;
    if (a[p + 3] && a[q + 3]) worst = Math.max(worst, Math.abs(a[p] - a[q]));
  }
  assert.ok(worst <= 3, `a jump of ${worst} codes between neighbouring pixels`);
});

test('the Outputs tab: maps off leave the run product list and the menu; composite reflectivity always stays', async () => {
  const v = viewer();
  const posted = [];
  v.context.fetch = async (url, opt) => { posted.push([url, opt && JSON.parse(opt.body)]); return {ok: true, json: async () => ({})}; };
  vm.runInContext("S.run = {status: 'running'}; S.setup = {}", v.context);
  await v.context.setOutputs(['uhtrack', 'cref', 'wspd']);
  const s = v.S.setup;
  assert.deepEqual([...s.outputs_off].sort(), ['uhtrack', 'wspd'], 'composite reflectivity cannot be turned off');
  assert.ok(!s.map_outputs.includes('uhtrack') && !s.map_outputs.includes('wspd'));
  assert.ok(s.map_outputs.includes('ref1km'));
  assert.ok(s.map_outputs.includes('mrmsref') && s.map_outputs.includes('vel1km'), 'the radar-network maps are on the menu');
  const [url, body] = posted.at(-1);
  assert.match(url, /\/api\/run\/outputs$/);
  assert.deepEqual([...body.products], [...s.map_outputs], 'the run going now gets it');
});

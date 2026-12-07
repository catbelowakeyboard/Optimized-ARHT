'use strict';
// Color tables: built-in defaults and GR2Analyst/GRLevelX .pal tables, turned into
// 256-entry lookup tables for 8-bit codes (value = (code - offset) / scale, code 0 = no data).

const DEFAULT_PALETTES = {
  dbz: { units: 'dBZ', stops: [
    { v: -10, c: [40, 40, 50, 0] }, { v: 0, c: [60, 60, 75, 120] }, { v: 5, c: [100, 100, 120, 200] },
    { v: 10, c: [4, 233, 231, 255] }, { v: 15, c: [1, 159, 244, 255] }, { v: 20, c: [3, 0, 244, 255] },
    { v: 25, c: [2, 253, 2, 255] }, { v: 30, c: [1, 197, 1, 255] }, { v: 35, c: [0, 142, 0, 255] },
    { v: 40, c: [253, 248, 2, 255] }, { v: 45, c: [229, 188, 0, 255] }, { v: 50, c: [253, 149, 0, 255] },
    { v: 55, c: [253, 0, 0, 255] }, { v: 60, c: [212, 0, 0, 255] }, { v: 65, c: [188, 0, 0, 255] },
    { v: 70, c: [248, 0, 253, 255] }, { v: 75, c: [152, 84, 198, 255] }, { v: 80, c: [253, 253, 253, 255] },
  ] },
  vel: { units: 'm/s', stops: [
    { v: -64, c: [255, 0, 255, 255] }, { v: -50, c: [128, 255, 255, 255] }, { v: -40, c: [0, 255, 128, 255] },
    { v: -25, c: [0, 200, 0, 255] }, { v: -10, c: [0, 110, 0, 255] }, { v: -1, c: [70, 100, 70, 255] },
    { v: 0, c: [110, 110, 110, 255] }, { v: 1, c: [100, 70, 70, 255] }, { v: 10, c: [120, 0, 0, 255] },
    { v: 25, c: [220, 0, 0, 255] }, { v: 40, c: [255, 130, 130, 255] }, { v: 50, c: [255, 220, 120, 255] },
    { v: 64, c: [255, 255, 255, 255] },
  ] },
  zdr: { units: 'dB', stops: [
    { v: -2, c: [60, 60, 60, 255] }, { v: -0.5, c: [120, 120, 120, 255] }, { v: 0, c: [160, 160, 160, 255] },
    { v: 0.5, c: [30, 30, 200, 255] }, { v: 1, c: [40, 150, 240, 255] }, { v: 1.5, c: [40, 220, 220, 255] },
    { v: 2, c: [40, 200, 40, 255] }, { v: 2.5, c: [250, 250, 30, 255] }, { v: 3, c: [250, 160, 20, 255] },
    { v: 4, c: [230, 20, 20, 255] }, { v: 5, c: [250, 120, 230, 255] }, { v: 6, c: [255, 255, 255, 255] },
  ] },
  cc: { units: '', stops: [
    { v: 0.2, c: [20, 20, 60, 255] }, { v: 0.6, c: [60, 60, 200, 255] }, { v: 0.75, c: [40, 160, 230, 255] },
    { v: 0.85, c: [40, 200, 60, 255] }, { v: 0.9, c: [200, 230, 40, 255] }, { v: 0.95, c: [250, 170, 30, 255] },
    { v: 0.97, c: [230, 40, 40, 255] }, { v: 1.0, c: [190, 20, 140, 255] }, { v: 1.05, c: [255, 220, 255, 255] },
  ] },
  sw: { units: 'm/s', stops: [
    { v: 0, c: [30, 30, 30, 255] }, { v: 2, c: [90, 90, 90, 255] }, { v: 4, c: [40, 120, 220, 255] },
    { v: 6, c: [40, 200, 80, 255] }, { v: 8, c: [240, 220, 40, 255] }, { v: 10, c: [240, 110, 30, 255] },
    { v: 14, c: [230, 30, 30, 255] }, { v: 20, c: [255, 255, 255, 255] },
  ] },
  thp: { units: 'K', stops: [
    { v: -12, c: [120, 0, 160, 255] }, { v: -8, c: [40, 40, 200, 255] }, { v: -5, c: [30, 130, 230, 255] },
    { v: -3, c: [60, 200, 230, 255] }, { v: -1.5, c: [170, 230, 240, 255] }, { v: -0.5, c: [235, 240, 245, 120] },
    { v: 0, c: [240, 240, 240, 0] }, { v: 0.5, c: [250, 230, 210, 120] }, { v: 2, c: [250, 170, 120, 255] },
    { v: 5, c: [220, 60, 40, 255] },
  ] },
  w: { units: 'm/s', stops: [
    { v: 0, c: [0, 0, 0, 0] }, { v: 2, c: [70, 70, 110, 120] }, { v: 5, c: [60, 120, 220, 255] },
    { v: 10, c: [40, 200, 120, 255] }, { v: 20, c: [240, 230, 40, 255] }, { v: 30, c: [245, 140, 30, 255] },
    { v: 45, c: [230, 30, 30, 255] }, { v: 60, c: [250, 120, 240, 255] }, { v: 80, c: [255, 255, 255, 255] },
  ] },
  uh: { units: 'm2/s2', stops: [
    { v: 0, c: [0, 0, 0, 0] }, { v: 25, c: [90, 90, 120, 140] }, { v: 75, c: [60, 150, 230, 255] },
    { v: 150, c: [60, 220, 90, 255] }, { v: 300, c: [245, 230, 40, 255] }, { v: 500, c: [245, 130, 30, 255] },
    { v: 800, c: [230, 30, 30, 255] }, { v: 1200, c: [250, 110, 240, 255] }, { v: 2000, c: [255, 255, 255, 255] },
  ] },
  wspd: { units: 'm/s', stops: [
    { v: 0, c: [20, 20, 40, 0] }, { v: 5, c: [50, 70, 120, 160] }, { v: 10, c: [40, 140, 210, 255] },
    { v: 15, c: [50, 200, 120, 255] }, { v: 20, c: [240, 230, 40, 255] }, { v: 25, c: [245, 150, 30, 255] },
    { v: 32, c: [230, 30, 30, 255] }, { v: 40, c: [250, 100, 240, 255] }, { v: 55, c: [255, 255, 255, 255] },
  ] },
  vort: { units: '1/s', stops: [
    { v: -0.03, c: [40, 40, 220, 255] }, { v: -0.01, c: [90, 150, 240, 255] }, { v: -0.002, c: [160, 200, 240, 0] },
    { v: 0.002, c: [240, 200, 160, 0] }, { v: 0.01, c: [245, 150, 60, 255] }, { v: 0.03, c: [230, 30, 30, 255] },
    { v: 0.06, c: [255, 120, 255, 255] }, { v: 0.1, c: [255, 255, 255, 255] }, { v: 0.25, c: [110, 255, 255, 255] },
  ] },
};

// hurricane runs: the simulated IR in SatPainter's Tropical Tidbits table (irtable.js, -90..+40 C every 0.5 C,
// held flat beyond its ends), the SST, sea-level pressure and the 10 m wind by Saffir-Simpson thresholds
if (window.IR_TT) {
  const hex = h => [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16), 255];
  DEFAULT_PALETTES.ir = { units: '°C', stops: [{ v: -120, c: hex(IR_TT[0]) }]
    .concat(IR_TT.map((h, i) => ({ v: -90 + 0.5 * i, c: hex(h) }))) };
}
// built-in alternatives offered in the colour-table menu (app.js fillPaletteSelect), by family: the IR in College of
// DuPage's table (codir.js: their colorbars/ir.png sampled every 0.5 K, 163-330 K; the same as GOESPainter's)
const BUILTIN_PALETTES = { ir: [] };
if (DEFAULT_PALETTES.ir) BUILTIN_PALETTES.ir.push({ key: 'builtin:ir-tt', name: 'Tropical Tidbits IR', pal: DEFAULT_PALETTES.ir });
if (window.CODIR) {
  const C = window.CODIR, n = C.rgb.length / 3, stops = [];
  for (let i = 0; i < n; i++) {
    const c = [C.rgb[3 * i], C.rgb[3 * i + 1], C.rgb[3 * i + 2], 255];
    if (!i) stops.push({ v: -150, c });                    // held flat past the coldest end
    stops.push({ v: C.k0 + C.step * i - 273.15, c });
  }
  BUILTIN_PALETTES.ir.push({ key: 'builtin:ir-cod', name: 'College of DuPage IR', pal: { units: '°C', stops } });
}
DEFAULT_PALETTES.sst = { units: '°C', stops: [
  { v: 0, c: [40, 20, 90, 255] }, { v: 10, c: [40, 70, 180, 255] }, { v: 18, c: [40, 150, 220, 255] },
  { v: 22, c: [60, 200, 190, 255] }, { v: 25, c: [120, 210, 90, 255] }, { v: 26.5, c: [235, 230, 60, 255] },
  { v: 28, c: [245, 160, 40, 255] }, { v: 29, c: [235, 80, 30, 255] }, { v: 30, c: [200, 20, 40, 255] },
  { v: 31, c: [190, 30, 160, 255] }, { v: 32, c: [255, 210, 255, 255] },
] };
DEFAULT_PALETTES.slp = { units: 'hPa', stops: [
  { v: 880, c: [255, 255, 255, 255] }, { v: 900, c: [200, 60, 220, 255] }, { v: 930, c: [200, 30, 40, 255] },
  { v: 960, c: [245, 140, 30, 255] }, { v: 985, c: [240, 225, 60, 255] }, { v: 1000, c: [80, 190, 120, 255] },
  { v: 1008, c: [60, 120, 200, 255] }, { v: 1015, c: [40, 50, 110, 255] }, { v: 1030, c: [20, 20, 40, 255] },
] };
DEFAULT_PALETTES.hwind = { units: 'm/s', stops: [
  { v: 0, c: [20, 30, 60, 0] }, { v: 5, c: [40, 70, 130, 150] }, { v: 10, c: [50, 130, 210, 255] },
  { v: 17.5, c: [60, 200, 110, 255] }, { v: 25.7, c: [240, 230, 50, 255] },
  { v: 32.9, c: [250, 160, 40, 255] }, { v: 42.7, c: [235, 70, 40, 255] }, { v: 49.4, c: [200, 20, 60, 255] },
  { v: 58.1, c: [210, 60, 210, 255] }, { v: 70.5, c: [255, 255, 255, 255] },
] };

// echo tops (products.py echo_tops): the height of the highest 18 dBZ, km
DEFAULT_PALETTES.etops = { units: 'km', stops: [
  { v: 0, c: [70, 70, 90, 140] }, { v: 2, c: [90, 90, 120, 220] }, { v: 4, c: [4, 180, 220, 255] },
  { v: 6, c: [3, 60, 244, 255] }, { v: 8, c: [2, 220, 2, 255] }, { v: 10, c: [0, 142, 0, 255] },
  { v: 12, c: [253, 248, 2, 255] }, { v: 14, c: [253, 149, 0, 255] }, { v: 16, c: [240, 0, 0, 255] },
  { v: 18, c: [248, 0, 253, 255] }, { v: 21, c: [255, 255, 255, 255] },
] };

// the EF swath (efswath.py): one solid colour per EF band from its lowest 3-s gust (EF0 65 mph = 29 m/s .. EF5
// 201 mph = 89.9 m/s), nothing under EF0; the bands are outlined in white (app.js bandEdges)
DEFAULT_PALETTES.ef = { units: 'm/s', edges: true, efTicks: [
  ['EF0', 29.06, 65], ['EF1', 38.45, 86], ['EF2', 49.62, 111], ['EF3', 60.80, 136], ['EF4', 74.21, 166], ['EF5', 89.86, 201],
], stops: [
  { v: 29.06, c: [110, 215, 255, 255], solid: true }, { v: 38.45, c: [70, 210, 80, 255], solid: true },
  { v: 49.62, c: [250, 235, 50, 255], solid: true }, { v: 60.80, c: [250, 150, 30, 255], solid: true },
  { v: 74.21, c: [230, 30, 30, 255], solid: true }, { v: 89.86, c: [240, 60, 220, 255], solid: true },
] };

// which default palette each product uses
const PRODUCT_PALETTE = {
  cref: 'dbz', ref1km: 'dbz', reflow: 'dbz', etops: 'etops', mrmsref: 'dbz', mrmsbase: 'dbz', mrmsvel: 'vel', REF: 'dbz', VEL: 'vel', SRV: 'vel', SW: 'sw', ZDR: 'zdr', RHO: 'cc',
  thp: 'thp', wmax: 'w', uh25: 'uh', wspd: 'wspd', wspd1km: 'wspd', vel1km: 'vel',
  vort: 'vort', uhtrack: 'uh', windtrack: 'wspd',
  ir: 'ir', sst: 'sst', slp: 'slp', wind10: 'hwind', efswath: 'ef',
};
// GR palette "Product:" keys that fit each family
const PAL_FAMILY = { dbz: ['BR', 'REF', 'DBZ', 'CR'], vel: ['BV', 'SRV', 'VEL', 'SR'], zdr: ['ZDR'], cc: ['CC', 'RHO'], sw: ['SW'] };

function colorAt(stops, v) {
  if (!stops.length) return [0, 0, 0, 0];
  if (v < stops[0].v) return null;
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i];
    const n = stops[i + 1];
    if (!n || v < n.v) {
      if (!n) return s.c;
      if (s.solid) return s.c;
      const c2 = s.c2 || n.c;
      const t = (v - s.v) / Math.max(n.v - s.v, 1e-9);
      return [0, 1, 2, 3].map(k => s.c[k] + (c2[k] - s.c[k]) * t);
    }
  }
  return stops[stops.length - 1].c;
}

// LUT for codes: value = (code - offset) / scale; code 0 transparent
function buildLUT(pal, scale, offset, minAlpha = 0) {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let code = 1; code < 256; code++) {
    const v = (code - offset) / scale;
    const c = colorAt(pal.stops, v);
    if (!c) continue;
    lut[code * 4] = c[0];
    lut[code * 4 + 1] = c[1];
    lut[code * 4 + 2] = c[2];
    lut[code * 4 + 3] = Math.max(c[3] === undefined ? 255 : c[3], minAlpha);
  }
  if (offset === 129) {             // velocity / spectrum width: code 1 is range folded (RF), purple as in GR2
    lut[4] = 119; lut[5] = 0; lut[6] = 125; lut[7] = 255;
  }
  return lut;
}

// GR tables in the units the codes carry (GR velocity tables are in knots by default)
function adaptGR(pal, family) {
  let stops = pal.stops.map(s => ({ ...s }));
  const units = (pal.units || '').toLowerCase();
  // a GR Scale: converts m/s into the table's units, so with one the Units: line is only a label
  if (pal.scale && pal.scale !== 1) {
    stops = stops.map(s => ({ ...s, v: s.v / pal.scale }));
  } else if (family === 'vel' && units.includes('mph')) {
    stops = stops.map(s => ({ ...s, v: s.v * 0.44704 }));
  } else if (family === 'vel' && (units.includes('kt') || units.includes('knot') || !units)) {
    stops = stops.map(s => ({ ...s, v: s.v * 0.514444 }));
  }
  return { units: pal.units, stops };
}

function legendGradient(pal, lo, hi, n = 64) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const v = lo + (hi - lo) * i / (n - 1);
    out.push(colorAt(pal.stops, v) || [0, 0, 0, 0]);
  }
  return out;
}

// real data's maps (initdata.js): WeatherFront's colour tables (as Idealized has them, sampled 2026-12-06), in their
// units (°F, %, mph, J/kg, m2/s2, kt)
const WF = {
  t2m: [[-60, 46, 91, 121], [-40.4, 168, 218, 218], [-37.3, 166, 190, 225], [-20, 139, 2, 255], [-10, 199, 160, 201],
    [0, 255, 255, 255], [15, 174, 217, 230], [32, 2, 2, 255], [40.5, 2, 130, 250], [50.5, 65, 183, 110], [60.5, 182, 255, 42],
    [65.5, 255, 253, 0], [72.5, 255, 204, 0], [81, 255, 158, 0], [90.5, 254, 69, 0], [100.5, 140, 2, 2], [120, 223, 220, 220]],
  td2m: [[-40, 195, 144, 114], [0.5, 82, 72, 52], [39.9, 250, 235, 224], [40, 205, 242, 205], [59.9, 14, 123, 14],
    [60, 98, 162, 188], [69.9, 22, 43, 93], [70, 103, 103, 153], [79.9, 46, 41, 101], [80, 163, 113, 128], [90, 123, 82, 102]],
  rh: [[0, 150, 10, 27], [26, 248, 148, 81], [49, 255, 241, 174], [52, 226, 251, 160], [82, 87, 156, 83], [100, 7, 87, 48]],
  mph: [[0, 140, 160, 181, 3], [5.6, 139, 165, 189, 31], [9.5, 130, 196, 244, 232], [10, 129, 199, 250], [20, 103, 120, 210],
    [30, 216, 132, 209], [35.4, 166, 64, 156], [40, 121, 7, 111], [50, 215, 50, 70], [60, 233, 213, 121], [70, 188, 140, 91]],
  mlcape: [[0, 0, 0, 0, 0], [99, 169, 169, 169, 120], [100, 61, 87, 131], [999, 119, 183, 198], [1000, 251, 235, 50],
    [1999, 159, 138, 26], [2000, 181, 112, 36], [2999, 245, 169, 50], [3000, 210, 51, 27], [3999, 129, 12, 68],
    [4000, 100, 15, 125], [5999, 208, 49, 223], [6000, 180, 44, 150], [7999, 229, 128, 189], [8000, 220, 164, 173],
    [10000, 225, 225, 225]],
  mlcin: [[-1000, 254, 251, 252], [-800.1, 221, 166, 175], [-800, 230, 130, 190], [-600.1, 181, 46, 151], [-600, 100, 15, 125],
    [-400.1, 208, 49, 223], [-400, 212, 52, 26], [-300.1, 128, 11, 69], [-300, 182, 113, 36], [-200.1, 243, 168, 49],
    [-200, 253, 237, 50], [-100.1, 157, 136, 25], [-100, 62, 88, 132], [-25.1, 118, 182, 198], [-25, 0, 0, 0, 0]],
  srh1: [[0, 105, 105, 105, 8], [31, 109, 109, 109, 22], [99.9, 188, 188, 188, 248], [100, 61, 87, 131], [199.9, 118, 181, 197],
    [200, 253, 237, 50], [299.9, 157, 136, 25], [300, 182, 113, 36], [399.9, 243, 168, 49], [400, 212, 52, 26],
    [549.9, 127, 10, 70], [550, 102, 16, 127], [699.9, 209, 50, 224], [700, 181, 45, 151], [849.9, 229, 128, 189],
    [850, 220, 164, 173], [1000, 225, 225, 225]],
  shear6: [[0, 138, 167, 192, 44], [6.8, 136, 175, 206, 93], [9.7, 130, 198, 247, 243], [10.7, 128, 196, 248],     // kt
    [25.4, 103, 120, 210], [40, 219, 132, 209], [54.7, 122, 8, 112], [70.4, 215, 53, 71], [85, 233, 213, 121], [100, 187, 139, 91]],
  wind850: [[0, 139, 163, 185, 19], [11.4, 138, 166, 190, 36], [20.1, 128, 198, 249], [24.8, 101, 123, 211], [40.3, 217, 130, 207],
    [55.1, 120, 5, 110], [70.6, 216, 55, 71], [85.4, 232, 213, 121], [100, 186, 137, 90]],
  wind300: [[0, 140, 161, 182, 6], [26.3, 139, 164, 186, 23], [40, 129, 200, 250], [49.8, 101, 122, 211], [80.1, 219, 132, 209],
    [110.4, 121, 5, 110], [140.8, 215, 53, 71], [170.1, 233, 213, 121], [200, 187, 139, 91]],
  stp: [[0, 104, 104, 104, 5], [0.16, 108, 108, 108, 16], [0.99, 188, 188, 188, 249], [1, 61, 87, 131], [1.99, 118, 181, 197],
    [2, 253, 237, 50], [2.99, 157, 136, 25], [3, 182, 113, 36], [3.99, 243, 168, 49], [4, 212, 52, 26], [4.99, 128, 11, 69],
    [5, 102, 16, 127], [5.99, 206, 49, 221], [6, 180, 44, 150], [7.99, 229, 128, 189], [8, 220, 164, 173], [10, 225, 225, 225]],
};
const wfStops = (name, f = v => v) => WF[name].map(([v, r, g, b, a = 255]) => ({ v: f(v), c: [r, g, b, a] }));
const SCP_STEPS = [[0, 0], [1, 1], [2, 4], [3, 8], [4, 12], [5, 16], [6, 20], [8, 30], [10, 50]];      // [STP, SCP]
const toScp = v => { const k = Math.max(1, SCP_STEPS.findIndex(([x]) => x >= v)), [x0, y0] = SCP_STEPS[k - 1], [x1, y1] = SCP_STEPS[k];
  return y0 + (y1 - y0) * (v - x0) / (x1 - x0); };
DEFAULT_PALETTES.t2m = { units: '°F', stops: wfStops('t2m') };
DEFAULT_PALETTES.td2m = { units: '°F', stops: wfStops('td2m') };
DEFAULT_PALETTES.rh = { units: '%', stops: wfStops('rh') };
DEFAULT_PALETTES.mph = { units: 'mph', stops: wfStops('mph') };
DEFAULT_PALETTES.cape = { units: 'J/kg', stops: wfStops('mlcape') };
DEFAULT_PALETTES.srh = { units: 'm2/s2', stops: wfStops('srh1') };
DEFAULT_PALETTES.scp = { units: '', stops: wfStops('stp', toScp) };
// real data's maps (initdata.js) on the same tables: CIN, 0-6 km shear and the upper winds in kt, STP, the 850 hPa
// temperature on the 2 m one (°F steps in °C), precipitable water
DEFAULT_PALETTES.cin = { units: 'J/kg', stops: wfStops('mlcin') };
DEFAULT_PALETTES.shear = { units: 'kt', stops: wfStops('shear6') };
DEFAULT_PALETTES.stp = { units: '', stops: wfStops('stp') };
DEFAULT_PALETTES.kt850 = { units: 'kt', stops: wfStops('wind850') };
DEFAULT_PALETTES.kt = { units: 'kt', stops: wfStops('wind300') };
DEFAULT_PALETTES.t850 = { units: '°C', stops: wfStops('t2m', v => (v - 32) / 1.8) };
DEFAULT_PALETTES.pwat = { units: 'in', stops: [[0, 120, 80, 40, 150], [0.25, 166, 120, 70, 190], [0.5, 220, 195, 140],
  [0.75, 160, 215, 140], [1, 70, 175, 90], [1.25, 40, 150, 185], [1.5, 35, 95, 200], [1.75, 105, 60, 195],
  [2, 190, 55, 195], [2.5, 250, 160, 235], [3, 255, 235, 250]].map(([v, r, g, b, a = 255]) => ({ v, c: [r, g, b, a] })) };

window.Colors = { DEFAULT_PALETTES, BUILTIN_PALETTES, PRODUCT_PALETTE, PAL_FAMILY, buildLUT, adaptGR, colorAt, legendGradient };

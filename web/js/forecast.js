'use strict';
// The map's grid products drawn the way a model viewer draws them -- smooth (each patch's values interpolated
// between its cells), contour lines with their values, highs and lows and 10 m wind barbs over the shading.  The
// products are the run's own (products.py); a menu entry may shade one and draw others over it (COMPOSE).

const Forecast = (() => {
  // the map's product menu, grouped like a model viewer's: [key, label]
  const MENU = [
    ['Surface', [['thp', 'Surface θ′ (cold pools)'], ['vort', 'Lowest-level vertical vorticity']]],
    ['Reflectivity', [['cref', 'Composite reflectivity'], ['ref1km', '1 km AGL reflectivity'],
      ['reflow', 'Lowest-level reflectivity'], ['etops', 'Echo tops (18 dBZ)']]],
    ['Satellite', [['ir', 'Simulated IR satellite (°C)']]],
    ['Explicit convective products', [['uh25', '2–5 km updraft helicity'], ['uhtrack', '2–5 km UH (run max: storm tracks)'],
      ['wmax', 'Max updraft'], ['windtrack', 'Lowest-level wind (run max: wind swaths)'],
      ['efswath', 'EF swath (tornado winds, ≤200 m grids)']]],
    ['Wind', [['wspd', 'Lowest-level wind'], ['wspd1km', '1 km AGL wind speed'],
      ['vel1km', '1 km AGL radial velocity (selected radar)']]],
    ['Radar network (MRMS)', [['mrmsref', 'MRMS composite reflectivity'], ['mrmsbase', 'MRMS base reflectivity'],
      ['mrmsvel', 'MRMS velocity (+ moving left)']]],
    ['Hurricane runs', [['wind10', '10 m wind (1-min sustained)'], ['slp', 'Sea-level pressure'], ['sst', 'Sea-surface temperature']]],
  ];
  const LABEL = Object.fromEntries(MENU.flatMap(([, items]) => items));

  // what an entry shades (base, else itself) and draws over it: contour lines of another product (levels, or every
  // so much), their highs and lows, and the 10 m wind barbs.  None now: every map is one product
  const COMPOSE = {};
  const base = p => (COMPOSE[p] && COMPOSE[p].base) || p;
  // the wind barbs' two products: true for the 10 m wind, else [u, v] (real data's upper levels: initdata.js)
  const barbNames = c => c.barbs === true ? ['u10', 'v10'] : c.barbs || null;
  // the run's products a menu entry draws: what it shades, the lines over it, the wind barbs (the Outputs tab
  // asks the run for these only)
  const needs = p => {
    const c = COMPOSE[p] || {};
    return [base(p)].concat(c.contour ? [c.contour.product] : [], barbNames(c) || []);
  };

  // the filled contours' band width by colour family; none: every map is shaded as a continuous gradient between the
  // interpolated values (a family listed here, e.g. dbz: 5, is shaded in solid bands instead)
  const BAND = {};
  const band = fam => BAND[fam] || 0;

  // ------------------------------------------------------------ filled contours
  // cubic B-spline over 4 samples at t (map.js GridGL's, which this matches when WebGL 2 is missing): a positive
  // weighted mean, so smooth, round and never outside their range
  function bspline(p0, p1, p2, p3, t) {
    const t2 = t * t, t3 = t2 * t, s = 1 - t;
    return (s * s * s * p0 + (3 * t3 - 6 * t2 + 4) * p1 + (-3 * t3 + 3 * t2 + 3 * t + 1) * p2 + t3 * p3) / 6;
  }

  // a patch's codes as a canvas finer than its grid (up to 16 pixels a cell, ~2048 px a side, 4.2 M pixels at
  // most), each pixel the value interpolated as on the GPU: a cubic B-spline along x through the grid rows, then
  // along y; code 0 is the low end (zeroLow) or no data (the SST, the velocities: the value is the B-spline mean of
  // the data cells alone -- the codes' B-spline over the data / no data flags' m -- and a pixel has data where
  // m >= 0.5, as map.js GridGL).  Shaded in its band's colour (the colour at the band's lower edge) when step > 0
  function filledCanvas(codes, nx, ny, lut, scale, offset, step, zeroLow = true) {
    let up = Math.max(1, Math.min(16, Math.round(2048 / Math.max(nx, ny))));
    while (up > 1 && nx * ny * up * up > 4.2e6) up--;
    const W = nx * up, H = ny * up, Q = 8;
    const rgba = new Uint32Array(lut.buffer, lut.byteOffset, 256), col = new Uint32Array(256 * Q);
    for (let k = 1; k < 256 * Q; k++) {          // code 0: clear
      let c = k / Q;
      if (step > 0 && c >= 1) c = Math.floor((c - offset) / scale / step + 1e-6) * step * scale + offset;
      col[k] = rgba[Math.min(255, Math.max(0, Math.round(c)))];
    }
    const V = (i, j) => codes[Math.min(ny - 1, Math.max(0, j)) * nx + Math.min(nx - 1, Math.max(0, i))];
    // each output column's cell and fraction, then the x pass once per grid row
    const ci = new Int32Array(W), tx = new Float32Array(W);
    for (let I = 0; I < W; I++) { const f = (I + 0.5) / up - 0.5, b = Math.floor(f); ci[I] = b; tx[I] = f - b; }
    const hp = new Float32Array(ny * W);
    // no data: the data / no data flags' own B-spline (x pass here)
    const D = (i, j) => V(i, j) ? 1 : 0, mp = zeroLow ? null : new Float32Array(ny * W);
    for (let j = 0; j < ny; j++) for (let I = 0; I < W; I++) {
      const i = ci[I];
      hp[j * W + I] = bspline(V(i - 1, j), V(i, j), V(i + 1, j), V(i + 2, j), tx[I]);
      if (mp) mp[j * W + I] = bspline(D(i - 1, j), D(i, j), D(i + 1, j), D(i + 2, j), tx[I]);
    }
    const H_ = r => Math.min(ny - 1, Math.max(0, r)) * W;
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    const g = cv.getContext('2d'), img = g.createImageData(W, H);
    const px = new Uint32Array(img.data.buffer, img.data.byteOffset, W * H);
    for (let J = 0; J < H; J++) {
      const f = (J + 0.5) / up - 0.5, j = Math.floor(f), ty = f - j, row = J * W;
      const r0 = H_(j - 1), r1 = H_(j), r2 = H_(j + 1), r3 = H_(j + 2);
      for (let I = 0; I < W; I++) {
        const m = mp ? bspline(mp[r0 + I], mp[r1 + I], mp[r2 + I], mp[r3 + I], ty) : 1;
        if (m < 0.5) continue;                                                // no data
        const v = bspline(hp[r0 + I], hp[r1 + I], hp[r2 + I], hp[r3 + I], ty) / m;
        px[row + I] = col[Math.max(0, Math.min(256 * Q - 1, Math.round(v * Q)))];
      }
    }
    g.putImageData(img, 0, 0);
    return cv;
  }

  // ------------------------------------------------------------ fields over the shading
  // a packed product's patches as values (NaN: no data), km
  function decode(header, data) {
    const [scale, offset] = header.codec;
    return header.patches.map(p => {
      const n = p.nx * p.ny, codes = data.subarray(p.offset, p.offset + n), v = new Float32Array(n);
      for (let k = 0; k < n; k++) v[k] = codes[k] ? (codes[k] - offset) / scale : NaN;
      return { x0: p.x0 / 1000, y0: p.y0 / 1000, x1: p.x1 / 1000, y1: p.y1 / 1000, nx: p.nx, ny: p.ny, v };
    });
  }

  // two passes of a 3x3 mean (cells with no data left out): model graphics contour a lightly smoothed field
  function smoothed(p) {
    let a = p.v;
    for (let pass = 0; pass < 2; pass++) {
      const b = new Float32Array(a.length);
      for (let j = 0; j < p.ny; j++) {
        for (let i = 0; i < p.nx; i++) {
          let s = 0, n = 0;
          for (let dj = -1; dj <= 1; dj++) {
            const jj = j + dj;
            if (jj < 0 || jj >= p.ny) continue;
            for (let di = -1; di <= 1; di++) {
              const ii = i + di;
              if (ii < 0 || ii >= p.nx) continue;
              const x = a[jj * p.nx + ii];
              if (x === x) { s += x; n++; }
            }
          }
          b[j * p.nx + i] = n && a[j * p.nx + i] === a[j * p.nx + i] ? s / n : NaN;
        }
      }
      a = b;
    }
    return { ...p, v: a };
  }

  // marching squares: the line segments (world km, flat [x0, y0, x1, y1, ...]) where a patch's field crosses each
  // of levels (ascending), all in one pass over the cells: a cell is looked at only for the levels between its
  // corners' lowest and highest.  outs[k] gathers levels[k]'s segments
  function isolinesAll(p, levels, outs) {
    const { nx, ny, v } = p, sx = (p.x1 - p.x0) / nx, sy = (p.y1 - p.y0) / ny, L = levels.length;
    if (!L) return;
    for (let j = 0; j < ny - 1; j++) {
      const y0 = p.y0 + (j + 0.5) * sy, y1 = y0 + sy;
      for (let i = 0; i < nx - 1; i++) {
        const a = v[j * nx + i], b = v[j * nx + i + 1], c = v[(j + 1) * nx + i + 1], d = v[(j + 1) * nx + i];
        if (!(a === a && b === b && c === c && d === d)) continue;
        const lo = Math.min(a, b, c, d), hi = Math.max(a, b, c, d);
        if (!(lo < levels[L - 1]) || !(hi >= levels[0]) || lo === hi) continue;
        let q = 0, r = L;                                  // the first level above lo
        while (q < r) { const mid = (q + r) >> 1; if (levels[mid] > lo) r = mid; else q = mid + 1; }
        const x0 = p.x0 + (i + 0.5) * sx, x1 = x0 + sx;
        for (; q < L && levels[q] <= hi; q++) {
          const level = levels[q], out = outs[q];
          const k = (a >= level ? 1 : 0) | (b >= level ? 2 : 0) | (c >= level ? 4 : 0) | (d >= level ? 8 : 0);
          if (k === 0 || k === 15) continue;
          // the crossing on each edge: bottom (a-b), right (b-c), top (d-c), left (a-d)
          const ex = e => e === 0 ? x0 + (level - a) / (b - a) * sx : e === 1 ? x1 : e === 2 ? x0 + (level - d) / (c - d) * sx : x0;
          const ey = e => e === 0 ? y0 : e === 1 ? y0 + (level - b) / (c - b) * sy : e === 2 ? y1 : y0 + (level - a) / (d - a) * sy;
          const seg = (m, n) => out.push(ex(m), ey(m), ex(n), ey(n));
          switch (k) {
            case 1: case 14: seg(3, 0); break;
            case 2: case 13: seg(0, 1); break;
            case 3: case 12: seg(3, 1); break;
            case 4: case 11: seg(1, 2); break;
            case 6: case 9: seg(0, 2); break;
            case 7: case 8: seg(3, 2); break;
            case 5: case 10: {                              // a saddle: the cell's mean decides how it joins
              const up = (a + b + c + d) / 4 >= level;
              if ((k === 5) === up) { seg(3, 2); seg(0, 1); } else { seg(3, 0); seg(1, 2); }
              break;
            }
          }
        }
      }
    }
  }
  const isolines = (p, level, out) => isolinesAll(p, [level], [out]);

  function contourLevels(patches, spec) {
    if (spec.levels) return spec.levels;
    let lo = Infinity, hi = -Infinity;
    for (const p of patches) for (const x of p.v) if (x === x) { if (x < lo) lo = x; if (x > hi) hi = x; }
    if (!(hi >= lo)) return [];
    const out = [];
    for (let v = Math.ceil(lo / spec.every) * spec.every; v <= hi && out.length < 200; v += spec.every) out.push(v);
    return out;
  }

  // highs and lows: block means reach / 5 across (~8 km), each the extreme within reach (~40 km; real data's
  // synoptic maps, initdata.js, ~600 km) and at least 1 unit off that neighbourhood's mean, away from the patch's edges
  function centres(p, reach = 40) {
    const kmx = (p.x1 - p.x0) / p.nx, b = Math.max(1, Math.round(reach / 5 / kmx));
    const cx = Math.floor(p.nx / b), cy = Math.floor(p.ny / b), R = 5;
    if (cx < 2 * R + 1 || cy < 2 * R + 1) return [];
    const m = new Float32Array(cx * cy);
    for (let J = 0; J < cy; J++) {
      for (let I = 0; I < cx; I++) {
        let s = 0, n = 0;
        for (let j = J * b; j < (J + 1) * b; j++) for (let i = I * b; i < (I + 1) * b; i++) {
          const x = p.v[j * p.nx + i];
          if (x === x) { s += x; n++; }
        }
        m[J * cx + I] = n ? s / n : NaN;
      }
    }
    const out = [];
    for (let J = R; J < cy - R; J++) {
      for (let I = R; I < cx - R; I++) {
        const c = m[J * cx + I];
        if (c !== c) continue;
        let hi = true, lo = true, s = 0, n = 0;
        for (let dj = -R; dj <= R && (hi || lo); dj++) for (let di = -R; di <= R; di++) {
          if (!di && !dj) continue;
          const x = m[(J + dj) * cx + I + di];
          if (x !== x) { hi = lo = false; break; }
          if (x >= c) hi = false;
          if (x <= c) lo = false;
          s += x; n++;
        }
        if (!(hi || lo) || Math.abs(c - s / n) < 1) continue;
        out.push({ kind: hi ? 'H' : 'L', x: p.x0 + (I + 0.5) * b * kmx, y: p.y0 + (J + 0.5) * b * (p.y1 - p.y0) / p.ny, value: c });
      }
    }
    return out;
  }

  // ------------------------------------------------------------ state
  // what the map shows now: the entry, its frame, the overlays' fields, contour segments and centres
  let cur = null;
  const cache = new Map(), CACHE_FRAMES = 12;

  // the overlays of an entry for one frame; fetch(name) gives a packed product (app.js unpack) or throws
  // patches of one spacing as one grid over their extent (gaps: empty), so a field kept in tiles (the run-max
  // swaths' 64-cell tiles) is smoothed, contoured and filled across its seams; other spacings (nests) stay apart
  function mosaic(list, empty) {
    const groups = new Map();
    for (const p of list) {
      const sx = (p.x1 - p.x0) / p.nx, key = sx.toFixed(4);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(p);
    }
    const out = [];
    for (const g of groups.values()) {
      if (g.length === 1) { out.push(g[0]); continue; }
      const sx = (g[0].x1 - g[0].x0) / g[0].nx, sy = (g[0].y1 - g[0].y0) / g[0].ny;
      const x0 = Math.min(...g.map(p => p.x0)), y0 = Math.min(...g.map(p => p.y0));
      const nx = Math.round((Math.max(...g.map(p => p.x1)) - x0) / sx), ny = Math.round((Math.max(...g.map(p => p.y1)) - y0) / sy);
      if (nx * ny > 16e6) { out.push(...g); continue; }
      const v = new Float32Array(nx * ny).fill(empty);
      for (const p of g) {
        const oi = Math.round((p.x0 - x0) / sx), oj = Math.round((p.y0 - y0) / sy);
        for (let j = 0; j < p.ny; j++) v.set(p.v.subarray(j * p.nx, (j + 1) * p.nx), (oj + j) * nx + oi);
      }
      out.push({ x0, y0, x1: x0 + nx * sx, y1: y0 + ny * sy, nx, ny, v });
    }
    return out;
  }

  // a field filled between its contour levels, see-through (c.fill: each level's colour, c.alpha), on a canvas a few
  // times finer than its grid: values bilinear between the cell centres, as the isolines take them, so the fill
  // meets its outlines.  Canvas row 0 is the north edge; x0 .. y1: the cell centres it spans, km
  function fillPatch(p, levels, c) {
    const { nx, ny, v } = p;
    if (nx < 2 || ny < 2) return null;
    let up = 6;
    while (up > 1 && (nx - 1) * (ny - 1) * up * up > 1.2e6) up--;
    const W = (nx - 1) * up + 1, H = (ny - 1) * up + 1;
    const cols = levels.map(lv => {                    // [r, g, b, alpha?]: else c.alpha
      const [r, g, b, al = c.alpha] = c.fill[lv], a = Math.round(255 * al);
      return (a << 24 | b << 16 | g << 8 | r) >>> 0;
    });
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    const g = cv.getContext('2d'), img = g.createImageData(W, H);
    const px = new Uint32Array(img.data.buffer, img.data.byteOffset, W * H);
    for (let J = 0; J < H; J++) {
      const fy = (H - 1 - J) / up, j = Math.min(ny - 2, Math.floor(fy)), ty = fy - j;
      for (let I = 0; I < W; I++) {
        const fx = I / up, i = Math.min(nx - 2, Math.floor(fx)), tx = fx - i, k = j * nx + i;
        const x = (v[k] * (1 - tx) + v[k + 1] * tx) * (1 - ty) + (v[k + nx] * (1 - tx) + v[k + nx + 1] * tx) * ty;
        if (!(x >= levels[0])) continue;
        let L = 0;
        while (L + 1 < levels.length && x >= levels[L + 1]) L++;
        px[J * W + I] = cols[L];
      }
    }
    g.putImageData(img, 0, 0);
    const sx = (p.x1 - p.x0) / nx, sy = (p.y1 - p.y0) / ny;
    return { canvas: cv, x0: p.x0 + 0.5 * sx, x1: p.x1 - 0.5 * sx, y0: p.y0 + 0.5 * sy, y1: p.y1 - 0.5 * sy };
  }

  async function load(product, frame, fetch) {
    const spec = COMPOSE[product];
    const key = `${product}|${frame.t}|${frame.ms}`;
    if (cur && cur.key === key) return cur;
    if (cache.has(key)) { cur = cache.get(key); cache.delete(key); cache.set(key, cur); return cur; }
    const got = { key, product, frame, segs: null, fills: null, centres: [], u: null, v: null };
    if (spec && spec.contour) {
      try {
        const { header, data } = await fetch(spec.contour.product);
        const raw = decode(header, data);
        // a field whose code 0 is "below the range" (no helicity): 0 there, so its lines close round each swath
        if (spec.contour.zeroLow) for (const p of raw) for (let k = 0; k < p.v.length; k++) if (p.v[k] !== p.v[k]) p.v[k] = 0;
        const pats = mosaic(raw, spec.contour.zeroLow ? 0 : NaN).map(smoothed);
        const levels = contourLevels(pats, spec.contour);
        const outs = levels.map(() => []);
        for (const p of pats) isolinesAll(p, levels, outs);
        got.segs = levels.map((lv, k) => ({ v: lv, s: outs[k] })).filter(l => l.s.length);
        if (spec.contour.centers) got.centres = pats.flatMap(p => centres(p, spec.contour.centers === true ? 40 : spec.contour.centers));
        if (spec.contour.fill) got.fills = pats.map(p => fillPatch(p, levels, spec.contour));
      } catch (e) { got.segs = null; }        // not in this frame (a hurricane run, an old frame): no lines
    }
    if (spec && spec.barbs) {
      try {
        const [u, v] = await Promise.all(barbNames(spec).map(name => fetch(name)));
        got.u = decode(u.header, u.data); got.v = decode(v.header, v.data);
      } catch (e) { got.u = got.v = null; }
    }
    cur = got;
    cache.set(key, got);                     // the last few frames, so a replay loop or stepping back reuses them
    while (cache.size > CACHE_FRAMES) cache.delete(cache.keys().next().value);
    return got;
  }

  function clear() { cur = null; cache.clear(); }

  // ------------------------------------------------------------ drawing
  // the field's value at world (x, y) km: the last patch holding it (nests are packed after their parents)
  function sample(list, x, y) {
    for (let k = list.length - 1; k >= 0; k--) {
      const p = list[k];
      if (x < p.x0 || x >= p.x1 || y < p.y0 || y >= p.y1) continue;
      const i = Math.floor((x - p.x0) / (p.x1 - p.x0) * p.nx), j = Math.floor((y - p.y0) / (p.y1 - p.y0) * p.ny);
      return p.v[j * p.nx + i];
    }
    return NaN;
  }

  function drawBarbs(g, m) {
    const S0 = 56;                                       // px between barbs
    g.lineCap = 'round';
    const [wx0, wy0] = m.toWorld(0, 0), [wx1, wy1] = m.toWorld(S0, S0);
    const stepX = Math.abs(wx1 - wx0), stepY = Math.abs(wy1 - wy0);
    // anchored to the world, so the barbs stay put while the map pans
    const [ax, ay] = m.toWorld(0, m.H), [bx, by] = m.toWorld(m.W, 0);
    for (let y = Math.ceil(ay / stepY) * stepY; y <= by; y += stepY) {
      for (let x = Math.ceil(ax / stepX) * stepX; x <= bx; x += stepX) {
        const u = sample(cur.u, x, y), v = sample(cur.v, x, y);
        if (!(u === u && v === v)) continue;
        const [sx, sy] = m.toScreen(x, y);
        // white in a dark casing: readable on any shading and on the dark map
        g.strokeStyle = 'rgba(8,10,16,.85)'; g.lineWidth = 3.2; Syn.drawBarb(g, sx, sy, u, v);
        g.strokeStyle = '#f4f7fb'; g.lineWidth = 1.3; Syn.drawBarb(g, sx, sy, u, v);
      }
    }
  }

  function drawCentres(g, m) {
    g.textAlign = 'center';
    for (const c of cur.centres) {
      const [x, y] = m.toScreen(c.x, c.y);
      if (x < -40 || y < -40 || x > m.W + 40 || y > m.H + 40) continue;
      g.font = 'bold 26px Segoe UI'; g.lineWidth = 5; g.strokeStyle = 'rgba(0,0,0,.65)';
      g.fillStyle = c.kind === 'L' ? '#ff4040' : '#4a8cff';
      g.strokeText(c.kind, x, y + 9); g.fillText(c.kind, x, y + 9);
      g.font = 'bold 12px Segoe UI'; g.lineWidth = 3;
      g.strokeText(c.value.toFixed(0), x, y + 25); g.fillText(c.value.toFixed(0), x, y + 25);
    }
    g.textAlign = 'left';
  }

  // over the shaded product (app.js drawOverlay); dxKm: the finest grid shown
  function draw(g, m, product, dxKm) {
    if (!cur || cur.product !== product) return;
    const spec = COMPOSE[cur.product] || {};
    if (cur.segs && cur.segs.length) {
      const c = spec.contour;
      if (c.fill) {                    // see-through fills, outlined in black: the outermost level bolder
        g.imageSmoothingEnabled = true;
        for (const f of cur.fills || []) {
          if (!f) continue;
          const [ax, ay] = m.toScreen(f.x0, f.y1), [bx, by] = m.toScreen(f.x1, f.y0);
          g.drawImage(f.canvas, ax, ay, bx - ax, by - ay);
        }
        if (c.outline === 'outer') { if (cur.segs[0] && cur.segs[0].v === c.levels[0]) Syn.drawSegments(g, m, [cur.segs[0]], c.color, 1); }
        else cur.segs.forEach((lev, k) => Syn.drawSegments(g, m, [lev], c.color, k ? 1.1 : 1.8));
      } else {
        if (c.casing) Syn.drawSegments(g, m, cur.segs, c.casing, 3.2);
        Syn.drawSegments(g, m, cur.segs, c.color, 1.5, c.fmt);
      }
      if (c.centers) drawCentres(g, m);
    }
    if (cur.u && cur.v) drawBarbs(g, m);
  }

  return { MENU, LABEL, COMPOSE, BAND, base, needs, band, filledCanvas, load, clear, draw };
})();

window.Forecast = Forecast;

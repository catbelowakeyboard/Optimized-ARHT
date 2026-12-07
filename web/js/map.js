'use strict';
// The map: world coordinates are Lambert-conformal kilometres (the model's own plane),
// shown with pan / zoom.  Draws grid products (one raster per patch), radar PPIs (polar
// gates looked up per screen pixel: on the GPU with WebGL 2 (PPIGL), else in JavaScript),
// map lines and overlays supplied by the app.

class MapView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.cx = 0; this.cy = 0; this.scale = 2.0;        // px per km
    this.proj = null;
    this.lines = null; this.paths = null;
    this.raster = null;                                // {patches:[{x0,y0,x1,y1,canvas}], smooth}
    this.ppi = null;                                   // {meta, codes, lut}
    this._ppiCache = null;
    this._ppiGL = undefined;                           // PPIGL once tried; null: no WebGL 2 (JavaScript path)
    this._gridGL = undefined;                          // GridGL once tried (the smooth grid products); null: none
    this.showCounties = true;
    this.overlay = null;                               // fn(ctx, map)
    this.onClick = null; this.onHover = null; this.onDragRect = null; this.onDblClick = null;
    // onPress(x, y, event) may grab the mouse for an object on the map: it returns
    // {move(x, y), end(x, y)} (world km) instead of panning; grabbable(x, y) shows a move cursor
    this.onPress = null; this.grabbable = null;
    this._grab = null;
    this.tool = 'pan';
    this._drag = null;
    this._dirty = true;
    this._bind();
    const loop = () => {
      try { if (this._dirty) { this._dirty = false; this._draw(); } }
      catch (e) { console.error(e); }
      finally { requestAnimationFrame(loop); }
    };
    requestAnimationFrame(loop);
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  redraw() { this._dirty = true; }

  // ---------------------------------------------------------------- projection
  setProjection(p) {
    this.proj = p;
  }
  fwd(lat, lon) {             // degrees -> km
    const p = this.proj, d2r = Math.PI / 180;
    let dlon = ((lon - p.lon0 + 540) % 360) - 180;
    const rho = p.R * p.F / Math.pow(Math.tan(Math.PI / 4 + lat * d2r / 2), p.n);
    const th = p.n * dlon * d2r;
    return [rho * Math.sin(th) / 1000, (p.rho0 - rho * Math.cos(th)) / 1000];
  }
  inv(xk, yk) {               // km -> [lat, lon]
    const p = this.proj, x = xk * 1000, y = yk * 1000;
    const dy = p.rho0 - y, sg = p.n > 0 ? 1 : -1;
    const rho = sg * Math.hypot(x, dy);
    const th = Math.atan2(sg * x, sg * dy);
    const lat = 2 * Math.atan(Math.pow(p.R * p.F / rho, 1 / p.n)) - Math.PI / 2;
    return [lat * 180 / Math.PI, p.lon0 + th / p.n * 180 / Math.PI];
  }

  // ---------------------------------------------------------------- view
  get W() { return this.canvas.clientWidth; }
  get H() { return this.canvas.clientHeight; }
  toScreen(x, y) { return [(x - this.cx) * this.scale + this.W / 2, this.H / 2 - (y - this.cy) * this.scale]; }
  toWorld(px, py) { return [(px - this.W / 2) / this.scale + this.cx, (this.H / 2 - py) / this.scale + this.cy]; }
  center(x, y, scale) { this.cx = x; this.cy = y; if (scale) this.scale = scale; this.redraw(); }

  setLines(lines) {
    this.lines = lines;
    this.paths = {};
    for (const [name, polys] of Object.entries(lines || {})) {
      const p = new Path2D();
      for (const a of polys) {
        p.moveTo(a[0], a[1]);
        for (let i = 2; i < a.length; i += 2) p.lineTo(a[i], a[i + 1]);
      }
      this.paths[name] = p;
    }
    this.redraw();
  }

  setRaster(r) { this.raster = r; this.redraw(); }
  setPPI(p) { this.ppi = p; this._ppiCache = null; this.redraw(); }

  // ---------------------------------------------------------------- map tiles (arhtmodelviewer/tiles.py)
  // The background: 'plain' (the dark map), 'osm' / 'osmdark' (OpenStreetMap, light or darkened here), 'sat'
  // (Esri World Imagery) or 'satlabels' (with roads and place names over the radar).  Web-Mercator tiles are
  // warped onto the Lambert plane piece by piece (each tile cut into n x n quads, each drawn with its own affine
  // map), so they line up with the county lines and the radar; a tile still loading is stood in for by the
  // nearest coarser one already here.  dim: 0..0.8 of darkening over the imagery, so the radar stands out.
  setBase(name, dim) {
    this.base = name || 'plain';
    if (dim !== undefined) this.baseDim = dim;
    this.redraw();
  }

  static BASES = {
    osm: { under: ['osm'], over: [], filter: 'none', attribution: '© OpenStreetMap contributors' },
    osmdark: { under: ['osm'], over: [], filter: 'invert(1) hue-rotate(180deg) brightness(0.9) contrast(0.85) saturate(0.6)',
               attribution: '© OpenStreetMap contributors' },
    sat: { under: ['sat'], over: [], filter: 'none',
           attribution: 'Imagery © Esri, Maxar, Earthstar Geographics, and the GIS User Community' },
    satlabels: { under: ['sat'], over: ['roads', 'places'], filter: 'none',
                 attribution: 'Imagery, roads and labels © Esri, Maxar, Earthstar Geographics, and the GIS User Community' },
  };

  _tile(src, z, x, y) {
    const T = this._tiles || (this._tiles = new Map());
    const key = `${src}/${z}/${x}/${y}`;
    let t = T.get(key);
    if (t) { T.delete(key); T.set(key, t); return t; }         // most recently used last
    t = { img: new Image(), ok: false };
    this._inflight = this._inflight || 0;
    if (this._inflight > 16) return null;                    // not now: asked again on a later frame
    this._inflight++;
    t.img.onload = () => { t.ok = true; this._inflight--; this.redraw(); };
    t.img.onerror = () => { t.bad = true; this._inflight--; };
    t.img.src = `/tiles/${src}/${z}/${x}/${y}`;
    T.set(key, t);
    while (T.size > 700) T.delete(T.keys().next().value);
    return t;
  }

  _tileLL(z, tx, ty) {             // tile coordinates (fractional) at zoom z -> [lat, lon]
    const n = 2 ** z;
    return [Math.atan(Math.sinh(Math.PI * (1 - 2 * ty / n))) * 180 / Math.PI, tx / n * 360 - 180];
  }

  _drawTileImage(g, dpr, img, z, tx, ty, span, sx, sy, ss) {
    // the part (sx, sy, ss px) of img that covers tile-space [tx, tx+span] x [ty, ty+span] at zoom z
    const nq = z < 6 ? 6 : z < 9 ? 3 : 2, d = span / nq, sd = ss / nq;
    for (let j = 0; j < nq; j++) for (let i = 0; i < nq; i++) {
      const p = (a, b) => { const [la, lo] = this._tileLL(z, tx + a * d, ty + b * d); return this.toScreen(...this.fwd(la, lo)); };
      const p00 = p(i, j), p10 = p(i + 1, j), p01 = p(i, j + 1);
      const ax = (p10[0] - p00[0]) / sd, ay = (p10[1] - p00[1]) / sd, bx = (p01[0] - p00[0]) / sd, by = (p01[1] - p00[1]) / sd;
      g.setTransform(dpr * ax, dpr * ay, dpr * bx, dpr * by, dpr * p00[0], dpr * p00[1]);
      g.drawImage(img, sx + i * sd, sy + j * sd, sd, sd, -0.3, -0.3, sd + 0.6, sd + 0.6);   // a hair of overlap: no seams
    }
  }

  _drawTiles(g, dpr, layers, filter) {
    if (!this.proj || !layers.length) return;
    const W = this.W, H = this.H;
    // the view's corners and edges in lat / lon, and the zoom whose pixels are about the screen's
    const pts = [];
    for (let a = 0; a <= 4; a++) for (let b = 0; b <= 4; b++) pts.push(this.inv(...this.toWorld(a * W / 4, b * H / 4)));
    const clat = this.inv(this.cx, this.cy)[0];
    const mpp = 1000 / this.scale / Math.min(dpr, 2);
    let z = Math.round(Math.log2(156543.03 * Math.cos(clat * Math.PI / 180) / mpp));
    z = Math.max(2, Math.min(18, z));
    const tileXY = (la, lo, zz) => { const n = 2 ** zz, lr = Math.max(-85, Math.min(85, la)) * Math.PI / 180;
      return [(lo + 180) / 360 * n, (1 - Math.log(Math.tan(lr) + 1 / Math.cos(lr)) / Math.PI) / 2 * n]; };
    let x0, x1, y0, y1;
    for (;;) {
      const xy = pts.map(([la, lo]) => tileXY(la, lo, z));
      x0 = Math.floor(Math.min(...xy.map(q => q[0]))); x1 = Math.floor(Math.max(...xy.map(q => q[0])));
      y0 = Math.floor(Math.min(...xy.map(q => q[1]))); y1 = Math.floor(Math.max(...xy.map(q => q[1])));
      if ((x1 - x0 + 1) * (y1 - y0 + 1) <= 160 || z <= 2) break;
      z--;
    }
    const n = 2 ** z;
    g.save();
    g.filter = filter || 'none';
    for (const src of layers) {
      for (let y = Math.max(0, y0); y <= Math.min(n - 1, y1); y++) for (let x = x0; x <= x1; x++) {
        const xx = ((x % n) + n) % n;
        const t = this._tile(src, z, xx, y);
        if (t && t.ok) { this._drawTileImage(g, dpr, t.img, z, x, y, 1, 0, 0, t.img.width); continue; }
        // a coarser tile already here stands in
        for (let up = 1; up <= 4 && z - up >= 0; up++) {
          const f = 2 ** up, px = Math.floor(xx / f), py = Math.floor(y / f);
          const k = this._tiles && this._tiles.get(`${src}/${z - up}/${px}/${py}`);
          if (k && k.ok) {
            const ss = k.img.width / f;
            this._drawTileImage(g, dpr, k.img, z, x, y, 1, (xx - px * f) * ss, (y - py * f) * ss, ss);
            break;
          }
        }
      }
    }
    g.restore();
  }

  // ---------------------------------------------------------------- input
  // Pointer events: mouse, pen and touch alike.  One pointer pans, draws a tool's box or path, or drags what
  // onPress grabbed; two touching fingers pinch to zoom and pan (and cancel a tool's drag).  A tap is a click,
  // two quick taps a double click.  shiftLatch (the map bar's Shift button on a touch screen) stands in for a
  // held Shift key.
  _bind() {
    const c = this.canvas, TOOLS = ['zone', 'fire', 'volume', 'tornado'];
    const PAINT = ['brush', 'coldbrush', 'inflowbrush'];     // tools that paint a stroke (or, the last two, click a spot)
    const pts = new Map();                                   // pointerId -> [px, py], the pointers down
    const local = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const ev = e => ({ shiftKey: e.shiftKey || !!this.shiftLatch, button: e.button, pointerType: e.pointerType });
    let lastTap = null, lastType = 'mouse';
    c.style.touchAction = 'none';
    c.addEventListener('wheel', e => {
      e.preventDefault();
      const [px, py] = local(e);
      this._zoomAt(px, py, Math.exp(-e.deltaY * 0.0015));
    }, { passive: false });
    const pinchStart = () => {
      const [[ax, ay], [bx, by]] = [...pts.values()];
      const mx = (ax + bx) / 2, my = (ay + by) / 2;
      this._pinch = { d: Math.hypot(bx - ax, by - ay) || 1, scale: this.scale, w: this.toWorld(mx, my) };
      this._drag = null;
      if (PAINT.includes(this.tool) || TOOLS.includes(this.tool)) this.redraw();     // drop the half-drawn box
    };
    c.addEventListener('pointerdown', e => {
      lastType = e.pointerType;
      try { c.setPointerCapture(e.pointerId); } catch (err) { /* already gone */ }
      const [px, py] = local(e);
      pts.set(e.pointerId, [px, py]);
      if (pts.size === 2 && !this._grab) { pinchStart(); return; }
      if (pts.size > 1) return;
      if (e.pointerType !== 'mouse' && this.onHover) this.onHover(...this.toWorld(px, py));   // a finger has no hover
      if (e.button === 0 && this.onPress) {
        const g = this.onPress(...this.toWorld(px, py), ev(e));
        if (g) { this._grab = g; e.preventDefault(); return; }
      }
      this._drag = { x: px, y: py, cx: this.cx, cy: this.cy, moved: false, slop: e.pointerType === 'mouse' ? 3 : 10 };
    });
    c.addEventListener('pointermove', e => {
      const [px, py] = local(e);
      if (pts.has(e.pointerId)) pts.set(e.pointerId, [px, py]);
      if (this._grab) { if (pts.has(e.pointerId)) this._grab.move(...this.toWorld(px, py)); return; }
      if (this._pinch) {
        if (pts.size < 2) return;
        const [[ax, ay], [bx, by]] = [...pts.values()], p = this._pinch;
        const mx = (ax + bx) / 2, my = (ay + by) / 2;
        this.scale = Math.min(200, Math.max(0.05, p.scale * Math.hypot(bx - ax, by - ay) / p.d));
        const [nx, ny] = this.toWorld(mx, my);
        this.cx += p.w[0] - nx; this.cy += p.w[1] - ny;
        this.redraw();
        return;
      }
      if (!this._drag && this.grabbable && e.pointerType === 'mouse') {
        c.style.cursor = this.grabbable(...this.toWorld(px, py)) ? 'move' : '';
      }
      const d = this._drag;
      if (d && pts.has(e.pointerId)) {
        if (Math.abs(px - d.x) + Math.abs(py - d.y) > d.slop) d.moved = true;
        if (TOOLS.includes(this.tool)) { d.ex = px; d.ey = py; this.redraw(); }
        else if (PAINT.includes(this.tool)) {
          d.path = d.path || [[d.x, d.y]];
          const [lx, ly] = d.path[d.path.length - 1];
          if (Math.hypot(px - lx, py - ly) > 4) { d.path.push([px, py]); this.redraw(); }
        }
        else if (d.moved) {
          this.cx = d.cx - (px - d.x) / this.scale;
          this.cy = d.cy + (py - d.y) / this.scale;
          this.redraw();
        }
      }
      if (px >= 0 && py >= 0 && px <= this.W && py <= this.H && this.onHover) {
        this.onHover(...this.toWorld(px, py));
      }
    });
    const up = (e, cancel) => {
      if (!pts.has(e.pointerId)) return;
      const [px, py] = local(e);
      pts.delete(e.pointerId);
      if (this._grab) {
        if (pts.size) return;
        const g = this._grab;
        this._grab = null;
        g.end(...this.toWorld(px, py));
        return;
      }
      if (this._pinch) {
        if (pts.size >= 2) { pinchStart(); return; }
        this._pinch = null;
        if (pts.size === 1) {                             // the other finger pans on, no click at the end
          const [[qx, qy]] = [...pts.values()];
          this._drag = { x: qx, y: qy, cx: this.cx, cy: this.cy, moved: true, slop: 10 };
        }
        return;
      }
      const d = this._drag;
      this._drag = null;
      if (!d || cancel) { if (d && (TOOLS.includes(this.tool) || PAINT.includes(this.tool))) this.redraw(); return; }
      if (PAINT.includes(this.tool) && d.moved && d.path && d.path.length > 1 && this.onDragPath) {
        this.onDragPath(d.path.map(([a, b]) => this.toWorld(a, b)));
        this.redraw();
      } else if ((this.tool === 'coldbrush' || this.tool === 'inflowbrush') && this.onDragPath) {      // a click: one spot
        this.onDragPath([this.toWorld(d.x, d.y)]);
        this.redraw();
      } else if (TOOLS.includes(this.tool) && d.moved && this.onDragRect) {
        const [x0, y0] = this.toWorld(d.x, d.y), [x1, y1] = this.toWorld(px, py);
        this.onDragRect(Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1));
        this.redraw();
      } else if (!d.moved && this.onClick) {
        this.onClick(...this.toWorld(px, py));
        if (e.pointerType !== 'mouse') {                  // a double tap: the touch screen's double click
          const now = performance.now();
          if (lastTap && now - lastTap.t < 350 && Math.hypot(px - lastTap.x, py - lastTap.y) < 30) {
            lastTap = null;
            if (this.onDblClick) this.onDblClick(...this.toWorld(px, py));
          } else lastTap = { t: now, x: px, y: py };
        }
      }
    };
    c.addEventListener('pointerup', e => up(e, false));
    c.addEventListener('pointercancel', e => up(e, true));
    c.addEventListener('dblclick', e => {
      e.preventDefault();
      if (lastType !== 'mouse') return;                   // a double tap was handled on its pointerup
      if (this.onDblClick) this.onDblClick(...this.toWorld(...local(e)));
    });
  }

  _zoomAt(px, py, f) {
    const [wx, wy] = this.toWorld(px, py);
    this.scale = Math.min(200, Math.max(0.05, this.scale * f));
    const [nx, ny] = this.toWorld(px, py);
    this.cx += wx - nx; this.cy += wy - ny;
    this.redraw();
  }


  // ---------------------------------------------------------------- drawing
  _draw() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = this.W, H = this.H;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
      c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    }
    const g = this.ctx;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0b0e13'; g.fillRect(0, 0, W, H);
    const s = this.scale, ox = W / 2 - this.cx * s, oy = H / 2 + this.cy * s;
    const base = MapView.BASES[this.base];
    if (base) {
      this._drawTiles(g, dpr, base.under, base.filter);
      const dim = this.baseDim ?? (this.base === 'osm' ? 0 : 0.25);
      if (dim > 0) { g.setTransform(dpr, 0, 0, dpr, 0, 0); g.fillStyle = `rgba(11,14,19,${dim})`; g.fillRect(0, 0, W, H); }
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    // world (km) -> screen: x' = s x + ox, y' = -s y + oy
    if (!base && this.paths && this.paths.lakes) {
      g.save(); g.setTransform(dpr * s, 0, 0, -dpr * s, dpr * ox, dpr * oy);
      g.lineWidth = 0.8 / s; g.strokeStyle = '#1f3550'; g.stroke(this.paths.lakes); g.restore();
    }
    // grid products
    if (this.raster) {
      // bg: the product's own colour everywhere outside the grids (the IR satellite's clear sky round a run's
      // storm patches), over the base map
      if (this.raster.bg) { g.setTransform(dpr, 0, 0, dpr, 0, 0); g.fillStyle = this.raster.bg; g.fillRect(0, 0, W, H); }
      // filled contours (raster.gl): every screen pixel interpolated on the GPU (GridGL); without WebGL 2 the
      // patches' own canvases, made the first time they are needed (forecast.js filledCanvas)
      let cv = null;
      if (this.raster.gl) {
        if (this._gridGL === undefined) this._gridGL = GridGL.create();
        cv = this._gridGL && this._gridGL.draw(this.raster, this, dpr);
        if (!cv && this._gridGL && this._gridGL.lost) this._gridGL = null;
      }
      if (cv) {
        g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(cv, 0, 0); g.restore();
      } else {
        g.save(); g.setTransform(dpr * s, 0, 0, -dpr * s, dpr * ox, dpr * oy);
        g.imageSmoothingEnabled = !!this.raster.smooth;
        for (const p of this.raster.patches) {
          if (!p.canvas && p.makeCanvas) p.canvas = p.makeCanvas();
          if (!p.canvas) continue;
          // image row 0 is the patch's south edge; the y-flip puts it at the bottom
          g.drawImage(p.canvas, p.x0, p.y0, p.x1 - p.x0, p.y1 - p.y0);
        }
        g.restore();
      }
    }
    if (this.ppi) this._drawPPI(g, dpr);
    if (base && base.over.length) { this._drawTiles(g, dpr, base.over, 'none'); g.setTransform(dpr, 0, 0, dpr, 0, 0); }
    // map lines
    if (this.paths) {
      g.save(); g.setTransform(dpr * s, 0, 0, -dpr * s, dpr * ox, dpr * oy);
      g.lineJoin = 'round';
      if (this.showCounties && s > 0.9 && this.paths.counties) {
        g.lineWidth = 0.6 / s; g.strokeStyle = s > 3 ? '#4a5568' : '#343d4b'; g.stroke(this.paths.counties);
      }
      if (this.paths.coast) { g.lineWidth = 1.0 / s; g.strokeStyle = '#6f87a8'; g.stroke(this.paths.coast); }
      if (this.paths.states) { g.lineWidth = 1.3 / s; g.strokeStyle = '#a3afc0'; g.stroke(this.paths.states); }
      if (this.paths.borders) { g.lineWidth = 1.6 / s; g.strokeStyle = '#c8cfda'; g.stroke(this.paths.borders); }
      g.restore();
    }
    if (this.overlay) { g.save(); this.overlay(g, this); g.restore(); }
    if (base) {                    // the tiles' attribution, as their terms ask
      g.save(); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.font = '10px Segoe UI, sans-serif';
      const tw = g.measureText(base.attribution).width + 10;
      g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(W - tw, H - 15, tw, 15);
      g.fillStyle = '#d8dee8'; g.fillText(base.attribution, W - tw + 5, H - 4); g.restore();
    }
    // hodograph brush stroke being painted: as wide as the brush
    if (this._drag && (this.tool === 'brush' || this.tool === 'coldbrush' || this.tool === 'inflowbrush') && this._drag.path) {
      g.save(); g.strokeStyle = this.tool === 'coldbrush' ? 'rgba(96,165,250,.45)' : this.tool === 'inflowbrush' ? 'rgba(74,222,128,.45)' : 'rgba(167,139,250,.45)'; g.lineCap = 'round'; g.lineJoin = 'round';
      g.lineWidth = Math.max(4, 2 * (this.brushKm || 30) * this.scale);
      g.beginPath(); this._drag.path.forEach(([a, b], i) => i ? g.lineTo(a, b) : g.moveTo(a, b)); g.stroke(); g.restore();
    }
    // zone drag preview
    if (this._drag && (this.tool === 'zone' || this.tool === 'fire' || this.tool === 'volume' || this.tool === 'tornado') && this._drag.ex !== undefined) {
      const d = this._drag;
      g.strokeStyle = '#f2b84b'; g.setLineDash([5, 4]); g.lineWidth = 1.5;
      g.strokeRect(Math.min(d.x, d.ex), Math.min(d.y, d.ey), Math.abs(d.ex - d.x), Math.abs(d.ey - d.y));
      g.setLineDash([]);
    }
  }

  // Polar radar data -> screen pixels: each pixel shows the gate it falls in (its radial by
  // azimuth, its gate by slant range).  Smooth: each pixel's value interpolated between the 4
  // nearest gates (radials x range), like GR2Analyst's smoothing; gates without data drop out,
  // and a pixel with fewer than 2 of them takes the nearest gate.  The codes are linear in the
  // value, so interpolating them is.  On the GPU (PPIGL) at full resolution on every redraw;
  // without WebGL 2 the JavaScript path below, at half resolution when zoomed out, cached per view.
  _drawPPI(g, dpr) {
    if (this._ppiGL === undefined) this._ppiGL = PPIGL.create();
    if (this._ppiGL) {
      const cv = this._ppiGL.draw(this.ppi, this, dpr);
      if (cv) {
        g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.imageSmoothingEnabled = false;
        g.drawImage(cv, 0, 0); g.restore();
        return;
      }
      if (this._ppiGL.lost) this._ppiGL = null;      // context lost or failed: JavaScript from now on
    }
    this._drawPPICPU(g, dpr);
  }

  _drawPPICPU(g, dpr) {
    const P = this.ppi, m = P.meta;
    const W = this.W, H = this.H;
    const key = [this.cx, this.cy, this.scale, W, H, !!P.smooth].join(',');
    if (!this._ppiCache || this._ppiCache.key !== key) {
      const step = this.scale > 6 ? 1 : 2;
      const w = Math.ceil(W / step), h = Math.ceil(H / step);
      const cv = this._ppiCache && this._ppiCache.canvas.width === w && this._ppiCache.canvas.height === h
        ? this._ppiCache.canvas : Object.assign(document.createElement('canvas'), { width: w, height: h });
      const cg = cv.getContext('2d');
      const img = cg.createImageData(w, h);
      const px = img.data, lut = P.lut, codes = P.codes;
      const rx = m.x / 1000, ry = m.y / 1000;
      const nrad = m.nrad, ng = m.ngate, first = m.first / 1000, gate = m.gate / 1000;
      const cosE = Math.cos(m.elev * Math.PI / 180), daz = 360 / nrad, conv = m.conv || 0;
      const rmax = first + gate * ng;
      for (let j = 0; j < h; j++) {
        const wy = (H / 2 - (j + 0.5) * step) / this.scale + this.cy - ry;
        for (let i = 0; i < w; i++) {
          const wx = ((i + 0.5) * step - W / 2) / this.scale + this.cx - rx;
          const sgr = Math.sqrt(wx * wx + wy * wy);
          if (sgr > rmax) continue;
          const r = sgr / cosE;
          const gi = Math.floor((r - first) / gate + 0.5);
          if (gi < 0 || gi >= ng) continue;
          let az = Math.atan2(wx, wy) * 57.29578 + conv;
          if (az < 0) az += 360; if (az >= 360) az -= 360;
          const ri = Math.floor(az / daz) % nrad;
          let code = codes[ri * ng + gi];
          if (P.smooth && code !== 1) {    // RF gates (code 1) stay RF
            // gate centres at first + k*gate, radial centres at (k + 0.5)*daz
            const fg = (r - first) / gate, fa = az / daz - 0.5;
            const g0 = Math.floor(fg), a0 = Math.floor(fa), tg = fg - g0, ta = fa - a0;
            let sum = 0, wsum = 0, n = 0;
            for (let da = 0; da < 2; da++) {
              const rr = ((a0 + da) % nrad + nrad) % nrad;
              for (let dg = 0; dg < 2; dg++) {
                const gg = g0 + dg;
                if (gg < 0 || gg >= ng) continue;
                const c = codes[rr * ng + gg];
                if (c < 2) continue;
                const wgt = (da ? ta : 1 - ta) * (dg ? tg : 1 - tg);
                sum += wgt * c; wsum += wgt; n++;
              }
            }
            if (n >= 2 && wsum > 0) code = Math.max(2, Math.min(255, Math.round(sum / wsum)));
          }
          if (!code) continue;
          const o = (j * w + i) * 4, q = code * 4;
          px[o] = lut[q]; px[o + 1] = lut[q + 1]; px[o + 2] = lut[q + 2]; px[o + 3] = lut[q + 3];
        }
      }
      cg.putImageData(img, 0, 0);
      this._ppiCache = { key, canvas: cv, step };
    }
    g.save();
    g.imageSmoothingEnabled = this._ppiCache.step > 1;
    g.drawImage(this._ppiCache.canvas, 0, 0, W, H);
    g.restore();
  }
}

// The PPI on the GPU (WebGL 2): the gate codes are an integer texture (radials x gates) and the
// colour table a 256 x 1 one, uploaded when they change; a fragment shader does MapView._drawPPICPU's
// lookup for every device pixel, so a pan or zoom is one draw.  Same gate, azimuth and smoothing
// rules (and the same 57.29578 deg/rad); float32 arithmetic can pick the neighbouring gate exactly on
// a gate or radial boundary.  draw() returns its canvas, or null when it cannot draw (then the
// JavaScript path does; ``lost`` marks a lost or failed context, never retried).
const PPI_VERTEX = `#version 300 es
in vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }`;

const PPI_FRAGMENT = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D codes;
uniform highp sampler2D lut;
uniform int nrad, ng, smoothing;
uniform float dpr, scale, first, gate, cosE, daz, conv, rmax;
uniform vec2 halfView, origin;        // CSS px; the view centre less the radar (km)
out vec4 color;
int at(int ri, int gi) { return int(texelFetch(codes, ivec2(gi, ri), 0).r); }
void main() {
  vec2 css = gl_FragCoord.xy / dpr;   // y up from the bottom edge
  float wx = (css.x - halfView.x) / scale + origin.x;
  float wy = (css.y - halfView.y) / scale + origin.y;
  float sgr = sqrt(wx * wx + wy * wy);
  if (sgr > rmax) discard;
  float r = sgr / cosE;
  int gi = int(floor((r - first) / gate + 0.5));
  if (gi < 0 || gi >= ng) discard;
  float az = atan(wx, wy) * 57.29578 + conv;
  if (az < 0.0) az += 360.0;
  if (az >= 360.0) az -= 360.0;
  int ri = int(floor(az / daz)) % nrad;
  int code = at(ri, gi);
  if (smoothing == 1 && code != 1) {  // RF gates (code 1) stay RF
    float fg = (r - first) / gate, fa = az / daz - 0.5;
    int g0 = int(floor(fg)), a0 = int(floor(fa));
    float tg = fg - float(g0), ta = fa - float(a0);
    float sum = 0.0, wsum = 0.0;
    int n = 0;
    for (int da = 0; da < 2; da++) {
      int rr = a0 + da;
      if (rr < 0) rr += nrad;
      if (rr >= nrad) rr -= nrad;
      for (int dg = 0; dg < 2; dg++) {
        int gg = g0 + dg;
        if (gg < 0 || gg >= ng) continue;
        int c = at(rr, gg);
        if (c < 2) continue;
        float w = (da == 1 ? ta : 1.0 - ta) * (dg == 1 ? tg : 1.0 - tg);
        sum += w * float(c); wsum += w; n++;
      }
    }
    if (n >= 2 && wsum > 0.0) code = clamp(int(floor(sum / wsum + 0.5)), 2, 255);
  }
  if (code == 0) discard;
  vec4 c = texelFetch(lut, ivec2(code, 0), 0);
  color = vec4(c.rgb * c.a, c.a);     // the canvas is premultiplied
}`;

class PPIGL {
  static create() {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2', { premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: false });
      return gl ? new PPIGL(canvas, gl) : null;
    } catch (e) {
      console.warn('radar view: WebGL 2 unavailable, using the JavaScript renderer', e);
      return null;
    }
  }

  constructor(canvas, gl) {
    this.canvas = canvas; this.gl = gl; this.lost = false;
    this.codes = null; this.lut = null; this.shape = '';
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.lost = true; });
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, PPI_VERTEX], [gl.FRAGMENT_SHADER, PPI_FRAGMENT]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('PPI shader: ' + gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('PPI shader: ' + gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = {};
    for (const k of ['codes', 'lut', 'nrad', 'ng', 'smoothing', 'dpr', 'scale', 'first', 'gate', 'cosE', 'daz',
      'conv', 'rmax', 'halfView', 'origin']) this.u[k] = gl.getUniformLocation(prog, k);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);   // one big triangle
    const loc = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.texCodes = gl.createTexture(); this.texLut = gl.createTexture();
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  }

  _upload(unit, tex, internal, w, h, format, data) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.UNSIGNED_BYTE, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
  }

  draw(P, view, dpr) {
    const gl = this.gl, m = P.meta;
    if (this.lost || gl.isContextLost()) { this.lost = true; return null; }
    if (m.nrad > this.maxTex || m.ngate > this.maxTex || P.codes.length < m.nrad * m.ngate) return null;
    try {
      const W = view.W, H = view.H, w = Math.round(W * dpr), h = Math.round(H * dpr);
      if (!w || !h) return null;
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      gl.useProgram(this.prog);
      const bytes = a => (a instanceof Uint8Array ? a : new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
      const shape = `${m.nrad}x${m.ngate}`;
      if (this.codes !== P.codes || this.shape !== shape) {
        this._upload(0, this.texCodes, gl.R8UI, m.ngate, m.nrad, gl.RED_INTEGER, bytes(P.codes).subarray(0, m.nrad * m.ngate));
        this.codes = P.codes; this.shape = shape;
      }
      if (this.lut !== P.lut) {
        this._upload(1, this.texLut, gl.RGBA8, 256, 1, gl.RGBA, bytes(P.lut).subarray(0, 1024));
        this.lut = P.lut;
      }
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texCodes);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.texLut);
      const u = this.u;
      gl.uniform1i(u.codes, 0); gl.uniform1i(u.lut, 1);
      gl.uniform1i(u.nrad, m.nrad); gl.uniform1i(u.ng, m.ngate); gl.uniform1i(u.smoothing, P.smooth ? 1 : 0);
      gl.uniform1f(u.dpr, w / W); gl.uniform1f(u.scale, view.scale);
      gl.uniform1f(u.first, m.first / 1000); gl.uniform1f(u.gate, m.gate / 1000);
      gl.uniform1f(u.cosE, Math.cos(m.elev * Math.PI / 180)); gl.uniform1f(u.daz, 360 / m.nrad);
      gl.uniform1f(u.conv, m.conv || 0); gl.uniform1f(u.rmax, m.first / 1000 + m.gate / 1000 * m.ngate);
      gl.uniform2f(u.halfView, W / 2, H / 2);
      gl.uniform2f(u.origin, view.cx - m.x / 1000, view.cy - m.y / 1000);   // in doubles here, small in the shader
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL error');
      return this.canvas;
    } catch (e) {
      console.warn('radar view: WebGL drawing failed, using the JavaScript renderer', e);
      this.lost = true;
      return null;
    }
  }
}

// The smooth grid products on the GPU: each screen pixel samples a patch's 8-bit codes at its own place,
// as Hurricane Sandbox's map does (its gl.js) -- bicubic (Catmull-Rom) in value space (codes are linear in the
// value), held within the 4 nearest cells so it never rings past them; next to no data (code 0) the edge is a
// smooth curve too (bicubic below), not the cells' squares;
// zoomed out past a cell a pixel, up to 4 x 4 samples a pixel are averaged.  Then the colour: the band's (the
// palette at the band's lower edge, raster.gl.band wide) or, with no bands, blended between the two codes round
// the value.  draw() returns its canvas, or null when it cannot (``lost``: never again; the CPU canvases then).
const GRID_VERTEX = `#version 300 es
in vec2 aCorner;
uniform vec4 uRect;          // the patch, world km: x0, y0, x1, y1
uniform vec4 uView;          // cx, cy (km), clip units per km in x and y
out vec2 vWorld;
void main() {
  vWorld = mix(uRect.xy, uRect.zw, aCorner);
  gl_Position = vec4((vWorld - uView.xy) * uView.zw, 0.0, 1.0);
}`;

const GRID_FRAGMENT = `#version 300 es
precision highp float; precision highp int;
in vec2 vWorld;
out vec4 outColor;
uniform vec4 uRect;
uniform ivec2 uN;
uniform sampler2D uCodes, uLut;
uniform vec2 uCodec;         // (scale, offset): value = (code - offset) / scale
uniform float uBand;         // value units a band; 0: no bands
uniform bool uZeroLow;       // code 0 is the low end (true) or no data (false)
uniform int uSS;             // samples a side per pixel
uniform float uPix;          // km per device pixel

float code(ivec2 ij) { ij = clamp(ij, ivec2(0), uN - 1); return floor(texelFetch(uCodes, ij, 0).r * 255.0 + 0.5); }
// cubic B-spline weights at t: smooth (C2) and positive, so the value is a weighted mean of the 4 x 4 cells --
// never outside their range, no overshoot to cut off.  It does not pass through every cell's value (a lone
// cell's peak is eased), which is what rounds the contours: an interpolating cubic (Catmull-Rom, PCHIP) has to
// hold each cell's value at its centre and leaves the grid's squares in the field
vec4 bspline(float t) {
  float t2 = t * t, t3 = t2 * t, s = 1.0 - t;
  return vec4(s * s * s, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) / 6.0;
}
// the value at u (cells): the B-spline over the 4 x 4 cells round it.  Code 0 is mostly "below the range" (no
// echo, no rain, no helicity): with uZeroLow it is blended as the low value it is, so an echo fades out along a
// smooth curve where the palette goes clear.  Without (the SST: 0 is land; a velocity's 0: no echo) it is no data:
// the value is the B-spline mean of the data cells alone (the codes' B-spline, no data as 0, over the data / no data
// flags' B-spline m), and a pixel has data where m >= 0.5.  Both are smooth, so the edge is round and the values
// near it have no seams (gaps filled per pixel from its 4 nearest cells jumped at each cell's middle: squares)
float interp(vec2 u) {
  vec2 f = floor(u), t = u - f;
  ivec2 i = ivec2(f);
  float c[16];
  for (int b = 0; b < 4; b++) for (int a = 0; a < 4; a++) c[b * 4 + a] = code(i + ivec2(a - 1, b - 1));
  vec4 wx = bspline(t.x), wy = bspline(t.y);
  vec4 r = vec4(dot(wx, vec4(c[0], c[1], c[2], c[3])), dot(wx, vec4(c[4], c[5], c[6], c[7])),
                dot(wx, vec4(c[8], c[9], c[10], c[11])), dot(wx, vec4(c[12], c[13], c[14], c[15])));
  float v = dot(wy, r);
  if (!uZeroLow) {
    vec4 h = vec4(dot(wx, step(0.5, vec4(c[0], c[1], c[2], c[3]))), dot(wx, step(0.5, vec4(c[4], c[5], c[6], c[7]))),
                  dot(wx, step(0.5, vec4(c[8], c[9], c[10], c[11]))), dot(wx, step(0.5, vec4(c[12], c[13], c[14], c[15]))));
    float m = dot(wy, h);
    if (m < 0.5) return 0.0;
    v /= m;
  }
  return v;
}
// zoomed out (a cell under a pixel, several samples a pixel): bilinear is as good there and a quarter the fetches
float bilinear(vec2 u) {
  vec2 f = floor(u), t = u - f;
  ivec2 i = ivec2(f);
  float a = code(i), b = code(i + ivec2(1, 0)), c = code(i + ivec2(0, 1)), d = code(i + ivec2(1, 1));
  float v = mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
  if (!uZeroLow) {                       // the data cells' own mean, as interp's
    float m = mix(mix(step(0.5, a), step(0.5, b), t.x), mix(step(0.5, c), step(0.5, d), t.x), t.y);
    if (m < 0.5) return 0.0;
    v /= m;
  }
  return v;
}
vec4 lutAt(int k) { vec4 c = texelFetch(uLut, ivec2(clamp(k, 0, 255), 0), 0); return vec4(c.rgb * c.a, c.a); }   // 0: clear
vec4 shade(vec2 w) {
  vec2 u = (w - uRect.xy) / (uRect.zw - uRect.xy) * vec2(uN) - 0.5;
  float v = uSS > 1 ? bilinear(u) : interp(u);
  if (v <= 0.0 || (!uZeroLow && v < 0.5)) return vec4(0.0);
  if (uBand > 0.0) {
    float x = (v - uCodec.y) / uCodec.x;
    return lutAt(int(floor((floor(x / uBand + 1e-4) * uBand) * uCodec.x + uCodec.y + 0.5)));
  }
  float f = floor(v);
  return mix(lutAt(int(f)), lutAt(int(f) + 1), v - f);
}
void main() {
  vec4 sum = vec4(0.0);
  float k = 1.0 / float(uSS);
  for (int b = 0; b < 4; b++) {
    if (b >= uSS) break;
    for (int a = 0; a < 4; a++) {
      if (a >= uSS) break;
      sum += shade(vWorld + (vec2(a, b) + 0.5 - 0.5 * float(uSS)) * k * uPix);
    }
  }
  outColor = sum * k * k;
  if (outColor.a <= 0.0) discard;
}`;

// patches of one cell size as one grid over their extent (gaps: code 0), coarsest first, the rest in their own
// order (nests after parents): a field kept in tiles (the run totals and run-max swaths' 64-cell tiles) is then
// interpolated across its seams instead of each tile on its own, and drawn in one go
function mosaicCodes(list, maxTex = 4096) {
  const groups = new Map();
  for (const p of list) {
    const key = ((p.x1 - p.x0) / p.nx).toPrecision(6);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(p);
  }
  const out = [];
  for (const [key, g] of [...groups].sort((a, b) => b[0] - a[0])) {
    if (g.length === 1) { out.push(g[0]); continue; }
    const cx = +key, cy = (g[0].y1 - g[0].y0) / g[0].ny;
    const x0 = Math.min(...g.map(p => p.x0)), y0 = Math.min(...g.map(p => p.y0));
    const nx = Math.round((Math.max(...g.map(p => p.x1)) - x0) / cx), ny = Math.round((Math.max(...g.map(p => p.y1)) - y0) / cy);
    if (nx > maxTex || ny > maxTex || nx * ny > 64e6) { out.push(...g); continue; }
    const codes = new Uint8Array(nx * ny);
    for (const p of g) {
      const oi = Math.round((p.x0 - x0) / cx), oj = Math.round((p.y0 - y0) / cy);
      for (let j = 0; j < p.ny; j++) codes.set(p.codes.subarray(j * p.nx, (j + 1) * p.nx), (oj + j) * nx + oi);
    }
    out.push({ x0, y0, x1: x0 + nx * cx, y1: y0 + ny * cy, nx, ny, codes });
  }
  return out;
}

class GridGL {
  static create() {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2', { premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: false });
      return gl ? new GridGL(canvas, gl) : null;
    } catch (e) {
      console.warn('filled contours: WebGL 2 unavailable, drawing them in JavaScript', e);
      return null;
    }
  }

  constructor(canvas, gl) {
    this.canvas = canvas; this.gl = gl; this.lost = false;
    this.raster = null; this.texs = [];
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.lost = true; });
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, GRID_VERTEX], [gl.FRAGMENT_SHADER, GRID_FRAGMENT]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('grid shader: ' + gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    }
    gl.bindAttribLocation(prog, 0, 'aCorner');
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error('grid shader: ' + gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = {};
    for (const k of ['uRect', 'uView', 'uN', 'uCodes', 'uLut', 'uCodec', 'uBand', 'uZeroLow', 'uSS', 'uPix']) this.u[k] = gl.getUniformLocation(prog, k);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.lut = gl.createTexture();
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  }

  _texture(tex, internal, w, h, format, data) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.UNSIGNED_BYTE, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return tex;
  }

  // the raster's code and colour textures, made once per raster (a new frame or product is a new raster)
  _upload(R) {
    const gl = this.gl;
    if (this.raster === R) return;
    for (const t of this.texs) gl.deleteTexture(t);
    gl.activeTexture(gl.TEXTURE0);
    this.patches = mosaicCodes(R.patches, this.maxTex);
    this.texs = this.patches.map(p => this._texture(gl.createTexture(), gl.R8, p.nx, p.ny, gl.RED,
      p.codes instanceof Uint8Array ? p.codes : Uint8Array.from(p.codes)));
    const lut = R.gl.lut;
    gl.activeTexture(gl.TEXTURE1);
    this._texture(this.lut, gl.RGBA8, 256, 1, gl.RGBA, new Uint8Array(lut.buffer, lut.byteOffset, 1024));
    this.raster = R;
  }

  draw(R, view, dpr) {
    const gl = this.gl;
    if (this.lost || gl.isContextLost()) { this.lost = true; return null; }
    if (R.patches.some(p => p.nx > this.maxTex || p.ny > this.maxTex || !p.codes)) return null;
    try {
      const W = view.W, H = view.H, w = Math.round(W * dpr), h = Math.round(H * dpr), s = view.scale;
      if (!w || !h) return null;
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      gl.useProgram(this.prog);
      this._upload(R);
      const u = this.u;
      gl.uniform1i(u.uCodes, 0); gl.uniform1i(u.uLut, 1);
      gl.uniform4f(u.uView, view.cx, view.cy, 2 * s / W, 2 * s / H);
      gl.uniform1f(u.uPix, 1 / (s * w / W));
      gl.uniform2f(u.uCodec, R.gl.scale, R.gl.offset);
      gl.uniform1f(u.uBand, R.gl.band || 0);
      gl.uniform1i(u.uZeroLow, R.gl.zeroLow === false ? 0 : 1);
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);    // nests over their parents
      gl.bindVertexArray(this.vao);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.lut);
      this.patches.forEach((p, k) => {
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texs[k]);
        gl.uniform2i(u.uN, p.nx, p.ny);
        const cellPx = (p.x1 - p.x0) / p.nx * s * w / W;               // device pixels a cell
        gl.uniform1i(u.uSS, Math.min(4, Math.max(1, Math.ceil(1 / cellPx))));
        gl.uniform4f(u.uRect, p.x0, p.y0, p.x1, p.y1);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      });
      if (gl.getError() !== gl.NO_ERROR) throw new Error('WebGL error');
      return this.canvas;
    } catch (e) {
      console.warn('filled contours: WebGL drawing failed, drawing them in JavaScript', e);
      this.lost = true;
      return null;
    }
  }
}

window.MapView = MapView;

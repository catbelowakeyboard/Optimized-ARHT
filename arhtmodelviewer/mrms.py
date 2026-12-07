"""MRMS-style mosaic of a run: the model as the real radar network would see it, with no radar added to the run.

The model's own products (cref, ref1km) read every model level at the model's resolution.  NOAA's MRMS gets its
picture from the WSR-88Ds, and that sampling is what this models:

* each column is seen by the site whose 0.5 deg beam passes lowest over it (geo.radar_sites: WSR-88D and the
  world's other S and C band radars, out to REACH);
* a beam is ~1 deg wide (radar.BEAMWIDTH).  Its five sub-beams, weighted by the two-way antenna pattern
  (radar.SUB_OFFSETS, radar.TWO_WAY, as the run's own radars sample), average linear Z over a layer as thick as
  range x beamwidth, and across the beam the echo is smoothed as wide: sharp near a site, soft 200 km out;
* the composite is the strongest of VCP 212's 14 tilts, not of the model's levels: echo between far tilts is
  missed, and near a site nothing above 19.5 deg is seen (the cone of silence);
* the mosaic is on MRMS's 0.01 deg latitude-longitude grid: each map cell shows the 0.01 deg cell it lies in, so a
  nest's 250 m cells show ~1 km blocks;
* QC'd: echo under FLOOR dBZ is dropped.

Not modelled: beam blockage, clutter, noise, the bright band, the minutes between a volume's tilts, MRMS's 2-min
cadence.  Velocity (mrmsvel) is the reflectivity-weighted wind of the same lowest beam in one direction everywhere
(+ = air moving left, west, on the map), broadened the same way, where that beam has echo.
"""
from __future__ import annotations

import math

import numpy as np

from . import geo
from .radar import BEAMWIDTH, KE_RE, SUB_OFFSETS, TWO_WAY

REACH = 460000.0               # m: a site's reflectivity reach
TOWER = 20.0                   # m: antenna above the site's ground
FLOOR = 5.0                    # dBZ: QC'd mosaic, weaker echo dropped (velocity needs echo too)
TYPES = (1, 4, 5)              # WSR-88D, other S band, C band (TDWRs are not in the mosaic)
NOT_IN_MOSAIC = frozenset({"KOUN", "KCRI"})   # NSSL's research radar and the ROC's test unit (not operational)
TILTS = (0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5)     # VCP 212, deg
GRID_DEG = 0.01                # MRMS's latitude-longitude spacing
SIGMAS = (0.0, 1.0, 2.0, 4.0, 8.0)   # cells: the broadening's blur steps (interpolated between)
_BW = math.radians(BEAMWIDTH)
_SITES = {}

NAMES = ("mrmsref", "mrmsbase", "mrmsvel")


def sites(proj, terrain) -> np.ndarray:
    """(n, 3) float64 for the network's sites on the run's map: x, y (m) and the antenna's height above the model's
    zero (terrain's ground under the site + TOWER).  Cached per map and terrain."""
    key = (proj.lat0, proj.lon0, proj.n)
    got = _SITES.get(key)
    if got is None or got[0] is not terrain:
        s = [r for r in geo.radar_sites() if r["type"] in TYPES and r["icao"] not in NOT_IN_MOSAIC]
        x, y = proj.fwd([r["lat"] for r in s], [r["lon"] for r in s]) if s else (np.zeros(0), np.zeros(0))
        g = terrain.height(x, y) if terrain is not None and len(x) else np.zeros(len(x))
        got = _SITES[key] = (terrain, np.column_stack([x, y, np.asarray(g, np.float64) + TOWER]))
    return got[1]


def beam_height(r, elev: float):
    """The 4/3-earth beam's height (m) above its antenna at slant range r (m), elevation elev (rad):
    sqrt(r^2 + ke^2 + 2 r ke sin e) - ke, without the cancellation."""
    import cupy as cp
    s = math.sin(elev)
    return (r * r + 2.0 * r * KE_RE * s) / (cp.sqrt(r * r + KE_RE * KE_RE + 2.0 * r * KE_RE * s) + KE_RE)


class Geometry:
    """One patch's view from the network (on the device): ``r`` the slant range (m) to the site seeing each column
    (NaN where none reaches), ``h0`` that site's antenna above the model's zero, ``hg`` the ground under the column
    (None without terrain), ``pick`` the flat index of the cell at the centre of each cell's 0.01 deg MRMS cell."""

    def __init__(self, patch, proj):
        import cupy as cp
        env = patch.env
        dx, ny, nx = env.grid.dx, patch.rect.ny, patch.rect.nx
        x0, y0 = patch.world_x0(), patch.world_y0()
        self.ztop = float(env.z_w[-1])
        s = sites(proj, getattr(env, "terrain", None))
        if len(s):                                  # only the sites that reach the patch
            cx, cy = np.clip(s[:, 0], x0, x0 + nx * dx), np.clip(s[:, 1], y0, y0 + ny * dx)
            s = s[np.hypot(s[:, 0] - cx, s[:, 1] - cy) <= REACH]
        x = x0 + (cp.arange(nx, dtype=cp.float64) + .5) * dx
        y = y0 + (cp.arange(ny, dtype=cp.float64)[:, None] + .5) * dx
        low = cp.full((ny, nx), cp.inf)
        self.r = cp.full((ny, nx), cp.nan)
        self.h0 = cp.zeros((ny, nx))
        for sx, sy, h0 in s:
            r = cp.hypot(x - sx, y - sy)
            h = cp.where(r <= REACH, beam_height(r, math.radians(TILTS[0])) + h0, cp.inf)
            better = h < low
            low = cp.where(better, h, low)
            self.r = cp.where(better, r, self.r)
            self.h0 = cp.where(better, h0, self.h0)
        ground = getattr(patch.state, "ht", None) if getattr(env, "terrain", None) is not None else None
        self.hg = cp.asarray(ground, dtype=cp.float64) if ground is not None else None
        self.pick = _latlon_pick(proj, x0, y0, dx, nx, ny)

    def level(self, elev: float):
        """(ny, nx) height on the model's flat levels (env.z_h; terrain squeezes them, as radar.py's sampler) of the
        beam at elevation elev (rad) over each column; NaN where no site reaches.  Under the ground: the ground."""
        import cupy as cp
        hm = beam_height(self.r, elev) + self.h0
        if self.hg is None:
            return hm
        return cp.maximum(hm - self.hg, 0.0) / (1.0 - self.hg / self.ztop)


def _latlon_pick(proj, x0, y0, dx, nx, ny):
    """(ny * nx,) flat index of the patch cell under the centre of each cell's 0.01 deg latitude-longitude cell."""
    import cupy as cp
    x = x0 + (cp.arange(nx, dtype=cp.float64) + .5) * dx
    y = y0 + (cp.arange(ny, dtype=cp.float64)[:, None] + .5) * dx
    x, y = cp.broadcast_to(x, (ny, nx)), cp.broadcast_to(y, (ny, nx))
    R, n, F, rho0 = geo.R_EARTH, proj.n, proj.F, proj.rho0
    sign = 1.0 if n > 0 else -1.0
    rho = sign * cp.hypot(x, rho0 - y)
    th = cp.arctan2(sign * x, sign * (rho0 - y))
    lat = cp.degrees(2 * cp.arctan((R * F / rho) ** (1.0 / n)) - np.pi / 2)
    lon = proj.lon0 + cp.degrees(th / n)
    lat_c = (cp.floor(lat / GRID_DEG) + 0.5) * GRID_DEG
    lon_c = (cp.floor(lon / GRID_DEG) + 0.5) * GRID_DEG
    dlon = (lon_c - proj.lon0 + 180.0) % 360.0 - 180.0             # geo.Lambert.fwd, on the device
    rr = R * F / cp.tan(np.pi / 4 + cp.radians(lat_c) / 2) ** n
    t = n * cp.radians(dlon)
    xc, yc = rr * cp.sin(t), rho0 - rr * cp.cos(t)
    i = cp.clip(cp.floor((xc - x0) / dx), 0, nx - 1).astype(cp.int64)
    j = cp.clip(cp.floor((yc - y0) / dx), 0, ny - 1).astype(cp.int64)
    return (j * nx + i).ravel()


def geometry(patch, proj) -> Geometry:
    """The patch's Geometry, kept while the patch, the map and the patch's place stay the same."""
    key = (patch.world_x0(), patch.world_y0(), patch.rect.nx, patch.rect.ny, patch.env.grid.dx,
           proj.lat0, proj.lon0, proj.n)
    got = getattr(patch, "_mrms", None)
    if got is not None and got[0] == key:
        return got[1]
    g = Geometry(patch, proj)
    try:
        patch._mrms = (key, g)
    except AttributeError:                 # a patch type that takes no new attributes: no cache
        pass
    return g


def at_level(a, zh, level):
    """(nz, ny, nx) ``a`` at each column's height ``level`` (ny, nx) on the levels ``zh``, linear."""
    import cupy as cp
    k = cp.clip(cp.searchsorted(zh, cp.nan_to_num(level, nan=0.0)) - 1, 0, len(zh) - 2)
    z0, z1 = zh[k], zh[k + 1]
    t = cp.clip((level - z0) / (z1 - z0), 0.0, 1.0)
    a0 = cp.take_along_axis(a, k[None], 0)[0]
    a1 = cp.take_along_axis(a, (k + 1)[None], 0)[0]
    return a0 * (1 - t) + a1 * t


def beam(g: Geometry, zh, elev: float, Z, V=None):
    """The beam at elevation elev (rad) over each column: its mean linear Z over the five sub-beams (two-way
    weights), and with ``V`` the Z-weighted mean of V (a radar's velocity is the echo-weighted mean).  A sub-beam
    above the model top sees no echo; NaN where no site reaches."""
    import cupy as cp
    num = den = vnum = 0.0
    for off in SUB_OFFSETS:
        w = math.exp(-TWO_WAY * off * off)
        lv = g.level(elev + off * _BW)
        inside = lv <= zh[-1]
        z = cp.where(inside, at_level(Z, zh, lv), 0.0)
        num = num + w * z
        den = den + w
        if V is not None:
            vnum = vnum + w * z * cp.where(inside, at_level(V, zh, lv), 0.0)
    zm = cp.where(cp.isfinite(g.r), num / den, cp.nan)
    if V is None:
        return zm
    return zm, cp.where(num > 0, vnum / cp.where(num > 0, num, 1.0), 0.0)


_SAMPLE_SRC = r"""
// One column per thread: every tilt's beam (its sub-beams, two-way weights) on the model's levels, as beam() does
// with whole-grid array operations.  zb / ub: the lowest tilt's mean Z and Z-weighted u; zc: the strongest tilt.
extern "C" __global__
void mrms_sample(const float* dbz, const float* u, int has_u, int nz, int ny, int nx, double mu,
                 const double* zh, const double* r, const double* h0, const double* hg, int has_hg, double ztop,
                 const double* tilts, int ntilt, const double* off, const double* wgt, int nsub,
                 double bw, double ke, double* zb, double* ub, double* zc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= nx) return;
    int c = j * nx + i;
    double rr = r[c];
    if (!isfinite(rr)) { zb[c] = nan(""); ub[c] = 0.0; zc[c] = nan(""); return; }
    double g = has_hg ? hg[c] : 0.0, top = zh[nz - 1], wsum = 0.0, best = 0.0;
    for (int s = 0; s < nsub; ++s) wsum += wgt[s];
    size_t plane = (size_t)ny * nx;
    for (int t = 0; t < ntilt; ++t) {
        double num = 0.0, vnum = 0.0;
        for (int s = 0; s < nsub; ++s) {
            double sn = sin(tilts[t] + off[s] * bw);
            double hm = (rr * rr + 2.0 * rr * ke * sn) / (sqrt(rr * rr + ke * ke + 2.0 * rr * ke * sn) + ke) + h0[c];
            double lv = has_hg ? fmax(hm - g, 0.0) / (1.0 - g / ztop) : hm;
            if (!(lv <= top)) continue;                   // above the model: no echo there
            int lo = 0, hi = nz;                          // numpy's searchsorted (left)
            while (lo < hi) { int m = (lo + hi) >> 1; if (zh[m] < lv) lo = m + 1; else hi = m; }
            int k = lo - 1;
            k = k < 0 ? 0 : (k > nz - 2 ? nz - 2 : k);
            double tt = (lv - zh[k]) / (zh[k + 1] - zh[k]);
            tt = tt < 0.0 ? 0.0 : (tt > 1.0 ? 1.0 : tt);
            size_t a = (size_t)k * plane + c;
            double z = (double)exp10f(dbz[a] * 0.1f) * (1.0 - tt) + (double)exp10f(dbz[a + plane] * 0.1f) * tt;
            num += wgt[s] * z;
            if (t == 0 && has_u) {
                size_t b = ((size_t)k * ny + j) * (nx + 1) + i, b1 = b + (size_t)ny * (nx + 1);
                double u0 = 0.5 * ((double)u[b] + u[b + 1]) + mu, u1 = 0.5 * ((double)u[b1] + u[b1 + 1]) + mu;
                vnum += wgt[s] * z * (u0 * (1.0 - tt) + u1 * tt);
            }
        }
        double zm = num / wsum;
        if (t == 0) { zb[c] = zm; ub[c] = num > 0.0 ? vnum / num : 0.0; }
        best = fmax(best, zm);
    }
    zc[c] = best;
}
"""
_SAMPLE = None


def sample(g: Geometry, zh, dbz, u=None, mu: float = 0.0):
    """(zb, ub, zc) on the device: the lowest tilt's mean linear Z and its Z-weighted cell-centre u (+ ``mu``), and
    the strongest tilt's mean Z (NaN where no site reaches).  One kernel on the GPU (each column walks its own tilts
    and sub-beams); on the CPU backend, beam() over the whole grid."""
    import cupy as cp
    from . import backend
    nz = dbz.shape[0]
    if backend.is_cpu():
        Z = (10.0 ** (dbz / 10.0)).astype(cp.float32)
        if u is not None:
            uc = 0.5 * (u[:nz, :, 1:] + u[:nz, :, :-1]) + mu
            zb, ub = beam(g, zh, math.radians(TILTS[0]), Z, uc)
        else:
            zb, ub = beam(g, zh, math.radians(TILTS[0]), Z), cp.zeros(g.r.shape)
        zc = None
        for e in TILTS:
            z = cp.nan_to_num(beam(g, zh, math.radians(e), Z), nan=0.0)
            zc = z if zc is None else cp.maximum(zc, z)
        return zb, ub, cp.where(cp.isfinite(g.r), zc, cp.nan)
    global _SAMPLE
    if _SAMPLE is None:
        _SAMPLE = cp.RawKernel(_SAMPLE_SRC, "mrms_sample", options=("--std=c++14",))
    ny, nx = g.r.shape
    d = cp.ascontiguousarray(dbz, dtype=cp.float32)
    uu = cp.ascontiguousarray(u[:nz], dtype=cp.float32) if u is not None else None
    f64 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
    zb, ub, zc = (cp.empty((ny, nx)) for _ in range(3))
    hg = g.hg if g.hg is not None else g.r
    _SAMPLE(((nx + 127) // 128, ny), (128,),
            (d, uu if uu is not None else d, np.int32(uu is not None), np.int32(nz), np.int32(ny), np.int32(nx), np.float64(mu),
             f64(zh), f64(g.r), f64(g.h0), f64(hg), np.int32(g.hg is not None), np.float64(g.ztop),
             f64([math.radians(e) for e in TILTS]), np.int32(len(TILTS)), f64(SUB_OFFSETS),
             f64([math.exp(-TWO_WAY * o * o) for o in SUB_OFFSETS]), np.int32(len(SUB_OFFSETS)),
             np.float64(_BW), np.float64(KE_RE), zb, ub, zc))
    return zb, ub, zc


def broaden(g: Geometry, a, dx: float):
    """``a`` (ny, nx) smoothed across the beam: a Gaussian as wide as the beam at each column's range
    (sigma = range x beamwidth / 2.355, the half-power width), stepped through SIGMAS and interpolated between."""
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter
    if getattr(g, "_sig_dx", None) != dx:          # once per geometry: the widths and the widest (a host read)
        g._sig = cp.nan_to_num(g.r * _BW / 2.355 / dx, nan=0.0)
        g._sig_top, g._sig_dx = (float(g._sig.max()) if g._sig.size else 0.0), dx
    sig, top = g._sig, g._sig_top
    out = a
    prev_s, prev_b = SIGMAS[0], a
    for s in SIGMAS[1:]:
        if prev_s >= top:
            break
        b = gaussian_filter(a, s, mode="nearest")
        t = cp.clip((sig - prev_s) / (s - prev_s), 0.0, 1.0)
        out = cp.where(sig > prev_s, prev_b * (1 - t) + b * t, out)     # past s: b, until the next step
        prev_s, prev_b = s, b
    return out


def fields(patch, dbz, proj, want) -> dict:
    """{name: (value, mask)} on the device for the wanted MRMS products (NAMES) of one patch, from its reflectivity
    ``dbz`` (nz, ny, nx); products.patch_products encodes them."""
    import cupy as cp
    env, st = patch.env, patch.state
    g = geometry(patch, proj)
    nz = dbz.shape[0]
    zh = cp.asarray(np.asarray(env.z_h[:nz]), dtype=cp.float64)
    dx = env.grid.dx
    seen = cp.isfinite(g.r).ravel()[g.pick].reshape(g.r.shape)
    out = {}

    def dbz_of(z):
        return 10.0 * cp.log10(cp.maximum(z, 1e-10))

    def mosaic(a):                         # onto the 0.01 deg cells
        return a.ravel()[g.pick].reshape(a.shape)

    zb, ub, zc = sample(g, zh, dbz, st.u if "mrmsvel" in want else None, env.motion[0])
    if "mrmsbase" in want or "mrmsvel" in want:
        zb = cp.nan_to_num(zb, nan=0.0)
        zbb = broaden(g, zb, dx)
        base = mosaic(dbz_of(zbb))
        has = seen & (base >= FLOOR)
        if "mrmsbase" in want:
            out["mrmsbase"] = (base, has)
        if "mrmsvel" in want:
            # + is air moving left on the map (grid west); the beam's Z-weighted wind, broadened the same way
            vel = broaden(g, zb * ub, dx) / cp.maximum(zbb, 1e-10)
            out["mrmsvel"] = (mosaic(-vel), has)
    if "mrmsref" in want:
        comp = mosaic(dbz_of(broaden(g, cp.nan_to_num(zc, nan=0.0), dx)))
        out["mrmsref"] = (comp, seen & (comp >= FLOOR))
    return out

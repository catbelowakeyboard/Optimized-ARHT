"""EF wind swaths, a more robust rating and the path metrics of a tornado track.

Pure NumPy (no GPU, no radar import): the same code runs live in the simulation (the map's and the 3-D view's
swaths), on a saved run's state.json (survey.py, the KML / GeoJSON exports) and in the tests.

A track point is [t, x, y, EF, wind, vrot, cc] (Simulation.tornado_tracks; x, y in metres on the run's projection)
with up to two more entries when the run measured them: the vortex's radius of maximum wind ``rmw`` (m) and its
pressure deficit ``dp`` (hPa, negative).

Swath: each stretch of the track gets a wind profile -- a modified Rankine vortex, solid-body rotation inside the
radius of maximum wind and a power-law decay outside (DECAY) -- and the translation adds to the wind on the right of
the motion and takes from it on the left (TRANS_SURFACE of the forward speed reaches the ground).  The half-width
of each EF level, on each side, is the radius at which that profile falls to the level's 3-s gust (EF0 29 m/s ...
EF5 89 m/s).  The levels are nested: the EF0 polygon is the whole damage path, EF1 inside it, and so on up to the
tornado's rating.  The peak wind of every point is the wind its EF rating stands for (``wind_in_ef``), so the
swath and the rating are one thing.

Rating: ``composite_ef`` is the map's Vrot rating (radar.ef_estimate) raised, never lowered, by what a resolved
tornado-zoom grid and its pressure deficit show; ``robust_ef`` rates a track at the highest EF that two
consecutive points hold (one noisy sweep no longer sets a tornado's EF); ``confidence`` says how much evidence
stands behind it."""
from __future__ import annotations

import math

import numpy as np

KT = 1.943844
MPH = 2.23694
EF_WIND = (29.0, 38.0, 49.0, 60.0, 74.0, 89.0)            # m/s, 3-s gust: EF0 .. EF5 lower bounds (radar.EF_WIND)
EF_WIND_TOP = 112.0                                       # m/s: EF5 stops here
EF_VROT_KT = (20.0, 33.0, 42.0, 52.0, 63.0, 74.0)         # kt of 0.5 deg Vrot (radar.EF_VROT_KT)
EF_MPH = {0: (65, 85), 1: (86, 110), 2: (111, 135), 3: (136, 165), 4: (166, 200), 5: (201, 250)}
EF_RGB = {0: (127, 220, 255), 1: (60, 207, 122), 2: (245, 211, 58), 3: (242, 145, 58), 4: (232, 65, 60),
          5: (193, 58, 232)}
EF_DAMAGE = {
    0: "Light: shingles and gutters damaged, branches broken, shallow-rooted trees pushed over.",
    1: "Moderate: roof surfaces peeled off, mobile homes overturned, garage doors collapsed.",
    2: "Considerable: roofs torn off well-built houses, mobile homes destroyed, large trees snapped or uprooted.",
    3: "Severe: whole storeys of well-built houses destroyed, large buildings badly damaged, trains overturned.",
    4: "Devastating: well-built houses levelled, weak foundations blown away, cars thrown.",
    5: "Incredible: strong frame houses swept from their foundations, steel-reinforced structures badly damaged.",
}
TDS_CC = 0.80
TDS_STRONG_CC = 0.60

DECAY = 1.5              # exponent of the wind's fall with radius outside the radius of maximum wind (calibrated to NWS mean path widths)
TRANS_SURFACE = 0.45     # share of the forward speed that reaches the ground winds (friction)
RMW_DEFAULT = (55.0, 110.0)    # m: the core radius of a tornado with no measured one, 55 + 110 x strength (radar.TORNADO_CORE)
HW_MAX = 2500.0          # m: no swath half-width beyond this
STEP = 100.0             # m between resampled track points
RING_TOL = 3.0           # m: ring simplification
TAPER = 450.0            # m: a swath's width eases in over its first and last stretch (touchdown and lifting are narrow)
CAP_N = 10                # points on each rounded end of a swath
CHAIKIN = 3


# ----------------------------------------------------------------------------- rating
def band(v, edges=EF_WIND) -> int:
    """EF band (0-5, -1 below EF0) of ``v``."""
    if v is None:
        return -1
    return max([k for k, e in enumerate(edges) if v >= e], default=-1)


def wind_from_vrot(vrot_ms: float) -> float:
    """The 3-s gust (m/s) a 0.5 deg Vrot (m/s) stands for: the Vrot bands of radar.EF_VROT_KT against the EF
    wind bands, linearly between them."""
    kt = float(vrot_ms) * KT + 1e-6
    xs = [0.0, *EF_VROT_KT]
    ys = [0.0, *EF_WIND]
    if kt >= xs[-1]:
        return ys[-1] + (kt - xs[-1]) * 1.35
    return float(np.interp(kt, xs, ys))


def wind_from_dp(dp_hpa: float, rho: float = 1.15) -> float:
    """Cyclostrophic wind (m/s) a pressure deficit of dp hPa (negative) holds: dp = rho v^2 for a Rankine vortex."""
    return math.sqrt(max(-float(dp_hpa), 0.0) * 100.0 / rho)


def wind_in_ef(ef: int, wind: float | None) -> float:
    """``wind`` (m/s) held within EF ``ef``'s range (the wind a rating stands for)."""
    ef = int(min(max(ef, 0), 5))
    lo = EF_WIND[ef]
    hi = EF_WIND[ef + 1] - 0.05 if ef < 5 else EF_WIND_TOP
    return float(min(max(wind if wind is not None else lo, lo), hi))


def composite_ef(wind: float | None, vrot: float | None, cc: float | None, zoom_wind: float | None = None,
                 dp: float | None = None, resolved: bool = False) -> int:
    """The map's rating (Vrot, else the model's wind; a debris signature's CC drop a floor of EF1 / EF2; EF3 at most
    without one) raised, never lowered, by a tornado-zoom grid that resolves the vortex: its ground-relative peak
    wind (``zoom_wind``) and pressure deficit (``dp``, hPa, negative) each count for 40% of the equivalent wind when
    they are above the radar's.  Without them it is radar.ef_estimate exactly.  ``resolved``: a tornado its grid resolves
    (radar.find_vortex_tornadoes) is rated on the model's own peak ground-relative wind, like a damage survey (as
    radar.ef_estimate does)."""
    if resolved and wind is not None:
        return min(band(wind), 5)
    resolved = False
    if vrot is not None:
        eq = wind_from_vrot(vrot)
    else:
        eq = float(wind) if wind is not None else None
    if eq is not None:
        for w in (zoom_wind, wind_from_dp(dp) if dp is not None and dp <= -8.0 else None):
            if w is not None and w > eq:
                eq = max(eq, 0.6 * eq + 0.4 * w)
                resolved = True
    est = band(eq) if eq is not None else -1
    if cc is not None and cc < TDS_CC:
        est = max(est, 1 if cc >= TDS_STRONG_CC else 2)
    elif not (resolved and est >= 4):
        est = min(est, 3)
    return min(est, 5)


def robust_ef(efs, min_run: int = 2) -> int:
    """The highest EF held by ``min_run`` consecutive points (the whole track when it has fewer points)."""
    e = [max(int(v), 0) for v in efs]
    if not e:
        return 0
    if len(e) < min_run:
        return max(e)
    best = 0
    for lvl in range(max(e), 0, -1):
        run = 0
        for v in e:
            run = run + 1 if v >= lvl else 0
            if run >= min_run:
                best = lvl
                break
        if best:
            break
    return best


def confidence(pts) -> dict:
    """How much stands behind a track's rating: 0-100, a label, and the EF range it could be."""
    n = len(pts)
    if not n:
        return {"score": 0, "label": "low", "lo": 0, "hi": 0, "n": 0}
    f_v = sum(1 for p in pts if len(p) > 5 and p[5] is not None) / n
    f_cc = sum(1 for p in pts if len(p) > 6 and p[6] is not None) / n
    zoom = any(len(p) > 7 and p[7] is not None for p in pts)
    ef = robust_ef([p[3] for p in pts])
    ev = [band(wind_from_vrot(p[5])) for p in pts if len(p) > 5 and p[5] is not None]
    em = [band(p[4]) for p in pts if p[4] is not None]
    agree = bool(ev and em and abs(max(ev) - max(em)) <= 1)
    score = (25 if n >= 6 else 12 if n >= 3 else 0) + 30 * f_v + 15 * f_cc + (20 if zoom else 0) + (10 if agree else 0)
    score = int(round(min(score, 100)))
    label = "high" if score >= 70 else "medium" if score >= 45 else "low"
    return {"score": score, "label": label, "lo": max(ef - (0 if label == "high" else 1), 0),
            "hi": min(ef + (1 if label == "low" else 0), 5), "n": n}


# ----------------------------------------------------------------------------- geometry
def _chaikin(P: np.ndarray, A: np.ndarray, n: int = CHAIKIN):
    """Corner cutting of the track's points; the attributes ``A`` (n, k) follow as the same weighted means."""
    for _ in range(n):
        if len(P) < 3:
            break
        a, b = P[:-1], P[1:]
        Q = np.empty((2 * len(a) + 2, 2))
        B = np.empty((2 * len(a) + 2, A.shape[1]))
        Q[0], Q[-1] = P[0], P[-1]
        B[0], B[-1] = A[0], A[-1]
        Q[1:-1:2], Q[2:-1:2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
        B[1:-1:2], B[2:-1:2] = 0.75 * A[:-1] + 0.25 * A[1:], 0.25 * A[:-1] + 0.75 * A[1:]
        P, A = Q, B
    return P, A


def _resample(P: np.ndarray, A: np.ndarray, step: float):
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if d[-1] < 1e-6:
        return P[:1], A[:1], d[:1]
    n = max(int(math.ceil(d[-1] / step)), 1) + 1
    s = np.linspace(0.0, d[-1], n)
    Q = np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], axis=1)
    B = np.stack([np.interp(s, d, A[:, k]) for k in range(A.shape[1])], axis=1)
    return Q, B, s


def _smooth(a: np.ndarray, k: int = 2) -> np.ndarray:
    if len(a) < 3 or k < 1:
        return a
    pad = np.r_[np.repeat(a[:1], k), a, np.repeat(a[-1:], k)]
    return np.mean([pad[i:i + len(a)] for i in range(2 * k + 1)], axis=0)


def _dp(ring: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker simplification of a polyline / closed ring (iterative)."""
    n = len(ring)
    if n < 5:
        return ring
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = ring[a], ring[b]
        seg = q - p
        L = math.hypot(*seg)
        mid = ring[a + 1:b]
        d = (np.hypot(*(mid - p).T) if L < 1e-9 else np.abs(seg[0] * (mid[:, 1] - p[1]) - seg[1] * (mid[:, 0] - p[0])) / L)
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return ring[keep]


def area(ring) -> float:
    r = np.asarray(ring, float)
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def point_in_ring(px: np.ndarray, py: np.ndarray, ring) -> np.ndarray:
    """Even-odd test of points (arrays) against a ring (n, 2)."""
    r = np.asarray(ring, float)
    x0, y0 = r[:, 0], r[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    inside = np.zeros(px.shape, bool)
    for a, b, c, d in zip(x0, y0, x1, y1):
        if b == d:
            continue
        cond = ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b) + a)
        inside ^= cond
    return inside


def _half_widths(vmax, rmw, vt, level: float):
    """(left, right) half-widths (m) where the wind is at least ``level`` (m/s): arrays over the track's points.
    ``vmax`` is the strongest ground wind (the right side's); the vortex's own peak is that less the translation."""
    vt = np.asarray(vt, float)
    shift = TRANS_SURFACE * vt
    vr0 = np.maximum(vmax - shift, 0.5 * vmax)
    out = []
    for s in (-1.0, 1.0):                                    # left, right of the motion
        need = level - s * shift                              # what the vortex's own wind must supply on this side
        reached = vr0 > need
        r = rmw * (vr0 / np.maximum(need, 0.5)) ** (1.0 / DECAY)
        out.append(np.where(reached, np.minimum(r, HW_MAX), 0.0))
    left, right = out
    some = (left + right) > 0.0                               # the core damages both sides of the track
    return np.where(some, np.maximum(left, 0.35 * rmw), 0.0), np.where(some, np.maximum(right, 0.35 * rmw), 0.0)


def _round_ring(r: np.ndarray, n: int = 1) -> np.ndarray:
    """Corner cutting of a closed ring: no corners left in a swath's edge."""
    for _ in range(n):
        a, b = r, np.roll(r, -1, axis=0)
        q = np.empty((2 * len(r), 2))
        q[0::2], q[1::2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
        r = q
    return r


def _ring(P, T, hwl, hwr, a, b) -> np.ndarray:
    """The swath polygon of points a..b (inclusive): its left side, a rounded end, its right side back, a rounded start."""
    t = T[a:b + 1]
    n_l = np.stack([-t[:, 1], t[:, 0]], axis=1)             # left normal
    p = P[a:b + 1]
    hl, hr = hwl[a:b + 1], hwr[a:b + 1]
    left = p + n_l * hl[:, None]
    right = p - n_l * hr[:, None]

    def cap(c, tan, nl, h_l, h_r, forward):
        out = []
        for k in range(1, CAP_N):
            phi = math.pi * k / CAP_N
            hs = h_l * (1 + math.cos(phi)) / 2 + h_r * (1 - math.cos(phi)) / 2
            sgn = 1.0 if forward else -1.0
            out.append(c + math.cos(phi) * hs * (nl if forward else -nl) + sgn * math.sin(phi) * 0.5 * (h_l + h_r) * tan)
        return np.array(out) if out else np.zeros((0, 2))
    end = cap(p[-1], t[-1], n_l[-1], hl[-1], hr[-1], True)
    start = cap(p[0], t[0], n_l[0], hr[0], hl[0], False)
    # the start cap sweeps from the right side round the back to the left: its normals are the right's
    ring = np.vstack([left, end, right[::-1], start])
    if area(ring) < 0:
        ring = ring[::-1]
    ring = _round_ring(ring, 1)
    return _dp(np.vstack([ring, ring[:1]]), RING_TOL)[:-1]


def build(pts, step: float = STEP, cap: int | None = None) -> dict:
    """The swath of one track (``pts``: the tornado_tracks points, up to the time you want shown; ``cap``: the
    track's rated EF, which no point's EF may pass).

    {"ok": bool, "step": m, "center": [[x, y]...], "ef": [EF per centre point], "wind": [m/s], "hw0": [EF0 half-widths, m],
     "speed": [m/s], "levels": {ef: [ring, ...]}} with rings as [[x, y], ...] (CCW, metres)."""
    if len(pts) < 2:
        return {"ok": False, "levels": {}}
    t = np.array([p[0] for p in pts], float)
    P = np.array([(p[1], p[2]) for p in pts], float)
    efs = np.array([max(int(p[3]), 0) if cap is None else min(max(int(p[3]), 0), int(cap)) for p in pts], float)
    wind = np.array([wind_in_ef(int(e), p[4]) for e, p in zip(efs, pts)], float)
    rmw = np.array([float(p[8]) if len(p) > 8 and p[8] else np.nan for p in pts], float)
    dflt = RMW_DEFAULT[0] + RMW_DEFAULT[1] * np.clip((wind - 35.0) / 45.0, 0.0, 1.0)
    rmw = np.where(np.isfinite(rmw), np.clip(rmw, 8.0, 900.0), dflt)
    dtt = np.gradient(t) if len(t) > 1 else np.ones(1)
    dtt = np.where(dtt <= 0, 20.0, dtt)
    sp = np.hypot(*np.gradient(P, axis=0).T) / dtt
    A = np.stack([efs, wind, rmw, _smooth(np.minimum(sp, 45.0), 2), t], axis=1)
    Pc, A = _chaikin(P, A)
    Pr, A, s = _resample(Pc, A, step)
    if len(Pr) < 2:
        return {"ok": False, "levels": {}}
    T = np.gradient(Pr, axis=0)
    T /= np.maximum(np.hypot(*T.T), 1e-9)[:, None]
    ef_r, vmax, rm, vt = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
    # smooth edges: the wind and core radius ease from point to point (an EF step is not a cliff in the swath's width), but
    # the rated EF's own wind stays reached where it was
    orig = vmax.copy()
    vmax = 0.4 * orig + 0.6 * _smooth(orig, 4)
    if cap is not None:
        lvl = EF_WIND[int(cap)]
        vmax = np.maximum(vmax, np.where(orig >= lvl, lvl + 0.1, 0.0))
    rm = _smooth(rm, 4)
    sd = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Pr, axis=0).T))]
    ramp = np.clip(np.minimum(sd, sd[-1] - sd) / TAPER, 0.0, 1.0)
    taper = 0.35 + 0.65 * ramp * ramp * (3.0 - 2.0 * ramp)
    # curvature: the inside of a bend keeps its half-width under the radius of the bend
    ang = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    kappa = _smooth(np.gradient(ang) / max(step, 1e-6), 2)
    levels, hw0 = {}, None
    for e in range(0, 6):
        hl, hr = _half_widths(vmax, rm, vt, EF_WIND[e])
        lim = 0.85 / np.maximum(np.abs(kappa), 1e-9)
        hl = np.where(kappa > 0, np.minimum(hl, lim), hl) * taper
        hr = np.where(kappa < 0, np.minimum(hr, lim), hr) * taper
        if e == 0:
            hw0 = hl + hr
        on = (hl + hr) > 0.0
        rings, i = [], 0
        while i < len(on):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j > i:
                rings.append(_ring(Pr, T, hl, hr, i, j))
            i = j + 1
        if rings:
            levels[e] = rings
    return {"ok": True, "step": step, "center": Pr, "ef": ef_r, "wind": vmax, "hw0": hw0, "speed": vt,
            "t": A[:, 4], "levels": levels, "kappa": kappa}


def to_json(sw: dict, precision: int = 0) -> dict:
    """The swath for the page: rings as flat [x0, y0, x1, y1, ...] lists in metres (rounded)."""
    if not sw.get("ok"):
        return {}
    return {str(e): [np.round(np.asarray(r).ravel(), precision).astype(int).tolist() if precision == 0
                     else np.round(np.asarray(r).ravel(), precision).tolist() for r in rings]
            for e, rings in sw["levels"].items()}


# ----------------------------------------------------------------------------- metrics
def compass(dx: float, dy: float) -> str:
    return ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"][
        int(((math.degrees(math.atan2(dx, dy)) + 360) % 360 + 11.25) // 22.5) % 16]


def metrics(pts, sw: dict | None = None) -> dict:
    """Path metrics of a track: length, duration, forward speed, heading, widths, areas, rating evidence."""
    out = {"miles": 0.0, "minutes": 0.0, "speed_mph": None, "heading": "", "max_width_yd": None,
           "mean_width_yd": None, "width_at_peak_yd": None, "area_sqmi": 0.0, "area_by_ef": {}, "miles_by_ef": {},
           "dp_hpa": None, "rmw_m": None}
    if len(pts) < 2:
        return out
    sw = sw if sw is not None else build(pts)
    t = np.array([p[0] for p in pts], float)
    P = np.array([(p[1], p[2]) for p in pts], float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    out["miles"] = float(seg.sum() / 1609.344)
    out["minutes"] = float((t[-1] - t[0]) / 60.0)
    if t[-1] > t[0]:
        out["speed_mph"] = float(seg.sum() / (t[-1] - t[0]) * MPH)
    d = P[-1] - P[0]
    if math.hypot(*d) > 50.0:
        out["heading"] = f"{compass(-d[0], -d[1])} to {compass(d[0], d[1])}"       # from, to
    ef_seg = np.maximum(np.array([int(p[3]) for p in pts], int), 0)
    for e in range(6):
        m = float(seg[np.minimum(ef_seg[:-1], ef_seg[1:]) == e].sum() / 1609.344)
        if m > 0:
            out["miles_by_ef"][e] = round(m, 2)
    dps = [p[9] for p in pts if len(p) > 9 and p[9] is not None]
    rms = [p[8] for p in pts if len(p) > 8 and p[8]]
    out["dp_hpa"] = float(min(dps)) if dps else None
    out["rmw_m"] = float(np.median(rms)) if rms else None
    if sw.get("ok"):
        hw = sw["hw0"]
        if len(hw):
            out["max_width_yd"] = float(hw.max() * 1.09361)
            out["mean_width_yd"] = float(hw[hw > 0].mean() * 1.09361) if (hw > 0).any() else 0.0
            k = int(np.argmax(sw["wind"] + 1e-3 * np.arange(len(hw))))
            out["width_at_peak_yd"] = float(hw[k] * 1.09361)
        cum = {e: sum(abs(area(r)) for r in rings) for e, rings in sw["levels"].items()}     # m2 at or above EF e
        if cum:
            out["area_sqmi"] = float(cum.get(0, max(cum.values())) / 2589988.11)
            out["area_by_ef"] = {e: round((cum[e] - cum.get(e + 1, 0.0)) / 2589988.11, 3) for e in sorted(cum)}
    return out


def exposure(sw: dict, towns, step: int = 9) -> list:
    """Towns the swath crosses: ``towns`` [{name, state, pop, x, y, r}] (metres; r the town's radius): for each, the
    share of its disc inside each EF level, the highest EF at its centre and the people / homes that implies
    (the town's population spread evenly over its disc, 2.5 people a home)."""
    out = []
    if not sw.get("ok") or not sw["levels"]:
        return out
    allr = [r for rings in sw["levels"].values() for r in rings]
    lo = np.min([r.min(axis=0) for r in allr], axis=0)
    hi = np.max([r.max(axis=0) for r in allr], axis=0)
    g = np.linspace(-1.0, 1.0, step)
    gx, gy = np.meshgrid(g, g)
    disc = gx * gx + gy * gy <= 1.0
    for tw in towns:
        r = tw["r"]
        if not (lo[0] - r <= tw["x"] <= hi[0] + r and lo[1] - r <= tw["y"] <= hi[1] + r):
            continue
        px, py = tw["x"] + gx[disc] * r, tw["y"] + gy[disc] * r
        share = {}
        for e in sorted(sw["levels"]):
            ins = np.zeros(px.shape, bool)
            for ring in sw["levels"][e]:
                ins |= point_in_ring(px, py, ring)
            if ins.any():
                share[e] = float(ins.mean())
        if not share:
            continue
        top = max(share)
        centre = max([e for e, rings in sw["levels"].items()
                      if any(point_in_ring(np.array([tw["x"]]), np.array([tw["y"]]), ring)[0] for ring in rings)],
                     default=-1)
        pop = float(tw["pop"])
        out.append({"name": f"{tw['name']}, {tw['state']}", "pop": int(pop), "ef": top, "ef_centre": centre,
                    "share": round(share.get(0, max(share.values())), 3),
                    "people": int(round(pop * share.get(0, max(share.values())))),
                    "homes": int(round(pop * share.get(0, max(share.values())) / 2.5)),
                    "by_ef": {e: round(s, 3) for e, s in share.items()}})
    out.sort(key=lambda d: (-d["ef"], -d["people"]))
    return out


_CACHE: dict = {}


def swaths_json(tracks, t: float | None = None) -> list:
    """The page's swaths: [{id, ef, active, levels: {ef: [flat ring, ...]}}] for the run's ``tornado_tracks``, each up
    to model time ``t`` (None: all of it).  Cached by track, length and the EF it is capped to."""
    out = []
    for tr in tracks or []:
        pts = [p for p in tr.get("pts") or [] if t is None or p[0] <= t + 1.0]
        if len(pts) < 2:
            continue
        ef = robust_ef([p[3] for p in pts])
        key = (tr.get("id"), len(pts), ef, round(pts[-1][1]), round(pts[-1][2]))
        got = _CACHE.get(key)
        if got is None:
            got = to_json(build(pts, cap=ef))
            if len(_CACHE) > 400:
                _CACHE.clear()
            _CACHE[key] = got
        out.append({"id": tr.get("id"), "ef": ef, "active": bool(tr.get("active")) and t is None, "levels": got})
    return out

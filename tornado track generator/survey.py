"""The damage survey: rates a generated tornado the way a National Weather Service survey does.

A tornado's strength along its path (the model's own, minute by minute) is the "truth".  Damage indicators (DIs)
are placed along the path wherever land use and towns say there is something to damage; each one is damaged by
the wind it felt, as far as its own strength allows, and the survey records it.  The tornado's rating is its
strongest DI, and (E)FU when it hit nothing that could be rated.  Winds here are in mph.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class DOD:
    """One degree of damage of a DI: its official description and expected / lower / upper wind (mph)."""
    n: int
    text: str
    expected: float
    lower: float
    upper: float


def _dods(*rows) -> tuple[DOD, ...]:
    return tuple(DOD(i, text, exp, lo, hi) for i, (text, exp, lo, hi) in enumerate(rows, 1))


# The Enhanced Fujita scale's damage indicators and degrees of damage, transcribed from the official tables
# (Texas Tech University 2006, as published by the Storm Prediction Center: https://www.spc.noaa.gov/efscale/,
# the table images of indicators 1-4, 8, 10, 15, 21, 23, 24, 26-28).  The bounds of successive degrees are not
# always in order in the official tables (e.g. MHDW 9 and 10): they are kept as published.
DIS: dict[str, tuple[str, tuple[DOD, ...]]] = {
    "SBO": ("small barn or farm outbuilding", _dods(
        ("Threshold of visible damage", 62, 53, 78),
        ("Loss of wood or metal roof panels", 74, 61, 91),
        ("Collapse of doors", 83, 68, 102),
        ("Major loss of roof panels", 90, 78, 110),
        ("Uplift or collapse of roof structure", 93, 77, 114),
        ("Collapse of walls", 97, 81, 119),
        ("Overturning or sliding of entire structure", 99, 83, 118),
        ("Total destruction of building", 112, 94, 131))),
    "FR12": ("one- or two-family residence", _dods(
        ("Threshold of visible damage", 65, 53, 80),
        ("Loss of roof covering material (<20%), gutters and/or awning; loss of vinyl or metal siding", 79, 63, 97),
        ("Broken glass in doors and windows", 96, 79, 114),
        ("Uplift of roof deck and loss of significant roof covering material (>20%); collapse of chimney; "
         "garage doors collapse inward; failure of porch or carport", 97, 81, 116),
        ("Entire house shifts off foundation", 121, 103, 141),
        ("Large sections of roof structure removed; most walls remain standing", 122, 104, 142),
        ("Exterior walls collapsed", 132, 113, 153),
        ("Most walls collapsed, except small interior rooms", 152, 127, 178),
        ("All walls", 170, 142, 198),
        ("Destruction of engineered and/or well constructed residence; slab swept clean", 200, 165, 220))),
    "MHSW": ("single-wide manufactured home", _dods(
        ("Threshold of visible damage", 61, 51, 76),
        ("Loss of shingles or partial uplift of one-piece metal roof covering", 74, 61, 92),
        ("Unit slides off block piers but remains upright", 87, 72, 103),
        ("Complete uplift of roof; most walls remain standing", 89, 73, 112),
        ("Unit rolls on its side or upside down; remains essentially intact", 98, 84, 114),
        ("Destruction of roof and walls leaving floor and undercarriage in place", 105, 87, 123),
        ("Unit rolls or vaults; roof and walls separate from floor and undercarriage", 109, 96, 128),
        ("Undercarriage separates from unit; rolls, tumbles and is badly bent", 118, 101, 136),
        ("Complete destruction of unit; debris blown away", 127, 110, 148))),
    "MHDW": ("double-wide manufactured home", _dods(
        ("Threshold of visible damage", 61, 51, 76),
        ("Loss of shingles or other roof covering (<20%)", 76, 62, 88),
        ("Damaged porches or carports", 78, 67, 96),
        ("Broken windows", 83, 68, 95),
        ("Uplift of roof deck and loss of significant roof covering material (>20%)", 88, 75, 108),
        ("Complete uplift of roof; most walls remain standing", 93, 77, 110),
        ("Unit slides off CMU block piers", 94, 78, 109),
        ("Removal of entire roof structure leaving most walls standing", 97, 80, 117),
        ("Complete destruction of roof and walls leaving undercarriage in place", 113, 93, 131),
        ("Unit rolls, displaces or vaults", 114, 82, 130),
        ("Undercarriage separates from floor, rolls and tumbles, badly bent", 127, 109, 145),
        ("Complete destruction of unit; debris blows away", 134, 119, 154))),
    "SRB": ("small retail building", _dods(
        ("Threshold of visible damage", 65, 54, 81),
        ("Loss of roof covering (<20%)", 78, 65, 98),
        ("Broken glass in windows and doors", 86, 72, 103),
        ("Uplift of roof decking; significant loss of roof covering (>20%)", 98, 81, 119),
        ("Canopies or covered walkways destroyed", 98, 83, 114),
        ("Uplift or collapse of entire roof structure", 119, 101, 140),
        ("Collapse of exterior walls; closely spaced interior walls remain standing", 138, 120, 159),
        ("Total destruction of entire building", 167, 143, 193))),
    "SM": ("strip mall", _dods(
        ("Threshold of visible damage", 65, 54, 81),
        ("Uplift of roof covering at eaves and roof corners", 80, 66, 100),
        ("Broken windows or glass doors", 88, 72, 105),
        ("Uplift of roof decking", 101, 84, 122),
        ("Collapsed facade or parapet walls", 103, 85, 125),
        ("Covered walkways uplifted or collapsed", 103, 86, 125),
        ("Uplift or collapse of entire roof structure", 122, 103, 143),
        ("Collapse of exterior walls; closely spaced interior walls remain standing", 140, 117, 165),
        ("Complete destruction of all or a large section of building", 171, 147, 198))),
    "ES": ("elementary school", _dods(
        ("Threshold of visible damage", 65, 47, 80),
        ("Loss of roof covering (<20%)", 79, 66, 99),
        ("Broken windows", 87, 71, 106),
        ("Exterior door failures", 99, 85, 118),
        ("Uplift of some roof decking; significant loss of roofing material (>20%); loss of rooftop HVAC",
         101, 82, 121),
        ("Damage to or loss of wall cladding", 108, 92, 127),
        ("Uplift or collapse of roof structure", 125, 108, 148),
        ("Collapse of non-bearing walls", 139, 117, 162),
        ("Collapse of load-bearing walls", 153, 130, 180),
        ("Total destruction of a large section of building or entire building", 176, 152, 203))),
    "MBS": ("metal building", _dods(
        ("Threshold of visible damage", 67, 54, 83),
        ("Inward or outward collapse of overhead doors", 89, 75, 108),
        ("Metal roof or wall panels pulled from the building", 95, 78, 120),
        ("Column anchorage failed", 117, 96, 135),
        ("Buckling of roof purlins", 118, 95, 138),
        ("Failure of X-braces in the lateral load resisting system", 138, 118, 158),
        ("Progressive collapse of rigid frames", 143, 120, 168),
        ("Total destruction of building", 155, 132, 178))),
    "WHB": ("warehouse", _dods(
        ("Threshold of visible damage", 68, 55, 83),
        ("Loss of roofing material (<20%)", 83, 69, 105),
        ("Inward or outward collapse of overhead doors", 88, 75, 107),
        ("Uplift of roof deck; significant loss of roofing material (>20%); loss of rooftop HVAC equipment",
         103, 88, 122),
        ("Collapse of other non-bearing exterior walls", 114, 93, 126),
        ("Collapse of pre-cast concrete tilt-up panels", 124, 102, 144),
        ("Total destruction of a large section of building or entire building", 158, 131, 186))),
    "ETL": ("electrical transmission line", _dods(
        ("Threshold of visible damage", 83, 70, 98),
        ("Broken wood cross member", 99, 80, 114),
        ("Wood poles leaning", 108, 85, 130),
        ("Broken wood poles", 118, 98, 142),
        ("Broken or bent steel or concrete poles", 138, 115, 149),
        ("Collapsed metal truss towers", 141, 116, 165))),
    "FSP": ("free-standing pole", _dods(
        ("Threshold of visible damage", 81, 67, 100),
        ("Bent pole", 102, 85, 120),
        ("Collapsed pole", 118, 99, 138))),
    "TH": ("hardwood tree", _dods(
        ("Small limbs broken (up to 1\" diameter)", 60, 48, 72),
        ("Large branches broken (1\"-3\" diameter)", 74, 61, 88),
        ("Trees uprooted", 91, 76, 118),
        ("Trunks snapped", 110, 93, 134),
        ("Trees debarked with only stubs of largest branches remaining", 143, 123, 167))),
    "TS": ("softwood tree", _dods(
        ("Small limbs broken (up to 1\" diameter)", 60, 48, 72),
        ("Large branches broken (1\"-3\" diameter)", 75, 62, 88),
        ("Trees uprooted", 87, 73, 113),
        ("Trunks snapped", 104, 88, 128),
        ("Trees debarked with only stubs of largest branches remaining", 131, 112, 153))),
}

# (E)F scale 3-s gusts (mph): the lower bound of EF0 .. EF5; EF5's upper bound for interpolation only
EF_LOWER = (65, 86, 111, 136, 166, 201)
EF5_TOP = 230
# the NWS Damage Assessment Toolkit's DI colours, (E)FU (-1) to EF5
DI_COLORS = {-1: "#9c9c9c", 0: "#00ffc5", 1: "#55ff00", 2: "#ffff00", 3: "#e69800", 4: "#e60000", 5: "#a80084"}


def ef_of(mph: float) -> int:
    """The (E)F rating of a wind: 0 .. 5, -1 below EF0."""
    n = -1
    for ef, lo in enumerate(EF_LOWER):
        if mph >= lo:
            n = ef
    return n


def band(ef: int) -> tuple[float, float]:
    """An (E)F rating's wind range (mph): (65, 85) for EF0 .. (201, 230) for EF5."""
    hi = EF_LOWER[ef + 1] - 1 if ef < 5 else EF5_TOP
    return (EF_LOWER[ef], hi)


MPH = 2.23694                  # mph per m/s
# ------------------------------------------------------------------------------------- strength along the path
def _median3(e: list) -> list:
    """3-point running median (the ends kept): a one-sample blip in the rating goes."""
    return [e[0]] + [sorted(e[i - 1:i + 2])[1] for i in range(1, len(e) - 1)] + [e[-1]] if len(e) > 2 else list(e)


def profile(pts: list, model: dict | None, path_km: list, uh_ef: Callable[[list], int]) -> np.ndarray:
    """The tornado's true strength along its drawn path: rows (t, x m, y m, core wind mph).

    The model's own tornado (``model``: its state.json record): its 30-s EF values, smoothed, each placed in its
    band where the tornado's recorded wind sits in its peak band.  A UH-only tornado (``pts``: its UH points,
    (t, x, y, uh25, uh03, wind m/s); ``path_km``: its smooth drawn path): each point's EF by ``uh_ef``, smoothed,
    its own wind if inside that band (else the band's middle), spread along the path by distance."""
    if model is not None:
        q = model["pts"]
        top = int(model.get("ef", 0))
        efs = _median3([int(a[3]) if len(a) > 3 else top for a in q])
        lo, hi = band(max(0, min(5, top)))
        frac = min(max((float(model.get("wind") or 0.0) * MPH - lo) / (hi - lo), 0.0), 1.0)
        rows = []
        for a, e in zip(q, efs):
            l, h = band(max(0, min(5, e)))
            rows.append((float(a[0]), float(a[1]), float(a[2]), l + frac * (h - l)))
        return np.array(rows, dtype=float)
    efs = _median3([uh_ef([p]) for p in pts])
    cores = []
    for p, e in zip(pts, efs):
        l, h = band(max(0, min(5, e)))
        w = float(p[5]) * MPH
        cores.append(w if l <= w <= h else (l + h) / 2.0)
    t = np.array([float(p[0]) for p in pts])
    xy = np.asarray(path_km, dtype=float).reshape(-1, 2) * 1000.0
    if len(xy) == 0:
        xy = np.array([[float(p[1]), float(p[2])] for p in pts])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(1)
    tt = t[0] + (s / s[-1] if s[-1] > 0 else np.zeros_like(s)) * (t[-1] - t[0])
    core = np.interp(tt, t, cores)
    return np.column_stack([tt, xy[:, 0], xy[:, 1], core])


# ---------------------------------------------------------------------------- width and the wind across the path
# median path width (yd) of tornadoes by rating, from US climatology; interpolated within each rating's band
MEDIAN_WIDTH_YD = {0: 40, 1: 100, 2: 200, 3: 400, 4: 700, 5: 1000}
EF5_WIDTH_TOP = 1400
WIDTH_SIGMA = 0.5             # the per-tornado width factor's lognormal spread ...
WIDTH_CLIP = (0.35, 3.0)      # ... and its limits
WIDTH_WAVE = 0.25             # +- along the path, ...
WIDTH_WAVELENGTH = 5000.0     # ... over this many metres
CORE_FRAC = 0.2               # the core (full wind) is this share of the half-width; outside it the wind falls off


def _median_width(core: float) -> float:
    ef = ef_of(core)
    if ef < 0:
        return 0.0
    lo, hi = band(ef)
    w0 = MEDIAN_WIDTH_YD[ef]
    w1 = MEDIAN_WIDTH_YD[ef + 1] if ef < 5 else EF5_WIDTH_TOP
    f = min(max((core - lo) / (hi - lo), 0.0), 1.0)
    return w0 * (w1 / w0) ** f


def widths_yd(prof: np.ndarray, rng: random.Random) -> np.ndarray:
    """Path width (yd) at each profile point: climatology for its strength x one factor for the tornado x a slow
    wave along the path.  0 where the core is below EF0."""
    factor = min(max(math.exp(rng.gauss(0.0, WIDTH_SIGMA)), WIDTH_CLIP[0]), WIDTH_CLIP[1])
    phase = rng.uniform(0.0, 2.0 * math.pi)
    xy = prof[:, 1:3]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(1)
    wave = 1.0 + WIDTH_WAVE * np.sin(2.0 * math.pi * s / WIDTH_WAVELENGTH + phase)
    return np.array([_median_width(c) for c in prof[:, 3]]) * factor * wave


def felt_mph(core: float, dist_m: float, half_m: float) -> float:
    """The wind a point dist_m from the centreline felt (a modified Rankine vortex): the core's inside
    CORE_FRAC of the half-width, falling to EF0's 65 mph at the edge, 0 outside."""
    if half_m <= 0:
        return 0.0
    r = abs(dist_m) / half_m
    if r > 1.0:
        return 0.0
    g = 1.0 if r <= CORE_FRAC else (CORE_FRAC / r - CORE_FRAC) / (1.0 - CORE_FRAC)
    return 65.0 + (core - 65.0) * g


# ------------------------------------------------------------------------------------------------- the survey
# surveyed points per km2 by what the land is (MODIS land use, arhtmodelviewer.landcover)
DENSITY = {"urban": 120, "forest": 30, "wooded": 18, "crop": 6, "grass": 3, "sparse": 1, "water": 0}
GROUP = {13: "urban", 1: "forest", 2: "forest", 3: "forest", 4: "forest", 5: "forest", 8: "wooded", 14: "wooded",
         12: "crop", 9: "crop", 10: "grass", 6: "sparse", 7: "sparse", 11: "sparse", 16: "sparse", 18: "sparse",
         19: "sparse", 20: "sparse", 15: "water", 17: "water", 21: "water"}     # anything else (unknown): crop
NEEDLELEAF = {1, 3}            # forests of softwood trees
TOWN_DENSITY = 150             # in a town or CDP, out to its radius ...
TOWN_RADIUS_KM = 0.6           # ... TOWN_RADIUS_KM x (pop / 1000) ** TOWN_RADIUS_EXP, at least TOWN_MIN_KM
TOWN_RADIUS_EXP = 0.4
TOWN_MIN_KM = 0.3
HAMLET_DENSITY = 25            # around a named hamlet ...
HAMLET_KM = 0.3                # ... out to this
SCHOOL_POP = 2000              # an elementary school only in towns this big
SCHOOL_WEIGHT = 2
_BUILT = {"FR12": 60, "MHSW": 6, "MHDW": 4, "SRB": 8, "SM": 4, "MBS": 6, "WHB": 4, "FSP": 8}
_OPEN = {"SBO": 35, "FR12": 20, "MHSW": 12, "MHDW": 5, "FSP": 23, "ETL": 5}
MIX = {                        # what the surveyed points are, by setting (weights)
    "town": _BUILT, "urban": _BUILT,
    "forest": {"TH": 70, "FR12": 10, "FSP": 10, "SBO": 10},
    "wooded": {"TH": 50, "FR12": 20, "MHSW": 8, "SBO": 12, "FSP": 10},
    "crop": _OPEN, "grass": _OPEN,
    "sparse": {"SBO": 40, "FSP": 50, "FR12": 10},
    "hamlet": {"FR12": 45, "MHSW": 15, "SBO": 30, "FSP": 10},
}
MAX_DI = 300                   # per tornado: all EF2+ and rating points kept, a sample of the rest
MIN_RECORD_MPH = 65.0          # a recorded DI is at least EF0


def _along(xy: np.ndarray, s_cum: np.ndarray, s: np.ndarray):
    """Positions and unit normals at arc lengths s along the polyline xy (2+ points)."""
    i = np.clip(np.searchsorted(s_cum, s, side="right") - 1, 0, len(xy) - 2)
    seg = xy[i + 1] - xy[i]
    ln = np.hypot(seg[:, 0], seg[:, 1])
    ln[ln == 0] = 1.0
    tang = seg / ln[:, None]
    return xy[i] + ((s - s_cum[i]) / ln)[:, None] * seg, np.column_stack([-tang[:, 1], tang[:, 0]])


def _candidates(xy, s_cum, half, gen):
    """Points spread uniformly over the damage corridor at the highest density any land gets:
    (positions, arc length, signed offset, local half-width)."""
    hmax = float(half.max())
    dmax = max(max(DENSITY.values()), TOWN_DENSITY, HAMLET_DENSITY) / 1e6          # per m2
    length = float(s_cum[-1])
    if length > 0:      # in the rectangle (arc length, offset), kept inside the local half-width
        n = gen.poisson(length * 2.0 * hmax * dmax)
        s, off = gen.uniform(0.0, length, n), gen.uniform(-hmax, hmax, n)
        hw = np.interp(s, s_cum, half)
        k = np.abs(off) <= hw
        s, off, hw = s[k], off[k], hw[k]
        pos, nrm = _along(xy, s_cum, s)
        return pos + off[:, None] * nrm, s, off, hw
    n = gen.poisson(4.0 * hmax ** 2 * dmax)                                  # a one-point path: a disc
    d = gen.uniform(-hmax, hmax, (n, 2))
    r = np.hypot(d[:, 0], d[:, 1])
    k = r <= hmax
    return xy[0] + d[k], np.zeros(int(k.sum())), r[k], np.full(int(k.sum()), hmax)


def _settings(pts, cats, towns):
    """Each point's setting (a land group, "town" or "hamlet"), density per km2 and town population."""
    groups = [GROUP.get(int(c), "crop") for c in cats]
    dens = np.array([DENSITY[g] for g in groups], dtype=float)
    setting, pops = list(groups), np.zeros(len(pts))
    wet = np.array([g == "water" for g in groups])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    for tx, ty, pop, kind in towns:
        hamlet = kind == "hamlet"
        r = 1000.0 * (HAMLET_KM if hamlet else max(TOWN_MIN_KM, TOWN_RADIUS_KM * (max(pop, 1.0) / 1000.0)
                                                    ** TOWN_RADIUS_EXP))
        if tx + r < lo[0] or tx - r > hi[0] or ty + r < lo[1] or ty - r > hi[1]:
            continue
        d = HAMLET_DENSITY if hamlet else TOWN_DENSITY
        for i in np.nonzero((np.hypot(pts[:, 0] - tx, pts[:, 1] - ty) <= r) & (dens < d) & ~wet)[0]:
            dens[i], setting[i], pops[i] = d, "hamlet" if hamlet else "town", pop
    return setting, dens, pops


QUALITY = (0.2, 0.8)           # construction below / above these (of 0..1) moves a survey off the expected wind


def recorded_mph(dod: DOD, u: float) -> float:
    """The wind a survey assigns a DOD on a DI of construction quality u (0..1): the expected wind for ordinary
    construction, towards the lower bound for the poorest QUALITY[0], the upper for the best; at least EF0."""
    lo, hi = QUALITY
    if u < lo:
        w = dod.lower + (u / lo) * (dod.expected - dod.lower)
    elif u > hi:
        w = dod.expected + ((u - hi) / (1.0 - hi)) * (dod.upper - dod.expected)
    else:
        w = dod.expected
    return max(w, MIN_RECORD_MPH)


def _damage(code: str, felt: float, u: float):
    """The deepest degree of damage a DI of strength u (0..1 within each DOD's bounds) gets from ``felt`` mph,
    and the wind a survey records for it (``recorded_mph``); None if undamaged."""
    hit = [d for d in DIS[code][1] if d.lower + u * (d.upper - d.lower) <= felt]
    if not hit:
        return None
    dod = max(hit, key=lambda d: d.n)
    return dod, recorded_mph(dod, u)


def survey(prof: np.ndarray, widths: np.ndarray, rng: random.Random,
           cat_at: Callable[[np.ndarray, np.ndarray], np.ndarray] | None, towns: list, true_ef: int):
    """The tornado's damage survey: (DIs, survey EF -1..5).

    prof, widths: its strength profile (``profile``) and widths in yd (``widths_yd``); cat_at(x, y): the MODIS
    land-use category at projected points (m; None or unknown categories: cropland); towns: (x m, y m, pop,
    kind) near it; true_ef: the rating of its true peak, above which no DI is recorded."""
    gen = np.random.default_rng(rng.getrandbits(64))
    xy = prof[:, 1:3].astype(float)
    half = np.asarray(widths, dtype=float) * 0.9144 / 2.0
    if not len(half) or half.max() <= 0.0:
        return [], -1
    s_cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(1)
    pts, s, off, hw = _candidates(xy, s_cum, half, gen)
    if not len(pts):
        return [], -1
    cats = np.zeros(len(pts), dtype=int) if cat_at is None else np.asarray(cat_at(pts[:, 0], pts[:, 1])).astype(int)
    setting, dens, pops = _settings(pts, cats, towns)
    dmax = max(max(DENSITY.values()), TOWN_DENSITY, HAMLET_DENSITY)
    accept = gen.random(len(pts)) < dens / dmax
    t_at = np.interp(s, s_cum, prof[:, 0])
    core_at = np.interp(s, s_cum, prof[:, 3])
    cap = band(true_ef)[1] if 0 <= true_ef < 5 else None
    dis = []
    for i in np.nonzero(accept)[0]:
        mix = dict(MIX[setting[i]])
        if setting[i] == "forest" and int(cats[i]) in NEEDLELEAF:
            mix["TS"] = mix.pop("TH")
        if setting[i] == "town" and pops[i] >= SCHOOL_POP:
            mix["ES"] = SCHOOL_WEIGHT
        code = rng.choices(list(mix), weights=list(mix.values()))[0]
        got = _damage(code, felt_mph(float(core_at[i]), float(off[i]), float(hw[i])), rng.random())
        if got is None:
            continue
        dod, wind = got
        ef = ef_of(wind)
        if cap is not None and ef > true_ef:
            wind, ef = float(cap), true_ef
        dis.append({"type": code, "name": DIS[code][0], "dod": dod.n, "dod_text": dod.text, "wind_mph": round(wind),
                    "lower_mph": dod.lower, "upper_mph": dod.upper, "ef": ef, "x": round(float(pts[i, 0])),
                    "y": round(float(pts[i, 1])), "t": round(float(t_at[i])), "dist_m": round(float(abs(off[i]))),
                    "rating_point": False})
    if not dis:
        return [], -1
    top = max(d["ef"] for d in dis)
    best = max(d["wind_mph"] for d in dis if d["ef"] == top)
    for d in dis:
        d["rating_point"] = d["ef"] == top and d["wind_mph"] == best
    return _thin(dis, rng), top


def _thin(dis: list, rng: random.Random) -> list:
    """At most MAX_DI, in time order: every EF2+ DI and rating point first (the strongest if even those are too
    many), then a sample of the rest."""
    if len(dis) <= MAX_DI:
        return dis
    must = [d for d in dis if d["ef"] >= 2 or d["rating_point"]]
    if len(must) >= MAX_DI:
        keep = sorted(must, key=lambda d: (d["rating_point"], d["wind_mph"]), reverse=True)[:MAX_DI]
    else:
        rest = [d for d in dis if not (d["ef"] >= 2 or d["rating_point"])]
        keep = must + rng.sample(rest, MAX_DI - len(must))
    return sorted(keep, key=lambda d: d["t"])

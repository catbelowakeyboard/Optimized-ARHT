"""The NWS's counties for the warnings (data/nws/counties.npz, built by tools/build_nws_counties.py from the AWIPS
county and county warning area shapefiles).

A warning's polygon is still storm-based, but its corners and edges go onto the county lines near them, as a forecaster
pulls a WarnGen polygon onto county (and so state) lines: ``CountyMap.snap``.  Its text names what it covers the NWS's
way -- "Southwestern Cleveland County in central Oklahoma" (``covered``, ``county_line``), the issuing office
("National Weather Service Norman OK", the county's own) and that county's local time (``local``).  Without the data
file every call falls back: the polygon unchanged, no counties.
"""
from __future__ import annotations

import datetime as dt
import math
from functools import lru_cache

import numpy as np

from . import PROJECT

DATA = PROJECT / "data" / "nws" / "counties.npz"
MAX_POINTS = 20           # vertices of a warning polygon at most (the NWS's LAT...LON limit)
WHOLE = 0.85              # share of a county inside the polygon from which the whole county is named
SLIVER = 0.03             # share under which a county is left out of the text (a corner clipped)
CORNER_LEG = 800.0        # m: a county corner's lines run straight at least this far each way
CORNER_REACH = 1.4        # a corner of the polygon goes onto a county corner this many times its reach away
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut",
    "DE": "Delaware", "DC": "the District of Columbia", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "PR": "Puerto Rico", "VI": "the U.S. Virgin Islands", "GU": "Guam", "AS": "American Samoa"}
# FE_AREA: the part of its state a county is in (the AWIPS county table's codes)
FE_AREA = {"nn": "northern", "ss": "southern", "ee": "eastern", "ww": "western", "cc": "central", "ne": "northeastern",
           "nw": "northwestern", "se": "southeastern", "sw": "southwestern", "nc": "north central", "sc": "south central",
           "ec": "east central", "wc": "west central", "ea": "east", "so": "south", "we": "west", "mi": "middle",
           "pa": "the panhandle of", "pd": "the piedmont of", "bb": "the big bend of", "up": "upstate",
           "eu": "eastern upper", "wu": "western upper", "er": "east central upper", "nr": "north central upper",
           "sr": "south central upper"}
# TIME_ZONE letters: (UTC offset h, standard, daylight abbreviation or None where daylight time is not kept)
ZONES = {"V": (-4, "AST", None), "E": (-5, "EST", "EDT"), "C": (-6, "CST", "CDT"), "M": (-7, "MST", "MDT"), "m": (-7, "MST", None),
         "P": (-8, "PST", "PDT"), "A": (-9, "AKST", "AKDT"), "H": (-10, "HST", None), "h": (-10, "HST", "HDT"),
         "G": (10, "ChST", None), "J": (9, "JST", None), "S": (-11, "SST", None)}
_PORTION = ("Northern", "Northeastern", "Eastern", "Southeastern", "Southern", "Southwestern", "Western", "Northwestern")
_ICAO = {"AFC": "PAFC", "AFG": "PAFG", "AJK": "PAJK", "HFO": "PHFO", "SJU": "TJSJ", "GUM": "PGUM", "PPG": "NSTU"}


@lru_cache(maxsize=1)
def _db():
    """The county table, or None without the data file."""
    try:
        z = np.load(DATA)
    except OSError:
        return None
    with z:
        d = {k: z[k] for k in z.files}
    ll = np.cumsum(d["ring_d"].astype(np.int64), axis=0)
    st = d["ring_start"]
    # every ring's steps start from zero: take off the running sum carried in from the ring before it
    base = np.repeat(np.vstack([[0, 0], ll[st[1:-1] - 1]]), np.diff(st), axis=0)
    d["ll"] = (ll - base) * float(d["scale"])
    lo = np.minimum.reduceat(d["ll"], st[:-1], axis=0)
    hi = np.maximum.reduceat(d["ll"], st[:-1], axis=0)
    d["ring_bb"] = np.hstack([lo, hi])                    # lon0, lat0, lon1, lat1
    d["office"] = {w: (c, s) for w, c, s in zip(d["wfo"], d["wfo_city"], d["wfo_st"])}
    return d


def available() -> bool:
    return _db() is not None


def county_line(ci: int, portion: str = "") -> str:
    """'Southwestern Cleveland County in central Oklahoma'."""
    d = _db()
    name, st, fe = str(d["name"][ci]), str(d["state"][ci]), str(d["fe"][ci])
    kind = "" if "City" in name else " Parish" if st == "LA" else " Borough" if st == "AK" else " County"
    what = f"{portion} {name}{kind}" if portion else (f"The {name}" if name.startswith("City of") else f"{name}{kind}")
    area, state = FE_AREA.get(fe), STATE_NAMES.get(st, st)
    return f"{what} in {area} {state}" if area else f"{what} in {state}"


def label(ci: int) -> str:
    """'Cleveland County, OK' (a storm report's county)."""
    d = _db()
    return f"{county_line(ci).split(' in ')[0]}, {d['state'][ci]}"


def office(ci: int | None) -> tuple:
    """(id, city, state) of the office that warns for county ci (its first CWA): ('OUN', 'Norman', 'OK')."""
    d = _db()
    if d is None or ci is None:
        return None, "", ""
    w = str(d["cwa"][ci])
    city, st = d["office"].get(w, ("", ""))
    return w, str(city), str(st)


def icao(wfo: str | None) -> str:
    return _ICAO.get(wfo, "K" + wfo) if wfo else "KWNS"


def _dst(utc: dt.datetime) -> bool:
    """US daylight time: from 2 a.m. local on March's second Sunday to November's first (taken in UTC, near enough)."""
    y = utc.year
    mar = dt.datetime(y, 3, 8, tzinfo=dt.timezone.utc)
    nov = dt.datetime(y, 11, 1, tzinfo=dt.timezone.utc)
    start = mar + dt.timedelta(days=(6 - mar.weekday()) % 7, hours=8)
    end = nov + dt.timedelta(days=(6 - nov.weekday()) % 7, hours=7)
    return start <= utc < end


def local(ci: int | None, utc: dt.datetime) -> tuple:
    """(local datetime, 'CDT') in county ci's time zone (its first letter), UTC without a county."""
    d = _db()
    letter = str(d["tz"][ci])[:1] if d is not None and ci is not None else ""
    if letter not in ZONES:
        return utc, "UTC"
    off, std, day = ZONES[letter]
    if day and _dst(utc):
        return utc + dt.timedelta(hours=off + 1), day
    return utc + dt.timedelta(hours=off), std


def ugc(cis, expires: dt.datetime) -> str:
    """The product's UGC line: 'OKC027-087-TXC485-032315-'."""
    d = _db()
    out, last = [], None
    for st, f in sorted((str(d["state"][c]), str(d["fips"][c])[-3:]) for c in cis):
        out.append(f if st == last else f"{st}C{f}")
        last = st
    return "-".join(out + [expires.strftime("%d%H%M")]) + "-"


def _in_rings(rings, X, Y) -> np.ndarray:
    """Points inside a county made of rings (even-odd over all of them, so holes stay out)."""
    c = np.zeros(len(X), dtype=bool)
    for R in rings:
        ax, ay, bx, by = (v[:, None] for v in (R[:-1, 0], R[:-1, 1], R[1:, 0], R[1:, 1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ((ay > Y) != (by > Y)) & (X < (bx - ax) * (Y - ay) / (by - ay) + ax)
        c ^= (np.count_nonzero(cross, axis=0) % 2).astype(bool)
    return c


def _in_poly(P, X, Y) -> np.ndarray:
    return _in_rings([np.vstack([P, P[:1]])], X, Y)


def _seg_dist(Q, A, B) -> np.ndarray:
    AB = B - A
    t = np.clip(((Q - A) @ AB) / max(float(AB @ AB), 1e-9), 0.0, 1.0)
    return np.hypot(*(Q - (A + np.outer(t, AB))).T)


def _dp(P: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on an open line (its ends kept)."""
    if len(P) < 3:
        return P
    d = _seg_dist(P[1:-1], P[0], P[-1])
    k = int(np.argmax(d))
    if d[k] <= tol:
        return P[[0, -1]]
    a, b = _dp(P[:k + 2], tol), _dp(P[k + 1:], tol)
    return np.vstack([a[:-1], b])


def thin(P, most: int = MAX_POINTS) -> np.ndarray:
    """A closed polygon thinned (Douglas-Peucker, from 150 m) to ``most`` vertices at most."""
    P = np.asarray(P, dtype=float)
    tol = 150.0
    while True:
        T = _dp(np.vstack([P, P[:1]]), tol)[:-1]
        if len(T) <= most:
            return T
        tol *= 1.5


def _area(P) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _simple(P) -> bool:
    """No two non-neighbouring edges cross."""
    n = len(P)
    E = [(P[i], P[(i + 1) % n]) for i in range(n)]
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            (a, b), (c, e) = E[i], E[j]
            if cr(a, b, c) * cr(a, b, e) < 0 and cr(c, e, a) * cr(c, e, b) < 0:
                return False
    return True


class CountyMap:
    """The counties in one projection's metres (rings projected as they are first needed)."""

    def __init__(self, proj):
        self.proj = proj
        self._xy: dict[int, np.ndarray] = {}

    def _ring(self, r: int) -> np.ndarray:
        got = self._xy.get(r)
        if got is None:
            d = _db()
            ll = d["ll"][d["ring_start"][r]:d["ring_start"][r + 1]]
            x, y = self.proj.fwd(ll[:, 1], ll[:, 0])
            got = self._xy[r] = np.stack([np.ravel(x), np.ravel(y)], axis=1).astype(np.float64)
        return got

    def rings_near(self, box) -> list:
        """[(ring, county, xy m)] of the rings whose box meets ``box`` (x0, y0, x1, y1 m)."""
        d = _db()
        if d is None:
            return []
        x0, y0, x1, y1 = box
        xs = np.array([x0, x1, x0, x1, (x0 + x1) / 2]); ys = np.array([y0, y0, y1, y1, (y0 + y1) / 2])
        la, lo = (np.ravel(v) for v in self.proj.inv(xs, ys))
        pad = 0.05
        bb = d["ring_bb"]
        hit = (bb[:, 2] >= lo.min() - pad) & (bb[:, 0] <= lo.max() + pad) & (bb[:, 3] >= la.min() - pad) & (bb[:, 1] <= la.max() + pad)
        out = []
        for r in np.flatnonzero(hit):
            R = self._ring(int(r))
            if R[:, 0].max() >= x0 and R[:, 0].min() <= x1 and R[:, 1].max() >= y0 and R[:, 1].min() <= y1:
                out.append((int(r), int(d["ring_county"][r]), R))
        return out

    def at(self, x: float, y: float) -> int | None:
        """The county at (x, y) m, or the nearest one within 30 km (offshore, just outside), else None."""
        near = self.rings_near((x - 30000.0, y - 30000.0, x + 30000.0, y + 30000.0))
        by = {}
        for _r, c, R in near:
            by.setdefault(c, []).append(R)
        best, bd = None, 30000.0
        for c, rings in by.items():
            if _in_rings(rings, np.array([x]), np.array([y]))[0]:
                return c
            dd = min(float(_seg_dist(np.array([[x, y]]), R[k], R[k + 1])[0]) for R in rings for k in range(0, len(R) - 1, 4))
            if dd < bd:
                best, bd = c, dd
        return best

    def covered(self, poly) -> list:
        """[(county, share inside, portion word)] of the counties the polygon covers, the most covered first; the
        portion is '' for (nearly) all of the county, else the side of it covered ('Southwestern', 'Central')."""
        P = np.asarray(poly, dtype=float)
        x0, y0 = P.min(axis=0)
        x1, y1 = P.max(axis=0)
        by = {}
        for _r, c, R in self.rings_near((x0, y0, x1, y1)):
            by.setdefault(c, []).append(R)
        d = _db()
        out = []
        for c, _ in by.items():
            rings = [self._ring(int(r)) for r in np.flatnonzero(d["ring_county"] == c)]       # all of it, not only the near parts
            A = np.vstack(rings)
            ax0, ay0 = A.min(axis=0)
            ax1, ay1 = A.max(axis=0)
            g = np.linspace(0.0, 1.0, 28)
            X, Y = np.meshgrid(ax0 + (ax1 - ax0) * g, ay0 + (ay1 - ay0) * g)
            X, Y = X.ravel(), Y.ravel()
            k = _in_rings(rings, X, Y)
            if k.sum() < 4:
                continue
            X, Y = X[k], Y[k]
            ins = _in_poly(P, X, Y)
            share = float(ins.mean())
            if share < SLIVER:
                continue
            portion = ""
            if share < WHOLE:
                hx, hy = max((ax1 - ax0) / 2, 1.0), max((ay1 - ay0) / 2, 1.0)
                dx, dy = (X[ins].mean() - X.mean()) / hx, (Y[ins].mean() - Y.mean()) / hy
                if math.hypot(dx, dy) < 0.18:
                    portion = "Central"
                else:
                    portion = _PORTION[int(((90.0 - math.degrees(math.atan2(dy, dx))) % 360.0 + 22.5) // 45) % 8]
            out.append((c, share, portion))
        return sorted(out, key=lambda q: -q[1])

    def snap(self, poly, reach: float, keep_inside=()) -> np.ndarray:
        """The polygon with its corners moved onto the county lines within ``reach`` m and its edges following a county
        line where one runs along them, thinned to MAX_POINTS vertices.  The original whenever the result would lose
        a point of ``keep_inside`` (the storm), cross itself or change its size much."""
        P = np.asarray(poly, dtype=float)
        x0, y0 = P.min(axis=0) - reach
        x1, y1 = P.max(axis=0) + reach
        rings = [R for _r, _c, R in self.rings_near((x0, y0, x1, y1))]
        if not rings:
            return P

        def project(v, only=None):
            """(distance, point, ring, position along it) of the county line nearest v."""
            best = (math.inf, None, None, None)
            for ri, R in ((only, rings[only]),) if only is not None else enumerate(rings):
                A, B = R[:-1], R[1:]
                AB = B - A
                t = np.clip(((v - A) * AB).sum(axis=1) / np.maximum((AB ** 2).sum(axis=1), 1e-9), 0.0, 1.0)
                Q = A + AB * t[:, None]
                dd = np.hypot(Q[:, 0] - v[0], Q[:, 1] - v[1])
                k = int(np.argmin(dd))
                if dd[k] < best[0]:
                    best = (float(dd[k]), Q[k], ri, k + float(t[k]))
            return best

        def along(ri, s0, s1):
            """The ring's vertices strictly between positions s0 and s1, the shorter way round."""
            R = rings[ri]
            n = len(R) - 1
            fwd = [R[i % n] for i in range(int(math.floor(s0)) + 1, int(math.ceil(s1 if s1 >= s0 else s1 + n)))]
            back = [R[i % n] for i in range(int(math.ceil(s0)) - 1, int(math.floor(s1 if s1 <= s0 else s1 - n)), -1)]
            L = lambda pts: sum(math.dist(a, b) for a, b in zip(pts, pts[1:])) if len(pts) > 1 else 0.0
            return fwd if L(fwd) <= L(back) else back

        # county corners: where a county line turns sharply between two long straight stretches (not a river's bends)
        corners_at = []
        for ri, R in enumerate(rings):
            u, v_ = R[1:-1] - R[:-2], R[2:] - R[1:-1]
            lu, lv = np.hypot(*u.T), np.hypot(*v_.T)
            cosang = (u * v_).sum(axis=1) / np.maximum(lu * lv, 1e-9)
            for k in np.flatnonzero((cosang < 0.5) & (lu >= CORNER_LEG) & (lv >= CORNER_LEG)):
                corners_at.append((R[k + 1], ri, float(k + 1)))

        def corner(v):
            """(distance, point, ring, position) of the county corner nearest v."""
            if not corners_at:
                return (math.inf, None, None, None)
            d = [math.dist(v, c[0]) for c in corners_at]
            k = int(np.argmin(d))
            return (d[k],) + corners_at[k]

        def place(v):
            c = corner(v)
            return c if c[0] <= reach * CORNER_REACH else project(v)

        snapped = [place(v) for v in P]
        moved = [s[0] <= reach * CORNER_REACH for s in snapped]
        corners = [s[1] if m else v for s, v, m in zip(snapped, P, moved)]
        out = []
        for i in range(len(P)):
            a, b = corners[i], corners[(i + 1) % len(P)]
            out.append(a)
            sa = snapped[i]
            if not (moved[i] and moved[(i + 1) % len(P)]):
                continue
            db_, _qb, _rb, sb = project(np.asarray(b), only=sa[2])        # the end on the same ring as the start
            if db_ > reach:
                continue
            path = along(sa[2], sa[3], sb)
            if not path:
                continue
            pts = np.asarray(path)
            dev = _seg_dist(pts, np.asarray(a), np.asarray(b))
            # a county line that runs in toward the storm (a river bending in) is not followed: the warning keeps its room
            room = all(np.hypot(*(pts - k).T).min() >= 0.7 * float(_seg_dist(np.array([k]), np.asarray(a), np.asarray(b))[0])
                       for k in np.asarray(keep_inside, dtype=float).reshape(-1, 2))
            if dev.max() <= min(reach, 0.3 * math.dist(a, b)) and room:
                out.extend(path)
        Q = np.asarray(out, dtype=float)
        keep = np.ones(len(Q), dtype=bool)
        keep[1:] = np.hypot(*np.diff(Q, axis=0).T) > 1.0
        T = thin(Q[keep])
        if len(T) < 3 or not _simple(T) or not 0.6 <= _area(T) / max(_area(P), 1.0) <= 1.6:
            return P
        for x, y in keep_inside:
            if not _in_poly(T, np.array([x]), np.array([y]))[0]:
                return P
        return T

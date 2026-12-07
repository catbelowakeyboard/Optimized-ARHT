"""Real data on the map: ERA5 (any hour since 1940) or the GFS (any run since 2021, its analysis and forecast) as
the map's products, before a run, the way a model viewer shows them.

The products are worked out on the data's own 0.25 deg grid -- MSLP, 2 m temperature, dewpoint and humidity, 10 m
wind, precipitable water, surface-based and mixed-layer CAPE and CIN, 0-1 and 0-3 km storm-relative helicity, 0-6 km
shear, STP, SCP, and the 850, 500 and 250 hPa heights, temperature and wind -- with the synoptic world's own column
maths (hrrr.level_columns, synoptic.column_severe), then sampled onto a 12.5 km grid round the map centre and
packed like the run's map products (products.pack_frame_product), so the page draws them the run's way: smooth
filled contours (map.js GridGL's B-spline), isolines with highs and lows, wind barbs (forecast.js).

The data: era5.fetch_hour (Google's ARCO ERA5) and gfs.fetch_hour (NOAA's GFS on AWS), cached on disk per hour;
an hour's products are kept in memory, and the next few hours are fetched in the background after one is asked for.
"""
from __future__ import annotations

import datetime as _dt
import logging
import math
import threading
from collections import OrderedDict

import numpy as np

from . import geo, products
from .hrrr import LEVELS, SFC, level_columns
from .sounding import G
from .synoptic import ZD, _sample, _smooth, column_severe, parcel_cape

log = logging.getLogger(__name__)

SOURCES = ("gfs", "era5")
HALF_X, HALF_Y = 3200e3, 2200e3          # m: the map's area round its centre (the contiguous US and its seas)
DXI = 12.5e3                              # m: its grid (the data's 0.25 deg sampled about twice)
PREFETCH = 6                              # hours fetched ahead in the background
CHUNK = 6000                              # columns at a time
KT, MPH = 1.0 / 0.514444, 2.236936

# name: (scale, offset, units, label), value = (code - offset) / scale, code 0 = below the range (as the run's own
# products, products.CODECS, where they share a name)
CODECS = {
    "t2m": (1.5, 61.0, "°F", "2 m temperature"),                       # -40 .. 129 F
    "td2m": (1.5, 61.0, "°F", "2 m dewpoint"),
    "rh2m": (2.5, 1.0, "%", "2 m relative humidity"),
    "mslp": (2.5, -2399.0, "hPa", "Mean sea-level pressure"),           # 960 .. 1061.6 hPa
    "wspd10": (1.5, 1.0, "mph", "10 m wind speed"),
    "u10": (2.0, 128.0, "m/s", "10 m wind, grid east"),                 # the barbs (+-63.5 m/s)
    "v10": (2.0, 128.0, "m/s", "10 m wind, grid north"),
    "sbcape": (0.025, 1.0, "J/kg", "Surface-based CAPE"),                # 0 .. 10160 J/kg
    "mlcape": (0.025, 1.0, "J/kg", "Mixed-layer CAPE"),
    "srh3": (0.2, 41.0, "m2/s2", "0-3 km storm-relative helicity"),      # -200 .. 1070
    "scp": (5.0, 21.0, "", "Supercell composite parameter"),            # -4 .. 46.8
    "mlcin": (0.25, 251.0, "J/kg", "Mixed-layer CIN"),                   # -1000 .. 0
    "srh1": (0.2, 41.0, "m2/s2", "0-1 km storm-relative helicity"),
    "shear6": (2.0, 1.0, "kt", "0-6 km bulk shear"),
    "stp": (20.0, 1.0, "", "Significant tornado parameter"),             # 0 .. 12.7
    "pwat": (80.0, 1.0, "in", "Precipitable water"),                     # 0 .. 3.16 in
    "t850": (3.0, 136.0, "°C", "850 hPa temperature"),                   # -45 .. 39.7
    "z850": (0.3, -284.0, "m", "850 hPa height"),                        # 950 .. 1796
    "z500": (0.2, -959.0, "m", "500 hPa height"),                        # 4800 .. 6070
    "z250": (0.15, -1409.0, "m", "250 hPa height"),                      # 9400 .. 11093
    "wspd850": (1.25, 1.0, "kt", "850 hPa wind speed"),                  # 0 .. 203
    "wspd500": (1.25, 1.0, "kt", "500 hPa wind speed"),
    "wspd250": (1.25, 1.0, "kt", "250 hPa wind speed"),
    "u850": (1.0, 128.0, "m/s", "850 hPa wind, grid east"),              # the barbs (+-127 m/s)
    "v850": (1.0, 128.0, "m/s", "850 hPa wind, grid north"),
    "u500": (1.0, 128.0, "m/s", "500 hPa wind, grid east"),
    "v500": (1.0, 128.0, "m/s", "500 hPa wind, grid north"),
    "u250": (1.0, 128.0, "m/s", "250 hPa wind, grid east"),
    "v250": (1.0, 128.0, "m/s", "250 hPa wind, grid north"),
}
WINDS = {"10": ("u10", "v10"), "850": ("u850", "v850"), "500": ("u500", "v500"), "250": ("u250", "v250")}

_STATE = {"progress": None, "error": None, "gen": 0, "want": None, "fh": 0, "prefetch": None}
_KEYLOCKS: dict = {}                      # an hour's lock: fetched and worked out once, however many ask
_NATIVE: OrderedDict = OrderedDict()      # (source, base, fh, area) -> native products
_PACKED: OrderedDict = OrderedDict()      # (map key, source, base, fh, product) -> bytes
_WORLD: dict = {}                         # map key -> the map's grid geometry
_MEM = threading.Lock()                   # the three above


def parse_time(s: str) -> _dt.datetime:
    t = _dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    t = t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)
    return t.astimezone(_dt.timezone.utc).replace(minute=0, second=0, microsecond=0)


def _world(lat0: float, lon0: float) -> dict:
    """The map's grid round (lat0, lon0): cell centres, their latitude and longitude, the turn from east / north
    winds to the map's grid, and the data area (south, west, north, east) covering it, on whole 5 degrees."""
    key = (round(lat0, 4), round(lon0, 4))
    with _MEM:
        if key in _WORLD:
            return _WORLD[key]
    proj = geo.Lambert(lat0, lon0)
    nx, ny = int(2 * HALF_X / DXI), int(2 * HALF_Y / DXI)
    X, Y = np.meshgrid(-HALF_X + DXI * (np.arange(nx) + 0.5), -HALF_Y + DXI * (np.arange(ny) + 0.5))
    lat, lon = proj.inv(X, Y)
    lat = np.asarray(lat, np.float64)
    lon = (np.asarray(lon, np.float64) + 180.0) % 360.0 - 180.0
    wx2, wy2 = proj.fwd(lat + 0.02, lon)
    aw = np.arctan2(wx2 - X, wy2 - Y)                 # north's angle from the map's +y (clockwise +)
    q5 = lambda v, up: (math.ceil(v / 5.0) if up else math.floor(v / 5.0)) * 5.0
    area = (max(q5(float(lat.min()) - 1.0, False), -85.0), q5(float(lon.min()) - 1.0, False),
            min(q5(float(lat.max()) + 1.0, True), 85.0), q5(float(lon.max()) + 1.0, True))
    w = {"key": key, "nx": nx, "ny": ny, "lat": lat, "lon": lon, "cos": np.cos(-aw), "sin": np.sin(-aw), "area": area}
    with _MEM:
        if len(_WORLD) > 4:
            _WORLD.clear()
        _WORLD[key] = w
    return w


def _fetch(source: str, base: _dt.datetime, fh: int, area: tuple, progress) -> dict:
    if source == "gfs":
        from . import gfs
        return gfs.fetch_hour(base, fh, area, progress)
    from . import era5
    return era5.fetch_hour(base + _dt.timedelta(hours=fh), area, progress)


def _native(d: dict, progress=None) -> dict:
    """The products on the data's own grid: scalars in the map's units, winds east / north (m/s)."""
    L = d["levels"].astype(np.float64)
    S = d["sfc"].astype(np.float64)
    ny, nx = S.shape[1:]
    n = ny * nx
    Lf, Sf = L.reshape(L.shape[:2] + (n,)), S.reshape(len(SFC), n)
    si = {f"{a}:{b}": Sf[k] for k, (a, b) in enumerate(SFC)}
    zz = ZD[ZD <= 16000.0]
    cols = {k: np.empty(n) for k in ("mlcape", "mlcin", "sbcape", "srh1", "srh3", "shear6", "stp", "pwat")}
    for a in range(0, n, CHUNK):
        sl = slice(a, min(a + CHUNK, n))
        C = level_columns(Lf[..., sl], Sf[:, sl], (1.0, 0.0), zz)
        p, T, qv = C["p"], C["T"], C["qv"]
        K = column_severe(zz, p, T, qv, C["u"], C["v"])
        sb, _, _ = parcel_cape(zz, p, T, qv, C["th"][:, 0], qv[:, 0])
        q = qv / (1.0 + qv)                            # specific humidity, through the column (kg/m2 = mm)
        pw = (0.5 * (q[:, 1:] + q[:, :-1]) * (p[:, :-1] - p[:, 1:])).sum(1) / G
        for k in ("mlcape", "mlcin", "srh1", "srh3", "shear6", "stp"):
            cols[k][sl] = K[k]
        cols["sbcape"][sl], cols["pwat"][sl] = sb, pw
        if progress:
            progress(0.93 + 0.06 * (sl.stop / n), "working out the maps")
    g = lambda a: a.reshape(ny, nx)
    lev = lambda i, p: L[i, LEVELS.index(p)]
    T2, Td2 = si["TMP:2 m above ground"], si["DPT:2 m above ground"]
    es = lambda t: 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    u10, v10 = si["UGRD:10 m above ground"], si["VGRD:10 m above ground"]
    sh = g(cols["shear6"])
    # the supercell composite: the most unstable of the two parcels standing in for the most-unstable one,
    # 0-3 km helicity for the effective, 0-6 km shear for the effective bulk shear (none under 10 m/s)
    cape = np.maximum(g(cols["sbcape"]), g(cols["mlcape"]))
    scp = (cape / 1000.0) * (g(cols["srh3"]) / 50.0) * np.where(sh >= 10.0, np.clip(sh / 20.0, 0.0, 1.0), 0.0)
    out = {
        "t2m": g((T2 - 273.15) * 1.8 + 32.0), "td2m": g((Td2 - 273.15) * 1.8 + 32.0),
        "rh2m": g(np.clip(100.0 * es(Td2) / es(T2), 0.0, 100.0)),
        # the reduced pressure is noisy over the mountains: lightly smoothed (one cell), as model graphics do
        "mslp": _smooth(g(si["MSLMA:mean sea level"]) / 100.0, 1.0),
        "wspd10": g(np.hypot(u10, v10) * MPH), "u10": g(u10), "v10": g(v10),
        # CIN where there is CAPE to hold back (else it is all the lowest 5 km's negative buoyancy)
        "sbcape": g(cols["sbcape"]), "mlcape": g(cols["mlcape"]),
        "mlcin": g(np.where(cols["mlcape"] >= 1.0, cols["mlcin"], 0.0)),
        "srh1": g(cols["srh1"]), "srh3": g(cols["srh3"]), "shear6": sh * KT, "stp": g(cols["stp"]), "scp": scp,
        "pwat": g(cols["pwat"]) / 25.4,
        "t850": lev(1, 850) - 273.15,
    }
    for p in (850, 500, 250):
        u, v = lev(3, p), lev(4, p)
        out.update({f"z{p}": lev(0, p), f"u{p}": u, f"v{p}": v, f"wspd{p}": np.hypot(u, v) * KT})
    return {k: np.asarray(a, np.float32) for k, a in out.items()} | {"grid": d["grid"]}


def _load(source: str, base: _dt.datetime, fh: int, area: tuple, quiet: bool = False) -> dict:
    """An hour's native products, fetched and worked out the first time."""
    key = (source, base, fh, area)
    with _MEM:
        if key in _NATIVE:
            _NATIVE.move_to_end(key)
            return _NATIVE[key]
    with _MEM:
        lock = _KEYLOCKS.setdefault(key, threading.Lock())
    with lock:
        with _MEM:
            if key in _NATIVE:
                return _NATIVE[key]
        name = f"{'GFS' if source == 'gfs' else 'ERA5'} {base:%Y-%m-%d %HZ} +{fh} h"

        def progress(f, msg):
            if not quiet:
                _STATE["progress"] = (float(f), msg if msg.startswith(("GFS", "ERA5")) else f"{name}: {msg}")

        progress(0.0, "starting")
        try:
            nat = _native(_fetch(source, base, fh, area, progress), progress)
        finally:
            if not quiet:
                _STATE["progress"] = None
        with _MEM:
            _NATIVE[key] = nat
            while len(_NATIVE) > 12:
                _KEYLOCKS.pop(_NATIVE.popitem(last=False)[0], None)
        return nat


def _prefetch(gen: int, source: str, base: _dt.datetime, area: tuple, last: int) -> None:
    """The PREFETCH hours after the one asked for last, one at a time (an hour asked for meanwhile is fetched
    alongside, not after them), until they are all there or another source or run is asked for."""
    while _STATE["gen"] == gen:
        fh = _STATE["fh"]
        with _MEM:
            todo = [h for h in range(fh + 1, min(fh + PREFETCH, last) + 1) if (source, base, h, area) not in _NATIVE]
        if not todo:
            return
        try:
            _load(source, base, todo[0], area, quiet=True)
        except Exception:
            return


def ready(source: str, base: _dt.datetime, lat0: float, lon0: float) -> list:
    area = _world(lat0, lon0)["area"]
    with _MEM:
        return sorted(k[2] for k in _NATIVE if k[0] == source and k[1] == base and k[3] == area)


def last_hour(source: str) -> int:
    return 120 if source == "gfs" else 72


def product(source: str, base: _dt.datetime, fh: int, name: str, lat0: float, lon0: float) -> bytes:
    """Product ``name`` of hour fh, packed like a run's map product (one patch over the map's grid, deflated)."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r} (gfs or era5)")
    if name not in CODECS:
        raise ValueError(f"unknown product {name!r}")
    if not 0 <= fh <= last_hour(source):
        raise ValueError(f"hour {fh} is outside 0..{last_hour(source)}")
    w = _world(lat0, lon0)
    pkey = (w["key"], source, base, fh, name)
    with _MEM:
        if pkey in _PACKED:
            _PACKED.move_to_end(pkey)
            return _PACKED[pkey]
    want = (source, base)
    if _STATE["want"] != want:                     # another source or run: the old one's prefetch stops
        _STATE["want"] = want
        _STATE["gen"] += 1
    _STATE["error"] = None
    _STATE["fh"] = fh
    try:
        nat = _load(source, base, fh, w["area"])
    except Exception as exc:
        _STATE["error"] = str(exc)
        raise
    with _MEM:                                     # one prefetch at a time, following the hour asked for last
        t = _STATE["prefetch"]
        if t is None or not t.is_alive() or t.gen != _STATE["gen"]:
            t = threading.Thread(target=_prefetch, args=(_STATE["gen"], source, base, w["area"], last_hour(source)),
                                 name="initdata-prefetch", daemon=True)
            t.gen = _STATE["gen"]
            _STATE["prefetch"] = t
            t.start()
    g = nat["grid"]
    fi, fj = (w["lon"] - g["lon0"]) / g["d"], (w["lat"] - g["lat0"]) / g["d"]
    if name.startswith(("u", "v")) and name[1:] in WINDS:
        u, v = WINDS[name[1:]]
        ue, ve = _sample(nat[u], fi, fj), _sample(nat[v], fi, fj)
        val = ue * w["cos"] - ve * w["sin"] if name[0] == "u" else ue * w["sin"] + ve * w["cos"]
    else:
        val = _sample(nat[name], fi, fj)
    scale, offset = CODECS[name][:2]
    codes = np.where(np.isfinite(val), np.clip(np.rint(val * scale + offset), 1, 255), 0).astype(np.uint8)
    meta = {"x0": -HALF_X, "y0": -HALF_Y, "x1": HALF_X, "y1": HALF_Y, "nx": w["nx"], "ny": w["ny"]}
    blob = products.compress(products.pack_frame_product(float(fh) * 3600.0, name, [(meta, codes)],
                                                         codec=CODECS[name][:3]))
    with _MEM:
        _PACKED[pkey] = blob
        while len(_PACKED) > 96:
            _PACKED.popitem(last=False)
    return blob


def status(source: str | None = None, base: _dt.datetime | None = None, lat0: float = 0.0, lon0: float = 0.0) -> dict:
    out = {"progress": _STATE["progress"], "error": _STATE["error"]}
    if source in SOURCES and base is not None:
        out["ready"] = ready(source, base, lat0, lon0)
    return out

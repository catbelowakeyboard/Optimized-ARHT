"""GFS as real data: NCEP's Global Forecast System (0.25 deg, hourly to 120 h, then 3-hourly to 384 h), any cycle in
NOAA's open archive on AWS (noaa-gfs-bdp-pds: 00, 06, 12 and 18 UTC, the newest ~4 h after its time).

Only the records needed (the .idx index gives each one's bytes, hrrr.grib_records: ~60 MB a forecast hour, every
record being the whole globe), decoded with eccodes, cut to the area asked for and cached on disk per cycle, hour
and area, in the layout era5.fetch_hour gives (the HRRR world's levels and surface): temperature, specific
humidity, wind and height on the pressure levels from 1000 to 100 hPa (875, 825, 775 and 725 hPa, which the GFS
does not post, linear in log p between their neighbours), the surface and the GFS's own 700 hPa omega and
most-unstable CAPE.  Where each file is: gpuwm's fetch.gfs_object_url, the address its own GFS route uses.
"""
from __future__ import annotations

import datetime as _dt
import hashlib

import numpy as np

from .era5 import _levels_from
from .hrrr import LVARS, SFC, _get, grib_records, index
from .sounding import EPS
from .synoptic import CACHE

GCACHE = CACHE / "gfs"
FIRST = _dt.datetime(2021, 1, 1, tzinfo=_dt.timezone.utc)         # the archive's 0.25 deg pgrb2 files start here
V16 = _dt.datetime(2021, 3, 22, 12, tzinfo=_dt.timezone.utc)       # GFSv16: its files moved into an atmos/ folder
HOURLY_TO = 120                                                     # hourly to F120, then every 3 h
LAST_FH = 384
# the HRRR world's surface records, as the GFS names them (no hour-max updraft: no storms of its own)
GFS_SFC = {("MSLMA", "mean sea level"): ("PRMSL", "mean sea level")}


def url(cycle: _dt.datetime, fh: int) -> str:
    from gpuwm import fetch
    u = fetch.gfs_object_url(cycle.replace(tzinfo=None), fh, "gfs", "s3")
    # gpuwm's address is GFSv16's; the runs before it (January to March 2021) are in their cycle's folder itself
    return u if cycle >= V16 else u.replace("/atmos/", "/")


def valid_fh(fh: int) -> bool:
    return 0 <= fh <= LAST_FH and (fh <= HOURLY_TO or fh % 3 == 0)


def available(cycle: _dt.datetime, fh: int = 0) -> bool:
    try:
        _get(url(cycle, fh) + ".idx", rng=(0, 0), timeout=15)
        return True
    except Exception:
        return False


def latest_cycle(now: _dt.datetime | None = None) -> _dt.datetime:
    """The newest cycle whose analysis is in the archive."""
    now = (now or _dt.datetime.now(_dt.timezone.utc)).replace(minute=0, second=0, microsecond=0)
    c = now.replace(hour=now.hour - now.hour % 6)
    for _ in range(8):
        if available(c, 0):
            return c
        c -= _dt.timedelta(hours=6)
    raise LookupError("no recent GFS cycle found in NOAA's archive (no internet?)")


def fetch_hour(cycle: _dt.datetime, fh: int, area: tuple, progress=None) -> dict:
    """Forecast hour ``fh`` of the ``cycle`` run over area (south, west, north, east; degrees, west < east):
    {"levels": (len(LVARS), len(LEVELS), ny, nx), "sfc": (len(SFC), ny, nx), "grid": {"lat0", "lon0", "d"}},
    latitudes increasing, float32 (from the disk cache when there)."""
    cycle = cycle.astimezone(_dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    if cycle.hour % 6 or not valid_fh(fh):
        raise ValueError(f"no GFS F{fh:03d} of a {cycle:%HZ} run (cycles 00/06/12/18Z; hourly to F120, then 3-hourly)")
    if cycle < FIRST:
        raise ValueError(f"the GFS archive's 0.25 deg files start {FIRST:%Y-%m-%d}")
    tag = hashlib.sha1(repr(tuple(round(a, 2) for a in area)).encode()).hexdigest()[:8]
    path = GCACHE / f"{cycle:%Y%m%d%H}" / f"f{fh:03d}_{tag}.npz"
    if path.is_file():
        try:
            with np.load(path) as z:
                return {"levels": z["levels"], "sfc": z["sfc"], "grid": dict(zip(z["gk"].tolist(), z["gv"].tolist()))}
        except Exception:
            pass
    try:
        import eccodes
    except Exception as exc:
        raise RuntimeError("the GRIB decoder (eccodes) is not installed: run Setup.cmd once more") from exc
    label = f"GFS {cycle:%Y-%m-%d %HZ} F{fh:03d}"
    if progress:
        progress(0.02, f"{label}: finding the records")
    u = url(cycle, fh)
    try:
        recs = index(u)
    except Exception as exc:
        raise RuntimeError(f"{label} is not in NOAA's archive (not out yet, or no internet): {exc}") from exc
    sfc_names = {GFS_SFC.get(k, k): i for i, k in enumerate(SFC)}
    # the GFS before v16 (to March 2021) posts relative humidity on its levels, not specific humidity
    rh = not any(r[3] == "SPFH" and r[4].endswith(" mb") for r in recs)
    lvars = tuple("RH" if rh and v == "SPFH" else v for v in LVARS)
    plevels = sorted({int(r[4].split()[0]) for r in recs if r[4].endswith(" mb") and r[4].split()[0].isdigit()
                      and r[3] in lvars and 100 <= int(r[4].split()[0]) <= 1000}, reverse=True)
    want, taken = {}, set()
    for k, r in enumerate(recs):
        name, lev = r[3], r[4]
        if lev.endswith(" mb") and name in lvars and lev.split()[0].isdigit() and int(lev.split()[0]) in plevels:
            dest = ("L", lvars.index(name), plevels.index(int(lev.split()[0])))
        elif (name, lev) in sfc_names:
            dest = ("S", sfc_names[(name, lev)], 0)
        else:
            continue
        if dest not in taken:                          # an index may list a field twice: the first
            taken.add(dest)
            want[k] = dest
    # the area's rows and columns on the global grid (90N .. 90S, 0 .. 359.75E): latitudes increasing
    s, w, n, e = area
    d = 0.25
    jj = np.arange(int(np.floor((90.0 - n) / d)), int(np.ceil((90.0 - s) / d)) + 1)[::-1]
    jj = jj[(jj >= 0) & (jj <= 720)]
    ii = np.arange(int(np.floor(w / d)), int(np.ceil(e / d)) + 1) % 1440
    out_l = np.full((len(LVARS), len(plevels), len(jj), len(ii)), np.nan, np.float32)
    out_s = np.full((len(SFC), len(jj), len(ii)), np.nan, np.float32)

    def take(k, h):
        nx, ny = eccodes.codes_get(h, "Nx"), eccodes.codes_get(h, "Ny")
        if (nx, ny) != (1440, 721):
            raise RuntimeError(f"{label}: unexpected grid {nx} x {ny}")
        v = eccodes.codes_get_values(h).reshape(ny, nx)[np.ix_(jj, ii)].astype(np.float32)
        kind, i, j = want[k]
        if kind == "L":
            out_l[i, j] = v
        else:
            out_s[i] = v

    grib_records(u, recs, want, take,
                 (lambda f, msg: progress(0.05 + 0.85 * f, f"{label}: downloading")) if progress else None, label)
    if np.isnan(out_l).all(axis=(2, 3)).any() or np.isnan(out_s[:7]).all(axis=(1, 2)).any():
        raise RuntimeError(f"{label}: some of its fields are missing from the archive")
    if progress:
        progress(0.92, f"{label}: decoding")
    src = np.asarray(plevels, np.float64)
    if rh:                                              # RH (%, over water) -> specific humidity
        T = out_l[LVARS.index("TMP")].astype(np.float64)
        e = np.clip(out_l[LVARS.index("SPFH")], 0.0, 100.0) / 100.0 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
        p = src[:, None, None] * 100.0
        out_l[LVARS.index("SPFH")] = (EPS * e / np.maximum(p - (1.0 - EPS) * e, 1.0)).astype(np.float32)
    levels = np.stack([_levels_from(src, out_l[i]) for i in range(len(LVARS))])
    sfc = np.nan_to_num(out_s, nan=0.0)                 # the hour-max updraft the GFS has not got: none
    grid = {"lat0": float(90.0 - jj[0] * d), "lon0": float((ii[0] * d + 180.0) % 360.0 - 180.0), "d": d}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, levels=levels, sfc=sfc, gk=np.array(list(grid)), gv=np.array(list(grid.values())))
        tmp.replace(path)
    except OSError:
        pass
    return {"levels": levels, "sfc": sfc, "grid": grid}

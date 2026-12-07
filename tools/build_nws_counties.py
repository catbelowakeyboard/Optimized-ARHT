"""Build data/nws/counties.npz from the NWS AWIPS county and county warning area shapefiles (public domain).

    python tools/build_nws_counties.py c_16ap26.shp w_16ap26.shp

Downloads: https://www.weather.gov/source/gis/Shapefiles/County/c_16ap26.zip and
https://www.weather.gov/source/gis/Shapefiles/WSOM/w_16ap26.zip (newer ones: weather.gov/gis/Counties, /CWABounds).

The counties' outlines (every ring of every part) are thinned to THIN degrees and kept as integer 1e-5 degree lon/lat
steps, as basemap.npz keeps its lines.  Each county keeps what a warning's text needs: its state, name, FIPS, its
office (the first of its CWA field), time zone letter(s) and FE_AREA (the part of the state: "cc" central, "sw"
south western ...).  The offices: their id, city and state (the "National Weather Service Norman OK" line).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import shapefile

THIN = 0.002          # deg (~200 m): vertices nearer the last kept one are dropped
SCALE = 1e-5


def thin(pts: np.ndarray) -> np.ndarray:
    keep, last = [0], pts[0]
    for k in range(1, len(pts) - 1):
        if abs(pts[k, 0] - last[0]) >= THIN or abs(pts[k, 1] - last[1]) >= THIN:
            keep.append(k)
            last = pts[k]
    keep.append(len(pts) - 1)
    return pts[keep]


def main(county_shp: str, cwa_shp: str, out: str) -> None:
    rd = shapefile.Reader(county_shp)
    names = [f[0] for f in rd.fields[1:]]
    rows, steps, ring_n, ring_c = [], [], [], []
    for sr in rd.iterShapeRecords():
        rec = dict(zip(names, sr.record))
        pts = np.asarray(sr.shape.points, dtype=np.float64)
        if not len(pts):
            continue
        ci = len(rows)
        rows.append(rec)
        parts = list(sr.shape.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            ring = thin(pts[a:b])
            if len(ring) < 4:
                continue
            q = np.round(ring / SCALE).astype(np.int64)
            steps.append(np.diff(q, axis=0, prepend=np.zeros((1, 2), np.int64)))
            ring_n.append(len(q))
            ring_c.append(ci)
    d = np.concatenate(steps)
    # each ring starts from (0, 0): its first step is absolute, the cumsum restarts at every ring
    starts = np.concatenate([[0], np.cumsum(ring_n)])
    fld = lambda k: np.array([str(r[k]).strip() for r in rows])
    wr = shapefile.Reader(cwa_shp)
    wn = [f[0] for f in wr.fields[1:]]
    offices = [dict(zip(wn, r)) for r in wr.records()]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, scale=SCALE, ring_d=d.astype(np.int32), ring_start=starts.astype(np.int64), ring_county=np.array(ring_c, np.int32),
        state=fld("STATE"), name=fld("COUNTYNAME"), fips=fld("FIPS"), cwa=np.array([str(r["CWA"]).strip()[:3] for r in rows]),
        tz=fld("TIME_ZONE"), fe=fld("FE_AREA"), lon=np.array([float(r["LON"]) for r in rows]), lat=np.array([float(r["LAT"]) for r in rows]),
        wfo=np.array([str(o["WFO"]).strip() for o in offices]), wfo_city=np.array([str(o["CITY"]).strip() for o in offices]),
        wfo_st=np.array([str(o["ST"]).strip() for o in offices]))
    print(f"{len(rows)} counties, {len(ring_n)} rings, {len(d)} vertices, {len(offices)} offices -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parents[1] / "data" / "nws" / "counties.npz"))

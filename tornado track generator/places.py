"""The generator's own places: towns (Census incorporated places, with population), Census-designated places and
named hamlets (GeoNames), in data/places.csv.gz, built by fetch_places.py.  Separate from the sim's cities.csv.

    load() -> [{"name", "state", "lat", "lon", "pop", "kind"}]    kind: "town" | "cdp" | "hamlet" (pop 0)
"""
from __future__ import annotations

import csv
import functools
import gzip
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATH = HERE / "data" / "places.csv.gz"
_warned = False


@functools.lru_cache(maxsize=1)
def load() -> list[dict]:
    """Every place, once per process.  Without the places file: OARHT's cities.csv (towns only), with a warning."""
    global _warned
    if not PATH.exists():
        if not _warned:
            print(f"places: {PATH.relative_to(HERE)} not found, run fetch_places.py; using OARHT's cities.csv")
            _warned = True
        sys.path.insert(0, str(HERE.parent))
        from arhtmodelviewer import geo
        return [dict(c, kind="town") for c in geo.cities()]
    out = []
    with gzip.open(PATH, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append({"name": r["name"], "state": r["state"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                        "pop": float(r["pop"]), "kind": r["kind"]})
    return out

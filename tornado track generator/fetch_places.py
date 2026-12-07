"""Build data/places.csv.gz, the generator's places (see places.py and data/SOURCES.md):

    ..\\runtime\\venv\\Scripts\\python.exe fetch_places.py

  - towns: OARHT's data/cities.csv (Census incorporated places with their population);
  - cdp / hamlet: GeoNames US populated places (PPL, PPLA-PPLA4, PPLC, PPLL) in the lower 48 states and DC that
    are not already a town (same name and state within 3 km, or any town within 1 km): with a population they are
    Census-designated places ("cdp"), without one named hamlets ("hamlet", pop 0).
The GeoNames download (~70 MB) goes to ..\\temp\\geonames and is deleted afterwards.
"""
from __future__ import annotations

import csv
import gzip
import io
import math
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OARHT = HERE.parent
URL = "https://download.geonames.org/export/dump/US.zip"
CODES = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC", "PPLL"}
NOT_LOWER48 = {"AK", "HI"}


def _km(lat0, lon0, lat1, lon1) -> float:
    return 111.2 * math.hypot(lat1 - lat0, (lon1 - lon0) * math.cos(math.radians(lat0)))


def main() -> int:
    rows = []
    with open(OARHT / "data" / "cities.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append([r["name"], r["state"], float(r["lat"]), float(r["lon"]), round(float(r["pop"])), "town"])
            except (KeyError, ValueError):
                continue
    by_name = defaultdict(list)
    grid = defaultdict(list)                      # 0.1 deg cells, for "any town within 1 km"
    for name, st, lat, lon, *_ in rows:
        by_name[(name.casefold(), st)].append((lat, lon))
        grid[(round(lat * 10), round(lon * 10))].append((lat, lon))

    tmp = OARHT / "temp" / "geonames"
    tmp.mkdir(parents=True, exist_ok=True)
    zpath = tmp / "US.zip"
    print("downloading", URL)
    urllib.request.urlretrieve(URL, zpath)
    try:
        with zipfile.ZipFile(zpath) as z, z.open("US.txt") as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                c = line.rstrip("\n").split("\t")
                if len(c) < 15 or c[6] != "P" or c[7] not in CODES or c[10] in NOT_LOWER48 or len(c[10]) != 2:
                    continue
                name, st, lat, lon, pop = c[1], c[10], float(c[4]), float(c[5]), int(c[14] or 0)
                if any(_km(lat, lon, a, b) <= 3.0 for a, b in by_name.get((name.casefold(), st), ())):
                    continue
                cell = (round(lat * 10), round(lon * 10))
                if pop > 0 and any(_km(lat, lon, a, b) <= 1.0 for i in (-1, 0, 1) for j in (-1, 0, 1)
                                   for a, b in grid.get((cell[0] + i, cell[1] + j), ())):
                    continue
                rows.append([name, st, round(lat, 5), round(lon, 5), pop, "cdp" if pop > 0 else "hamlet"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out = HERE / "data" / "places.csv.gz"
    out.parent.mkdir(exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "state", "lat", "lon", "pop", "kind"])
        w.writerows(rows)
    print(dict(Counter(r[5] for r in rows)), "->", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

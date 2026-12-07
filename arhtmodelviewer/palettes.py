"""GR2Analyst / GRLevelX / Supercell-Wx color tables (.pal): the parser, and the table picked for each product
family -- kept on this PC so every device showing the viewer uses the same ones.
Finding them on the computer is library.py's job."""
from __future__ import annotations

import json
import threading

from . import PROJECT

CHOICES = PROJECT / "output" / "cache" / "palette-choices.json"
_CHOICES_LOCK = threading.Lock()


def choices() -> dict:
    """{product family: .pal path or "default"} as last picked on any device."""
    try:
        c = json.loads(CHOICES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in c.items()} if isinstance(c, dict) else {}


def choose(family: str, path: str) -> dict:
    """Remember the table picked for a product family ("default": the built-in colors)."""
    family, path = str(family)[:40], str(path)[:1024]
    if not family:
        raise ValueError("no product family")
    if path != "default" and not path.lower().endswith(".pal"):
        raise ValueError("not a .pal color table")
    with _CHOICES_LOCK:
        c = choices()
        c[family] = path
        CHOICES.parent.mkdir(parents=True, exist_ok=True)
        CHOICES.write_text(json.dumps(c, indent=1), encoding="utf-8")
    return c


def parse_pal(text: str) -> dict:
    """Parse a GR color table into {product, units, scale, offset, stops}.
    A stop is {v, c: [r,g,b,a], c2: [r,g,b,a] | None, solid: bool}."""
    product, units, scale, offset = "", "", 1.0, 0.0
    stops = []
    rf = None
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        vals = val.replace(",", " ").split()
        try:
            if key == "product":
                product = val.strip().upper()
            elif key == "units":
                units = val.strip()
            elif key == "scale":
                scale = float(vals[0])
            elif key == "offset":
                offset = float(vals[0])
            elif key == "rf":
                rf = [int(float(x)) for x in vals[:3]] + [255]
            elif key in ("color", "color4", "solidcolor", "solidcolor4"):
                four = key.endswith("4")
                n = 4 if four else 3
                v = float(vals[0])
                nums = [int(float(x)) for x in vals[1:]]
                c = nums[:n] + ([] if four else [255])
                c2 = None
                if len(nums) >= 2 * n:
                    c2 = nums[n:2 * n] + ([] if four else [255])
                stops.append({"v": v, "c": c, "c2": c2, "solid": key.startswith("solid")})
        except (ValueError, IndexError):
            continue
    stops.sort(key=lambda s: s["v"])
    return {"product": product, "units": units, "scale": scale, "offset": offset,
            "stops": stops, "rf": rf}

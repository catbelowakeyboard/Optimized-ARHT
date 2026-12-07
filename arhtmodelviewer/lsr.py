"""The storm chasers' reports (reports.py) as a GR2Analyst / Supercell-Wx placefile (/poll/reports.txt), laid out as
the National Weather Service's Local Storm Reports: one icon per report where the event was (a tornado where the
tornado was, hail and wind where the chaser met them), the hail size or gust beside it, and on hover the event, its
local time, where (miles and direction from the nearest town, the county), who reported it and their remark.

The icons (/poll/report-icons.png, drawn here) are the page's: a dark disc ringed in the kind's colour (SPC's red
tornado, green hail, blue wind; grey wall cloud, orange rotating wall cloud, yellow funnel cloud) with a white glyph.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .metars import _segment, _triangle, png

ICON = 32
# kind: (icon number, ring colour, the LSR's event name)
KINDS = {"tornado": (1, (255, 43, 43), "TORNADO"), "hail": (2, (46, 204, 113), "HAIL"),
         "wind": (3, (74, 163, 255), "TSTM WND GST"), "wall": (4, (159, 179, 200), "WALL CLOUD"),
         "rotwall": (5, (255, 154, 46), "WALL CLOUD"), "funnel": (6, (255, 224, 102), "FUNNEL CLOUD")}


def _icon(kind: str, ss: int = 4) -> np.ndarray:
    n = ICON * ss
    c = n / 2.0
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    r = np.hypot(xx - c, yy - c)
    body = np.clip(13.0 * ss + 0.5 - r, 0.0, 1.0)
    ring = np.clip(1.3 * ss + 0.5 - np.abs(r - 12.0 * ss), 0.0, 1.0)
    ink = np.zeros((n, n))
    P = lambda x, y: (c + x * ss, c + y * ss)
    line = lambda a, b, w=1.7: _segment(ink, P(*a), P(*b), w * ss, 1.0)
    if kind == "tornado":                                     # a funnel under the cloud base
        line((-7, -6), (7, -6))
        _triangle(ink, [P(-5.5, -4), P(5.5, -4), P(0.5, 7.5)], 1.0)
    elif kind == "hail":                                      # three stones
        for dx, dy, rr in ((-3.5, -2.5, 2.4), (3.0, -1.8, 2.4), (-0.3, 3.4, 2.6)):
            np.maximum(ink, np.clip(rr * ss + 0.5 - np.hypot(xx - c - dx * ss, yy - c - dy * ss), 0.0, 1.0), out=ink)
    elif kind == "wind":                                      # three streaks
        for y, w in ((-3.8, 8.0), (0.0, 10.0), (3.8, 7.0)):
            line((-5.5, y), (-5.5 + w, y))
    elif kind == "funnel":                                    # a funnel that stops short of the ground
        line((-6.5, -5), (6.5, -5))
        _triangle(ink, [P(-4.5, -3.5), P(4.5, -3.5), P(0.0, 3.0)], 1.0)
    else:                                                     # a wall cloud: a block lowered under the base
        line((-7.5, -4.5), (7.5, -4.5))
        _triangle(ink, [P(-3.5, -4.5), P(3.5, -4.5), P(3.5, 1.5)], 1.0)
        _triangle(ink, [P(-3.5, -4.5), P(3.5, 1.5), P(-3.5, 1.5)], 1.0)
        if kind == "rotwall":                                 # turning: an arc round it
            a = np.radians(np.linspace(200.0, 470.0, 10))
            for a0, a1 in zip(a[:-1], a[1:]):
                line((7.5 * np.cos(a0), -0.5 + 7.5 * np.sin(a0)), (7.5 * np.cos(a1), -0.5 + 7.5 * np.sin(a1)), 1.4)
    col = np.array(KINDS[kind][1], float)
    rgb = np.array([10.0, 12.0, 16.0]) * (1.0 - ring[..., None]) + col * ring[..., None]
    rgb = rgb * (1.0 - ink[..., None]) + 255.0 * ink[..., None]
    a = np.maximum(body * 0.92, np.maximum(ring, ink))
    out = np.concatenate([rgb, a[..., None] * 255.0], axis=2).reshape(ICON, ss, ICON, ss, 4).mean(axis=(1, 3))
    return np.rint(out).astype(np.uint8)


_SHEET = None


def icon_sheet() -> bytes:
    """The placefile's icons in one row (PNG), numbered as KINDS."""
    global _SHEET
    if _SHEET is None:
        order = sorted(KINDS, key=lambda k: KINDS[k][0])
        _SHEET = png(np.concatenate([_icon(k) for k in order], axis=1))
    return _SHEET


def _header(icon_url: str, refresh: int) -> list:
    return ["; OARHT: storm reports (tornado, hail, wind, wall cloud, funnel cloud)", "Title: Storm Reports",
            f"RefreshSeconds: {int(refresh)}", "Threshold: 999",
            f'IconFile: 1, {ICON}, {ICON}, {ICON // 2}, {ICON // 2}, "{icon_url}"', 'Font: 1, 11, 1, "Arial"']


def _rows(sim) -> list:
    """(model t, x, y, kind, report) of every report the run holds, oldest first."""
    out = []
    for row in sim.reports.to_json():
        for q in row["reports"]:
            out.append((q["t"], q.get("tx", q["x"]), q.get("ty", q["y"]), "tornado", q))
    for q in sim.reports.storm_json():
        if q.get("kind") in KINDS:
            out.append((q["t"], q["x"], q["y"], q["kind"], q))
    return sorted(out, key=lambda r: r[0])


def placefile(sim, icon_url: str, refresh: int = 15) -> str:
    from . import counties
    lines = _header(icon_url, refresh)
    if sim is None or getattr(sim, "engine", None) is None or getattr(sim, "reports", None) is None:
        return "\n".join(lines) + "\n"
    proj, wc = sim.proj, sim.warnings
    cm = wc.county_map(proj)
    for t, x, y, kind, q in _rows(sim):
        la, lo = (float(np.ravel(v)[0]) for v in proj.inv(np.array([float(x)]), np.array([float(y)])))
        utc = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=sim.start_ms / 1000.0 + float(t))
        ci = cm.at(float(x), float(y)) if cm is not None else None
        loc, zone = counties.local(ci, utc)
        when = f"{loc.hour % 12 or 12}:{loc.minute:02d} {'AM' if loc.hour < 12 else 'PM'} {zone}"
        where = wc.locate(float(x), float(y), proj) or q.get("town", "")
        county = counties.label(ci) if ci is not None else ""
        remark = q.get("desc", "")
        if kind == "tornado" and q.get("off_mi") is not None:
            remark += f". Tornado {q['off_mi']} mi {q.get('toward', '')} of the reporter"
        hover = "\\n".join(s for s in (f"{KINDS[kind][2]}  {when}", where[:1].upper() + where[1:], county,
                                        f"Source: {q.get('who', '')} ({q.get('name', '')})",
                                        remark[:1].upper() + remark[1:] + "." if remark else "") if s)
        hover = hover.replace('"', "'")
        lines += [f"Object: {la:.4f},{lo:.4f}", "Threshold: 999", f'Icon: 0,0,000,1,{KINDS[kind][0]},"{hover}"']
        if kind == "hail" and q.get("hail"):
            lines += ["Color: 46 204 113", f'Text: 22, 0, 1, "{float(q["hail"]):.2f}"']
        elif kind == "wind" and q.get("mph"):
            lines += ["Color: 74 163 255", f'Text: 22, 0, 1, "{int(q["mph"])}"']
        lines.append("End:")
    return "\n".join(lines) + "\n"

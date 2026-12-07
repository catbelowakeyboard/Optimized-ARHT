"""Cold pools added by hand (the user, 2026-11-17: "a cold pool button that manually adds a cold pool for these
where it's lacking ... like a live brush too ... you can set the strength too and the size").

The cold pool brush: strokes painted on the map during a run (ColdBrush), each with its own cooling, size, depth
and time, staying put or moving with the storms, under rain only or everywhere under the stroke.

The cooling: the lowest ``depth`` m's theta' drawn toward ``dT`` x the depth shape (full below DEPTH_FULL x depth,
none above depth), over COLD_TAU s, never warmed and never colder than that.  "Under rain only" weights it by the
rain in the lowest RAIN_Z m (RAIN_Q: none below the first, full above the second), so the pool sits under the
storm's own downdraughts and keeps its shape; the gust front, the rear inflow and the line's tilt then come from the
model.  It is the sensible cooling only: the rain is not evaporated (the radar keeps its echo).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

COLD_TAU = 300.0               # s: how fast the air is drawn toward the cold pool's temperature
COLD_RAMP = 120.0              # s: in at the start, out at the end
DEPTH_FULL = 0.6               # x depth: full cooling below this, none above depth
RAIN_Z = 2000.0                # m: the rain looked at, below this
RAIN_Q = (0.1e-3, 0.5e-3)      # kg/kg of rain: none below the first, full above the second (~30 / ~40 dBZ)
EDGE = 0.6                     # x radius: full inside this, feathered to nothing at the radius
DT_MIN, DT_MAX = 0.5, 12.0     # K of cooling a brush stroke may ask for
SIZE_MIN, SIZE_MAX = 2000.0, 80000.0      # m: the brush's radius
DEPTH_MIN, DEPTH_MAX = 300.0, 3000.0      # m
MIN_MIN, MIN_MAX = 2.0, 120.0             # minutes
MAX_STROKES = 40               # strokes kept at once (the oldest go first)
MAX_POINTS = 400               # points per stroke (a longer one is thinned)

def depth_shape(z_h: np.ndarray, depth: float) -> np.ndarray:
    """0-1 by level: full below DEPTH_FULL x depth, smoothly to none at depth."""
    z0 = DEPTH_FULL * depth
    x = np.clip((depth - np.asarray(z_h, dtype=np.float64)) / max(depth - z0, 1.0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def rain_weight(qr_max, xp=np):
    """0-1 from the most rain in the lowest RAIN_Z m (kg/kg)."""
    a, b = RAIN_Q
    x = xp.clip((qr_max - a) / (b - a), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def edge_weight(d, radius: float, xp=np):
    """0-1 from the distance d (m) to the stroke: full inside EDGE x radius, none past radius."""
    x = xp.clip((radius - d) / max(radius * (1.0 - EDGE), 1.0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def dist_to_path(X, Y, pts: np.ndarray, xp=np):
    """Distance (m) from the points (X, Y) to the polyline ``pts`` ([n, 2] m; one point is a dot)."""
    if len(pts) == 1:
        return xp.sqrt((X - float(pts[0, 0])) ** 2 + (Y - float(pts[0, 1])) ** 2)
    best = None
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        ex, ey = float(bx - ax), float(by - ay)
        L2 = ex * ex + ey * ey
        if L2 <= 1e-6:
            t = 0.0 * X
        else:
            t = xp.clip(((X - float(ax)) * ex + (Y - float(ay)) * ey) / L2, 0.0, 1.0)
        d = xp.sqrt((X - float(ax) - t * ex) ** 2 + (Y - float(ay) - t * ey) ** 2)
        best = d if best is None else xp.minimum(best, d)
    return best


def thin(points, n: int = MAX_POINTS) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) > n:
        pts = pts[np.linspace(0, len(pts) - 1, n).round().astype(int)]
    return pts


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class ColdBrush:
    """One cold pool brush stroke: ``points`` (ground m, where painted at ``t0``), moving at (vx, vy) m/s."""
    id: int
    points: np.ndarray
    radius: float
    dT: float                  # K of cooling at the ground (> 0)
    depth: float
    t0: float
    minutes: float
    keep: bool = False         # until cleared
    rain_only: bool = True
    vx: float = 0.0
    vy: float = 0.0
    status: str = "cooling"
    factor: float = field(default=0.0)

    @classmethod
    def new(cls, bid: int, t: float, points, radius=15000.0, dT=5.0, depth=1500.0, minutes=20.0, keep=False,
            rain_only=True, motion=(0.0, 0.0)):
        pts = thin(points)
        if not len(pts) or not np.all(np.isfinite(pts)):
            raise ValueError("a cold pool stroke needs at least one point on the map")
        return cls(int(bid), pts, float(min(max(radius, SIZE_MIN), SIZE_MAX)),
                   float(min(max(abs(dT), DT_MIN), DT_MAX)), float(min(max(depth, DEPTH_MIN), DEPTH_MAX)),
                   float(t), float(min(max(minutes, MIN_MIN), MIN_MAX)), bool(keep), bool(rain_only),
                   float(motion[0]), float(motion[1]))

    def t1(self) -> float:
        return math.inf if self.keep else self.t0 + 60.0 * self.minutes

    def active(self) -> bool:
        return self.status == "cooling"

    def now(self, t: float) -> np.ndarray:
        """Where the stroke is at time t (it moves at (vx, vy) from where it was painted)."""
        return self.points + np.array([self.vx, self.vy]) * max(t - self.t0, 0.0)

    def step(self, t: float) -> float:
        """Its ramp at time t (0 once over, when it is marked done)."""
        if not self.active():
            self.factor = 0.0
            return 0.0
        if t >= self.t1():
            self.status, self.factor = "done", 0.0
            return 0.0
        self.factor = min(_smooth((t - self.t0) / COLD_RAMP), _smooth((self.t1() - t) / COLD_RAMP))
        return self.factor

    def bbox(self, t: float):
        p = self.now(t)
        return p[:, 0].min() - self.radius, p[:, 1].min() - self.radius, p[:, 0].max() + self.radius, p[:, 1].max() + self.radius

    def to_json(self, t: float) -> dict:
        p = self.now(t)
        return {"id": self.id, "points": [[round(float(a), 1), round(float(b), 1)] for a, b in p],
                "radius": self.radius, "dT": self.dT, "depth": self.depth, "rain_only": self.rain_only,
                "keep": self.keep, "status": self.status, "factor": round(self.factor, 3),
                "left_min": None if self.keep else round(max(self.t1() - t, 0.0) / 60.0, 1),
                "motion": [round(self.vx, 1), round(self.vy, 1)]}


def cool(thp, qr, z_h, depth: float, dT: float, wh, a: float, rain_only: bool, xp=np) -> None:
    """In place: theta' ``thp`` [k, j, i] (a view) cooled toward -dT x depth_shape over the footprint ``wh`` [j, i]
    at rate ``a`` (dt / COLD_TAU x ramp); ``qr`` the same view of rain (for rain_only)."""
    ws = depth_shape(z_h, depth)
    kn = int(np.count_nonzero(ws > 0.0))
    if kn == 0:
        return
    if rain_only:
        kr = max(int(np.count_nonzero(np.asarray(z_h) < RAIN_Z)), 1)
        wh = wh * rain_weight(qr[:kr].max(axis=0), xp)
    wz = xp.asarray(np.ascontiguousarray(ws[:kn], np.float32)).reshape(-1, 1, 1)
    th = thp[:kn]
    tgt = np.float32(-abs(dT)) * wz
    th += (np.float32(a) * wz * wh[None] * xp.minimum(tgt - th, 0.0)).astype(th.dtype)

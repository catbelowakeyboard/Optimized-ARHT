"""The inflow brush (the user, 2026-11-18: "an inflow brush and how strong it is and the size"): strokes painted on the
map during a run.  Under each stroke the lowest ``depth`` m become better storm inflow:

* warmed up to a floor (FLOOR, K of theta' at the ground; never cooled): rain-cooled or stable air under it recovers;
* moistened up to the environment's water vapour x (1 + MOIST) (never dried);
* the wind along the stroke (painted from where the air comes, toward the storm) drawn up to the environment's own
  + PUSH m/s (never slowed): a low-level jet into the storm.  A click (one spot) has no direction: no wind push.

All three by the stroke's strength; full below coldpool.DEPTH_FULL x depth, none above it; full within EDGE x size
of the stroke, feathered to nothing at its size; drawn in over INFLOW_TAU s.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .coldpool import depth_shape, dist_to_path, edge_weight, thin, _smooth  # noqa: F401  (shared shapes)

INFLOW_TAU = 300.0
INFLOW_RAMP = 120.0
STRENGTHS = ("gentle", "normal", "strong", "extreme", "max")
FLOOR = {"gentle": -1.0, "normal": -0.5, "strong": 0.0, "extreme": 1.0, "max": 2.0}     # K of theta' at the ground
MOIST = {"gentle": 0.0, "normal": 0.05, "strong": 0.10, "extreme": 0.15, "max": 0.20}   # x the environment's qv
PUSH = {"gentle": 3.0, "normal": 6.0, "strong": 10.0, "extreme": 14.0, "max": 20.0}     # m/s along the stroke
SIZE_MIN, SIZE_MAX = 2000.0, 80000.0
DEPTH_MIN, DEPTH_MAX = 300.0, 3000.0
MIN_MIN, MIN_MAX = 2.0, 120.0
MAX_STROKES = 40
RH_MAX = 0.98                  # never moistened past this relative humidity (no cloud made by the brush)


def direction(points) -> tuple | None:
    """Unit (ex, ey) from a stroke's first point to its last; None for a click or a closed loop (under 2 km)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return None
    d = p[-1] - p[0]
    L = float(np.hypot(*d))
    return None if L < 2000.0 else (float(d[0] / L), float(d[1] / L))


@dataclass
class InflowBrush:
    id: int
    points: np.ndarray
    radius: float
    strength: str
    depth: float
    t0: float
    minutes: float
    keep: bool = False
    vx: float = 0.0
    vy: float = 0.0
    dir: tuple | None = None
    status: str = "feeding"
    factor: float = field(default=0.0)

    @classmethod
    def new(cls, bid: int, t: float, points, radius=15000.0, strength="normal", depth=1000.0, minutes=20.0,
            keep=False, motion=(0.0, 0.0), push=True):
        pts = thin(points)
        if not len(pts) or not np.all(np.isfinite(pts)):
            raise ValueError("an inflow stroke needs at least one point on the map")
        if strength not in STRENGTHS:
            raise ValueError(f"strength must be one of {', '.join(STRENGTHS)}")
        return cls(int(bid), pts, float(min(max(radius, SIZE_MIN), SIZE_MAX)), strength,
                   float(min(max(depth, DEPTH_MIN), DEPTH_MAX)), float(t), float(min(max(minutes, MIN_MIN), MIN_MAX)),
                   bool(keep), float(motion[0]), float(motion[1]), direction(pts) if push else None)

    @property
    def floor(self) -> float:
        return FLOOR[self.strength]

    @property
    def moist(self) -> float:
        return MOIST[self.strength]

    @property
    def push(self) -> float:
        return PUSH[self.strength] if self.dir is not None else 0.0

    def t1(self) -> float:
        return math.inf if self.keep else self.t0 + 60.0 * self.minutes

    def active(self) -> bool:
        return self.status == "feeding"

    def now(self, t: float) -> np.ndarray:
        return self.points + np.array([self.vx, self.vy]) * max(t - self.t0, 0.0)

    def step(self, t: float) -> float:
        if not self.active():
            self.factor = 0.0
            return 0.0
        if t >= self.t1():
            self.status, self.factor = "done", 0.0
            return 0.0
        self.factor = min(_smooth((t - self.t0) / INFLOW_RAMP), _smooth((self.t1() - t) / INFLOW_RAMP))
        return self.factor

    def bbox(self, t: float):
        p = self.now(t)
        return p[:, 0].min() - self.radius, p[:, 1].min() - self.radius, p[:, 0].max() + self.radius, p[:, 1].max() + self.radius

    def to_json(self, t: float) -> dict:
        p = self.now(t)
        return {"id": self.id, "points": [[round(float(a), 1), round(float(b), 1)] for a, b in p],
                "radius": self.radius, "strength": self.strength, "depth": self.depth, "keep": self.keep,
                "floor": self.floor, "moist": self.moist, "push": self.push,
                "dir": None if self.dir is None else [round(self.dir[0], 3), round(self.dir[1], 3)],
                "status": self.status, "factor": round(self.factor, 3),
                "left_min": None if self.keep else round(max(self.t1() - t, 0.0) / 60.0, 1),
                "motion": [round(self.vx, 1), round(self.vy, 1)]}


def feed(thp, qv, q_env, qsat, wz, wh, floor: float, moist: float, a: float, xp=np) -> None:
    """In place on views [k, j, i] of theta' and qv over the stroke's window: theta' drawn up to ``floor`` x wz, qv up
    to q_env x (1 + moist) (at most RH_MAX of ``qsat``), by footprint wh [j, i] at rate a.  Never cools, never dries."""
    kn = wz.shape[0]
    th, q = thp[:kn], qv[:kn]
    w = (np.float32(a) * wz * wh[None]).astype(th.dtype)
    th += w * xp.maximum(np.float32(floor) * wz - th, 0.0)
    tgt = xp.minimum(q_env * np.float32(1.0 + moist), np.float32(RH_MAX) * qsat)
    q += w * xp.maximum(tgt - q, 0.0)


def push_wind(g, base, e: float, push: float, wz, wh, a: float, xp=np) -> None:
    """In place on a view [k, j, i] of u or v (``e`` the stroke direction's component along it): its component drawn
    up to ``base`` [k] (the environment's, on the model's grid) + push along the stroke, never slowed."""
    if abs(e) < 0.05 or push <= 0.0:
        return
    kn = wz.shape[0]
    f = g[:kn]
    tgt = base + np.float32(push * e)
    d = tgt - f
    f += (np.float32(a) * wz * wh[None] * xp.where(d * np.float32(e) > 0.0, d, 0.0)).astype(f.dtype)

"""Cloud-to-ground lightning over the last hour, for GR2Analyst / Supercell-Wx (/poll/lightning.txt).

Every EVERY model seconds the storms' flash rates (chase.lightning: McCaul et al. 2009, from each column's graupel
flux and ice) give each column a Poisson number of flashes over the interval, CG_SHARE of them to the ground, each at
a random moment of it and a random spot of its column.  The strikes of the last KEEP model seconds are kept and drawn
as PlacefileNation's 60-minute lightning file draws them: its strike icons (ICON_URL), one per 20 minutes of age
(newest 12, then 23, then 34), each with "Strike within last 20 min" on hover.
"""
from __future__ import annotations

import numpy as np

EVERY = 60.0            # s of model time between draws
KEEP = 3600.0           # s: strikes older than this drop off
CG_SHARE = 0.25         # of all flashes, those that reach the ground (IC:CG about 3:1 in severe storms)
JITTER = 500.0          # m: a strike lands anywhere within this of its column's centre
MAX_STRIKES = 30000     # the newest kept beyond that
ICON_URL = "http://placefilenation.com/Placefiles/images/strikes.png"
BINS = ((1200.0, 12, "Strike within last 20 min"), (2400.0, 23, "Strike within last 40 min"),
        (3600.0, 34, "Strike within last 60 min"))
WHOLE = (-1e7, -1e7, 1e7, 1e7)       # km: every patch of the run


class LightningLog:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(int(seed) * 7919 + 11)
        self.t = np.zeros(0)
        self.x = np.zeros(0)
        self.y = np.zeros(0)
        self.last = None

    def reset(self) -> None:
        self.t, self.x, self.y, self.last = np.zeros(0), np.zeros(0), np.zeros(0), None

    def step(self, sim, t: float) -> None:
        """Draw the strikes since the last draw (a rolled-back run starts again).  Caller holds sim.lock."""
        if self.last is not None and t < self.last - 1.0:
            self.reset()
        if self.last is not None and t - self.last < EVERY:
            return
        dt = EVERY if self.last is None else t - self.last
        self.last = t
        from . import chase
        cells = chase.lightning(sim, WHOLE)["cells"]
        if cells:
            c = np.asarray(cells, dtype=float)
            n = self.rng.poisson(np.maximum(c[:, 2], 0.0) * dt * CG_SHARE)
            k = np.repeat(np.arange(len(c)), n)
            if len(k):
                self.t = np.concatenate([self.t, t - dt * self.rng.random(len(k))])
                self.x = np.concatenate([self.x, c[k, 0] * 1000.0 + self.rng.uniform(-JITTER, JITTER, len(k))])
                self.y = np.concatenate([self.y, c[k, 1] * 1000.0 + self.rng.uniform(-JITTER, JITTER, len(k))])
        keep = self.t >= t - KEEP
        if keep.sum() > MAX_STRIKES:
            keep &= self.t >= np.sort(self.t)[-MAX_STRIKES]
        self.t, self.x, self.y = self.t[keep], self.x[keep], self.y[keep]

    def recent(self, now: float, n: int) -> list:
        """The newest ``n`` strikes as [x km, y km, age s, the strike's own model time], newest first (the radar map's lightning layer; the
        time is what tells one strike from another between polls)."""
        order = np.argsort(-self.t)[:n]
        return [[round(float(self.x[i]) / 1000.0, 2), round(float(self.y[i]) / 1000.0, 2), round(now - float(self.t[i])), round(float(self.t[i]), 1)]
                for i in order]

    def placefile(self, proj, now: float, refresh: int = 15) -> str:
        """The strikes of the last hour of model time ``now``, oldest first (the newest drawn on top)."""
        lines = ["Title: 60 Min Lightning", f"RefreshSeconds: {int(refresh)}", 'Font: 1, 12, 1, "Arial"',
                 f"IconFile: 1,30,30,15,15,{ICON_URL}"]
        if proj is not None and len(self.t):
            age = now - self.t
            ok = (age >= -1.0) & (age <= KEEP)
            la, lo = (np.ravel(v) for v in proj.inv(self.x[ok], self.y[ok]))
            age = age[ok]
            lows = [-np.inf] + [b[0] for b in BINS[:-1]]
            for (lim, icon, text), low in reversed(list(zip(BINS, lows))):
                sel = (age > low) & (age <= lim)
                lines += [f"Icon: {a:.5f},{b:.5f},0,1,{icon},{text}" for a, b in zip(la[sel], lo[sel])]
        return "\n".join(lines) + "\n"


def empty_placefile() -> str:
    return LightningLog().placefile(None, 0.0)

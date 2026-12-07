"""Cloud-to-ground lightning over the last hour: the radar map's layer and GR2Analyst / Supercell-Wx's placefile
(/poll/lightning.txt).

Every EVERY model seconds the storms' flash rates (flash_fields: McCaul et al. 2009, from each column's graupel flux
and ice) give the storms a Poisson number of flashes over the interval, CG_SHARE of them to the ground, each at a
random moment of it.  A flash starts in its charging column but does not come down there: a CG's channel runs
sideways for kilometres before it turns down, and it reaches the ground where the charge is carried down with the
precipitation.  So each strike lands in a column of the rain and hail shaft (the precipitation in the lowest LOW_TOP
m) within about SPREAD of its column -- not under a strong low-level updraft, where there is no precipitation to
carry it down (the "lightning hole" of a supercell's BWER) -- and ANVIL_SHARE of them run out under the anvil
(cloud ice above ANVIL_BASE with little precipitation under it) up to a few ANVIL_SPREAD away: the anvil strikes, the
"bolt from the blue" well downshear of the storm.  The strikes of the last KEEP model seconds are kept and drawn as
PlacefileNation's 60-minute lightning file draws them: its strike icons (ICON_URL), one per 20 minutes of age
(newest 12, then 23, then 34), each with "Strike within last 20 min" on hover.
"""
from __future__ import annotations

import math

import numpy as np

EVERY = 60.0            # s of model time between draws
KEEP = 3600.0           # s: strikes older than this drop off
CG_SHARE = 0.25         # of all flashes, those that reach the ground (IC:CG about 3:1 in severe storms)
MAX_STRIKES = 30000     # the newest kept beyond that
ICON_URL = "http://placefilenation.com/Placefiles/images/strikes.png"
BINS = ((1200.0, 12, "Strike within last 20 min"), (2400.0, 23, "Strike within last 40 min"),
        (3600.0, 34, "Strike within last 60 min"))
WHOLE = (-1e7, -1e7, 1e7, 1e7)       # km: every patch of the run

# McCaul et al. (2009, Wea. Forecasting 24, 709-729): the total flash rate density from the model's own fields, per
# column of each storm patch (the parent grids; the nests are too small a share of a storm to matter):
#   F1 = 0.042 w qg   at the -15 C level (w m/s, graupel + hail g/kg)  -- the graupel flux, the storm's charging
#   F2 = 0.20 VII     (vertically integrated ice: graupel, hail, snow and cloud ice, kg/m2) -- its anvil's spread
#   F  = 0.95 F1 + 0.05 F2   flashes per km2 per 5 min
FLASH_MIN = 0.02        # flashes per km2 per 5 min: weaker columns start none
# where the strikes come down
LOW_TOP = 3000.0        # m: the precipitation shaft is the rain, graupel, hail and snow below this
HOLE_W = (5.0, 15.0)    # m/s of updraft below LOW_TOP: the shaft takes strikes fully under the first, none past the second
SPREAD = 5000.0         # m: a strike's distance from its charging column (a Gaussian's sigma)
ANVIL_SHARE = 0.10      # of the strikes, those that run out under the anvil
ANVIL_BASE = 7000.0     # m: the anvil is the cloud ice above this ...
ANVIL_DRY = 0.5         # kg/m2: ... where the shaft under it holds less precipitation than about this
ANVIL_SPREAD = 15000.0  # m: an anvil strike's distance from its column (a Gaussian's sigma)
MAX_REACH = 160         # cells: the farthest (in cells) a strike is looked for from its column


def flash_fields(p) -> dict | None:
    """One patch's lightning fields on the device: F (flashes per km2 per 5 min, each column), z15 (m: the -15 C
    level), top (m: the cloud top), land (where strikes come down: the precipitation shaft's mass, kg/m2, less where a
    strong low-level updraft is) and anvil (the anvil's ice, kg/m2, where little precipitation is under it); with the
    patch's x0, y0 and dx (m).  None for a patch with no state or a warm-rain scheme (no graupel, no charging)."""
    import cupy as cp
    st, env = p.state, p.env
    if st is None or getattr(st, "w", None) is None:
        return None
    nz = len(env.z_h)
    zh_np = np.asarray(env.z_h, np.float32)
    zh = cp.asarray(zh_np)
    zw = np.asarray(env.z_w, np.float32)
    dz = cp.asarray(zw[1:nz + 1] - zw[:nz])[:, None, None]
    thb = st.thb if getattr(st, "thb", None) is not None and st.thb.ndim == 3 else \
        cp.asarray(np.asarray(env.base.thb, np.float32)[:nz])[:, None, None]
    pr = st.p[:nz]
    T = (st.thp[:nz] + thb) * (pr / 1e5) ** 0.2857
    rho = pr / (287.04 * T)
    rimed = None
    for name in ("qg", "qh"):
        a = getattr(st, name, None)
        if a is not None:
            rimed = a[:nz] if rimed is None else rimed + a[:nz]
    if rimed is None:
        return None
    ice = rimed
    for name in ("qi", "qs"):
        a = getattr(st, name, None)
        if a is not None:
            ice = ice + a[:nz]
    vii = (rho * ice * dz).sum(axis=0)
    cold = T <= 258.15
    has = cold.any(axis=0)
    k = cp.argmax(cold, axis=0)
    w = 0.5 * (st.w[:nz] + st.w[1:nz + 1])
    wk = cp.take_along_axis(w, k[None], axis=0)[0]
    gk = cp.take_along_axis(rimed, k[None], axis=0)[0] * 1000.0
    F = cp.where(has, 0.95 * 0.042 * cp.maximum(wk, 0.0) * gk + 0.05 * 0.20 * vii, 0.0)
    cloud = ice >= 1e-5
    top = cp.where(cloud.any(axis=0), zh[nz - 1 - cp.argmax(cloud[::-1], axis=0)], 0.0)
    # the precipitation shaft and the anvil
    precip = rimed
    for name in ("qr", "qs"):
        a = getattr(st, name, None)
        if a is not None:
            precip = precip + a[:nz]
    kl = max(int(np.searchsorted(zh_np, LOW_TOP)), 1)
    shaft = (rho[:kl] * cp.maximum(precip[:kl], 0.0) * dz[:kl]).sum(axis=0)
    wlow = w[:kl].max(axis=0)
    land = shaft * cp.clip((HOLE_W[1] - wlow) / (HOLE_W[1] - HOLE_W[0]), 0.0, 1.0)
    ka = int(np.searchsorted(zh_np, ANVIL_BASE))
    up = (rho[ka:] * cp.maximum(ice[ka:], 0.0) * dz[ka:]).sum(axis=0) if ka < nz else cp.zeros_like(shaft)
    anvil = up * cp.exp(-shaft / ANVIL_DRY)
    return {"F": F, "z15": zh[k], "top": top, "land": land, "anvil": anvil,
            "x0": float(p.world_x0()), "y0": float(p.world_y0()), "dx": float(env.grid.dx)}


def storm_fields(sim) -> list:
    """Every patch's flash fields on the host, cut to the box round its flashing columns that strikes can reach:
    [{"F" (flashes/s each cell), "land", "anvil", "x0", "y0", "dx"}, ...].  Caller holds sim.lock."""
    import cupy as cp
    out = []
    for p in list(sim.engine.patches):
        ff = flash_fields(p)
        if ff is None:
            continue
        F = ff["F"]
        on = F >= FLASH_MIN
        if not bool(on.any()):
            continue
        dx = ff["dx"]
        rows, cols = cp.nonzero(on.any(axis=1))[0], cp.nonzero(on.any(axis=0))[0]
        m = min(MAX_REACH, int(math.ceil(3.0 * ANVIL_SPREAD / dx)))
        ny, nx = F.shape
        j0, j1 = max(int(rows[0]) - m, 0), min(int(rows[-1]) + m + 1, ny)
        i0, i1 = max(int(cols[0]) - m, 0), min(int(cols[-1]) + m + 1, nx)
        sl = (slice(j0, j1), slice(i0, i1))
        rate = cp.where(on, F, 0.0)[sl] * (dx / 1000.0) ** 2 / 300.0
        out.append({"F": cp.asnumpy(rate), "land": cp.asnumpy(ff["land"][sl]), "anvil": cp.asnumpy(ff["anvil"][sl]),
                    "x0": ff["x0"] + i0 * dx, "y0": ff["y0"] + j0 * dx, "dx": dx})
    return out


def land_strikes(rng, f: dict, n: int):
    """``n`` ground strikes of one patch's fields ``f`` (storm_fields): (x m, y m) arrays.  Each starts in a column
    picked by its flash rate and lands in the precipitation shaft round it (the anvil, for ANVIL_SHARE of them),
    weighted by the shaft's mass and a Gaussian of the distance; with no shaft in reach, under its own column."""
    F, dx = f["F"], f["dx"]
    ny, nx = F.shape
    xs, ys = np.empty(n), np.empty(n)
    if n == 0:
        return xs, ys
    src = rng.choice(F.size, n, p=(F / F.sum()).ravel())
    anv = rng.random(n) < ANVIL_SHARE
    k = 0
    keys, counts = np.unique(src * 2 + anv, return_counts=True)
    for key, cnt in zip(keys, counts):
        c, a = divmod(int(key), 2)
        j, i = divmod(c, nx)
        sig = (ANVIL_SPREAD if a else SPREAD) / dx
        m = min(MAX_REACH, int(math.ceil(3.0 * sig)))
        j0, j1, i0, i1 = max(j - m, 0), min(j + m + 1, ny), max(i - m, 0), min(i + m + 1, nx)
        wf = (f["anvil"] if a else f["land"])[j0:j1, i0:i1]
        dj = (np.arange(j0, j1) - j)[:, None]
        di = (np.arange(i0, i1) - i)[None, :]
        wt = np.maximum(wf, 0.0) * np.exp(-(dj * dj + di * di) / (2.0 * sig * sig))
        tot = float(wt.sum())
        if tot > 0.0 and np.isfinite(tot):
            pick = rng.choice(wt.size, cnt, p=(wt / tot).ravel())
            pj, pi = np.divmod(pick, i1 - i0)
            pj, pi = pj + j0, pi + i0
        else:                                           # no shaft in reach: under its own column
            pj, pi = np.full(cnt, j), np.full(cnt, i)
        xs[k:k + cnt] = f["x0"] + (pi + rng.random(cnt)) * dx
        ys[k:k + cnt] = f["y0"] + (pj + rng.random(cnt)) * dx
        k += cnt
    return xs, ys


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
        for f in storm_fields(sim):
            n = int(self.rng.poisson(max(float(f["F"].sum()), 0.0) * dt * CG_SHARE))
            if not n:
                continue
            x, y = land_strikes(self.rng, f, n)
            self.t = np.concatenate([self.t, t - dt * self.rng.random(n)])
            self.x = np.concatenate([self.x, x])
            self.y = np.concatenate([self.y, y])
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

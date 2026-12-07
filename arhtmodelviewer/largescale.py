"""Large-scale ascent during a run: the slow synoptic lift ahead of a trough (QG ascent, a few cm/s peaking in
the mid troposphere) that keeps destabilizing a cool-season warm sector for hours -- why 1000-1500 J/kg days
with strong forcing keep their storms going.  A single-sounding run held its sounding fixed (steady
environment), so a storm lived only on the instability it started with.

Cloud-resolving models' large-scale forcing (e.g. the GATE / ARM case set-ups): the environment's theta and
qv change at -w_ls(z) d(theta)/dz and -w_ls(z) dqv/dz, from its own (lifted) profile, horizontally uniform:
the mid levels cool (the stable profile lifted), the moisture deepens, caps wear away from above the
boundary layer.  w_ls(z) = W sin(pi z / H) below H.

Everything that holds a run to its environment follows the lifted one: every patch and nest gets the same
tendency each step, the steady-environment reference column too (its target profile with it, so the drift
correction keeps the lift), the rim and air-mass relaxation aim at it (forcing.env_targets), new patches start
in it and the patches' edge tables are renewed from it every REFRESH s (Environment.ls_dth / ls_dqv)."""
from __future__ import annotations

import numpy as np

REFRESH = 300.0          # s of model time between renewals of the patches' edge tables
# The lifted environment is kept below RH_MAX: a layer the ascent brought to saturation everywhere at once
# (a 1-1.4 km cloud deck at 101-104 % on a GFS sounding) condensed in every column together, and the uniform
# latent heating above a CIN-free boundary layer broke into rows of popcorn cells across whole patches.  The
# excess leaves as if it rained out (the deck a real ascent would make, not a sheet of storms).
RH_MAX = 0.99
# A run can set its own cap (settings large_scale.rh_max, 2026-11-10): lower leaves the lifted layer short of
# saturation, so less of it rains out as drizzle and popcorn cells while the cooling (the instability) stays.
RH_MAX_RANGE = (0.80, 0.99)
# A run can also stop the ascent (settings large_scale.end_min, 2026-11-10): the lift tapers to nothing over the
# END_TAPER s before +end_min and stays off; the environment keeps what it was lifted to.  An all-run ascent kept
# destabilizing the whole domain, so once the first storms matured the warm sector filled with new cells (a
# training line by ~+160 on the April 12 2020 sounding).  0 = all run.
END_TAPER = 600.0
# ... and dry the lifted layer back down once it has stopped (settings large_scale.rh_after, 2026-11-10): the cap
# goes from rh_max to rh_after over DRY_RAMP s after +end_min, the excess vapour out as before.  At 99 % the lifted
# layer stayed saturated after the ascent ended, so any small lift (outflow, gravity waves) kept starting new cells:
# 60-78 updrafts by +190..+240, raining into each other's inflow.  0 = keep rh_max.
DRY_RAMP = 1200.0
DRY_BASE = 1000.0        # m: only the air above is dried back; the storms' inflow layer below keeps its moisture


class LargeScaleAscent:
    def __init__(self, env, w_cms: float, top_km: float = 10.0, rh_max: float = RH_MAX, end_min: float = 0.0,
                 rh_after: float = 0.0, on: float = 1.0):
        self.env = env
        self.rh_max = min(max(float(rh_max), RH_MAX_RANGE[0]), RH_MAX_RANGE[1])
        ra = float(rh_after or 0.0)
        self.rh_after = min(max(ra, RH_MAX_RANGE[0]), self.rh_max) if ra > 0.0 and end_min else self.rh_max
        self.rh_now = self.rh_max  # the cap this step
        self.w_peak = float(w_cms) / 100.0
        self.top = float(top_km) * 1000.0
        self.end_s = max(float(end_min or 0.0), 0.0) * 60.0
        # the taper's factor now (1 = full ascent, 0 = stopped); 0 for an ascent started during a run (set_live),
        # which then comes in over END_TAPER s
        self.on = min(max(float(on), 0.0), 1.0)
        zh = np.asarray(env.z_h, dtype=np.float64)
        self._shape()
        nz = len(zh)
        # an ascent started during a run keeps what the environment already holds (its spin-up, the followed
        # reference column); at a run's start there is none yet
        if getattr(env, "ls_dth", None) is None or getattr(env, "ls_dqv", None) is None:
            env.ls_dth = np.zeros(nz)
            env.ls_dqv = np.zeros(nz)
        else:
            env.ls_dth = np.broadcast_to(np.asarray(env.ls_dth, dtype=np.float64), (nz,)).copy()
            env.ls_dqv = np.broadcast_to(np.asarray(env.ls_dqv, dtype=np.float64), (nz,)).copy()
        self._next_refresh = REFRESH
        self.lift_m = 0.0          # how far the peak level has been lifted (m)
        self._bal = self._balanced()

    def _shape(self) -> None:
        """w_ls(z) from the peak and the top: W sin(pi z / H) below H."""
        zh = np.asarray(self.env.z_h, dtype=np.float64)
        self.w = np.where(zh < self.top, self.w_peak * np.sin(np.pi * np.clip(zh / self.top, 0, 1)), 0.0)

    def set_live(self, t: float, w_cms=None, top_km=None, rh_max=None, end_min=None, rh_after=None,
                 stop: bool = False) -> list:
        """Changed during the run (the page's ascent boxes, 2026-11-11); None leaves a setting as it is.  Nothing
        jumps: the ascent still eases in and out over END_TAPER s and the humidity cap comes down over DRY_RAMP s
        (advance's rate limits), and the environment keeps what it has been lifted to.  ``stop`` (or 0 cm/s, or a
        stop time already past) tapers it off from now; a stop time of 0 (all run) or a later one after it
        stopped brings it back.  Returns what changed, in words, for the run's Log."""
        said = []
        t = float(t)
        if w_cms is not None:
            w = min(max(float(w_cms), 0.0), 30.0)
            if w <= 0.0:
                stop = True                       # the old strength tapers off (the boxes keep the next run's 0)
            elif abs(w - self.w_peak * 100.0) > 1e-6:
                said.append(f"{self.w_peak * 100.0:g} -> {w:g} cm/s")
                self.w_peak = w / 100.0
        if top_km is not None:
            top = min(max(float(top_km), 4.0), 16.0) * 1000.0
            if abs(top - self.top) > 1.0:
                said.append(f"top {self.top / 1000.0:g} -> {top / 1000.0:g} km")
                self.top = top
        self._shape()
        if rh_max is not None:
            rh = min(max(float(rh_max), RH_MAX_RANGE[0]), RH_MAX_RANGE[1])
            if abs(rh - self.rh_max) > 1e-6:
                said.append(f"humidity up to {self.rh_max * 100:g} -> {rh * 100:g} %")
                self.rh_max = rh
        if rh_after is not None:
            ra = float(rh_after or 0.0)
            ra = min(max(ra, RH_MAX_RANGE[0]), self.rh_max) if ra > 0.0 else self.rh_max
            if abs(ra - self.rh_after) > 1e-6:
                said.append("no dry-back" if ra >= self.rh_max else f"dry back to {ra * 100:g} % after it stops")
            self.rh_after = ra
        self.rh_after = min(self.rh_after, self.rh_max)
        already_off = 0.0 < self.end_s <= t + 1.0 and self.on <= 0.0
        if stop:
            if already_off:
                end_min = None                    # stopped already: its stop time and dry-back stay as they are
                said.append("already stopped")
            else:
                end_min = t / 60.0
        if end_min is not None:
            new = max(float(end_min), 0.0) * 60.0
            if abs(new - self.end_s) > 1.0:
                if new <= 0.0:
                    self.end_s = 0.0
                    said.append("all run" + (" (coming back in over 10 min)" if self.on < 1.0 else ""))
                elif new <= t + 1.0 and already_off:
                    pass                          # stopped already and stays so (its dry-back carries on)
                else:
                    # not sooner than the taper allows from where it is now
                    self.end_s = max(new, t + END_TAPER * self.on)
                    said.append(f"stops at +{self.end_s / 60.0:.0f} min (tapering off over the "
                                f"{(self.end_s - t) / 60.0:.0f} min before)" if self.end_s > t + 1.0 else "stopped")
        return said

    def snapshot(self) -> tuple:
        """What a rollback puts back besides the offsets (engine._save_checkpoint)."""
        return self.lift_m, self.on, self.rh_now

    def restore(self, snap) -> None:
        if isinstance(snap, tuple):
            self.lift_m, self.on, self.rh_now = snap
        else:                                         # an older checkpoint: the lift alone
            self.lift_m = float(snap)
        self.reset_balance()

    def _balanced(self):
        """(mu', phi' (nz+1,)) of the environment column as lifted so far, hydrostatically balanced -- what
        Environment._lifted gives a new patch, so the patches it is added to keep the same pressure."""
        env = self.env
        qv0 = np.asarray(getattr(env, "qv_env_h", env.qv_f(env.z_h)), dtype=np.float64)
        mup, php = env.balance(np.asarray(env.ls_dth, dtype=np.float64)[:, None],
                               np.maximum(qv0 + env.ls_dqv, 1e-7)[:, None])
        return float(mup[0]), np.asarray(php[:, 0], dtype=np.float64)

    def tendencies(self):
        """(dtheta/dt, dqv/dt) per half level (K/s, kg/kg/s) from the environment as lifted so far."""
        env = self.env
        zh = np.asarray(env.z_h, dtype=np.float64)
        th = np.asarray(env.base.thb, dtype=np.float64) + env.ls_dth
        qv = np.asarray(getattr(env, "qv_env_h", env.qv_f(env.z_h)), dtype=np.float64) + env.ls_dqv
        w = self.w * self.on
        return -w * np.gradient(th, zh), -w * np.gradient(qv, zh)

    def factor(self, t: float) -> float:
        """The ascent's share at model time t (s): 1 all run without an end time, else 1 until END_TAPER s before
        it, down linearly to 0 at it, 0 after."""
        if self.end_s <= 0.0:
            return 1.0
        return min(max((self.end_s - float(t)) / END_TAPER, 0.0), 1.0)

    def rh_cap(self, t: float) -> float:
        """The humidity cap at model time t (s): rh_max, then down to rh_after over DRY_RAMP s after the end time."""
        if self.end_s <= 0.0 or self.rh_after >= self.rh_max:
            return self.rh_max
        f = min(max((float(t) - self.end_s) / DRY_RAMP, 0.0), 1.0)
        return self.rh_max + (self.rh_after - self.rh_max) * f

    def advance(self, dt: float, t: float | None = None):
        """One step: the environment's offsets moved on, and the step's increments returned (device): theta'
        and qv (nz, 1, 1), mu' (scalar) and phi' (nz+1, 1, 1) -- the column kept in hydrostatic balance.  Without
        the mu' / phi' part a patch's air drifted out of balance with the air of a patch grown or merged later
        (built balanced): the seam's pressure jump lifted an uncapped warm sector into rows of popcorn cells."""
        import cupy as cp
        env = self.env
        if t is not None:
            # each at most as fast as its own ramp (the end time's taper, the dry-back), so a change made during
            # the run eases in; a run nobody changes follows factor() and rh_cap() exactly as before
            step = float(dt) / END_TAPER
            f = self.factor(t)
            self.on = f if abs(f - self.on) <= step * (1.0 + 1e-6) else self.on + (step if f > self.on else -step)
            target = self.rh_cap(t)
            down = max(self.rh_max - self.rh_after, 0.05) * float(dt) / DRY_RAMP
            self.rh_now = target if target >= self.rh_now - down * (1.0 + 1e-6) else self.rh_now - down
        tth, tq = self.tendencies()
        dth, dq = tth * dt, tq * dt
        qv_env = np.asarray(getattr(env, "qv_env_h", env.qv_f(env.z_h)), dtype=np.float64)
        dq = np.maximum(dq, -(qv_env + env.ls_dqv))          # never below dry
        env.ls_dth = env.ls_dth + dth
        # never above the run's cap (RH_MAX by default): the excess vapour out (as rain), from the column as lifted now
        from .sounding import qv_sat
        pb = np.asarray(env.base.pb, dtype=np.float64)
        T = (np.asarray(env.base.thb, dtype=np.float64) + env.ls_dth) * (pb / 1.0e5) ** (287.0 / 1004.5)
        rh = np.where(np.asarray(env.z_h, dtype=np.float64) >= DRY_BASE, self.rh_now, self.rh_max)
        cap = rh * qv_sat(pb, T) - (qv_env + env.ls_dqv)
        dq = np.minimum(dq, cap)
        env.ls_dqv = env.ls_dqv + dq
        self.lift_m += self.w_peak * self.on * dt
        cache = env.__dict__.setdefault("_dev_cache", {})
        cache.pop("ls_thp", None)
        cache.pop("ls_qv", None)
        mup0, php0 = self._bal
        self._bal = self._balanced()
        return (cp.asarray(dth, dtype=cp.float32)[:, None, None], cp.asarray(dq, dtype=cp.float32)[:, None, None],
                float(self._bal[0] - mup0), cp.asarray(self._bal[1] - php0, dtype=cp.float32)[:, None, None])

    def reset_balance(self) -> None:
        """After the offsets were put back (a rollback): the balanced column from them."""
        self._bal = self._balanced()

    def due_refresh(self, t: float) -> bool:
        if t >= self._next_refresh:
            self._next_refresh = t + REFRESH
            self.env._bsnap = None           # the edge tables' column, from the lifted environment
            return True
        return False

    def describe(self) -> dict:
        k5 = int(np.argmin(np.abs(np.asarray(self.env.z_h) - 5000.0)))
        return {"w_cms": self.w_peak * 100.0, "top_km": self.top / 1000.0, "rh_max": self.rh_max, "on": round(self.on, 3),
                "end_min": self.end_s / 60.0, "now_cms": round(self.w_peak * 100.0 * self.on, 2),
                "rh_after": self.rh_after, "rh_now": round(self.rh_now, 3),
                "lift_m": round(self.lift_m),
                "dth_5km": round(float(self.env.ls_dth[k5]), 2)}

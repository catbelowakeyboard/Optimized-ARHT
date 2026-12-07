"""Hook & notch physics: the low-level mesocyclones of mature storms, followed by the engine.

A 1 km grid resolves a supercell's low-level mesocyclone about twice too broad and too weak (its effective
resolution is ~6-7 dx), so the rain falling from the echo overhang is not carried round it the way a real
one carries it: the hook wraps at the wrong radius, gpuwm's mixing (K_h = 3 K_m, ~1000 m2/s in a storm) wears
its neck away, and the tornado ends up in clear air beside its storm.  MesoTracker finds each mesocyclone the
radar would anchor a hook on (radar.connect_hooks' rule), measures its resolved circulation and how far that
falls short of a realistic core, and grows a weight g over minutes once the storm is mature and the couplet
established.  forcing.apply_hook_wrap then carries the storm's own falling precipitation by the missing part
of the circulation or, where the grid already turns it that fast (it mostly does, outside the core), by K_PROP
of its own turning (an exactly non-divergent swirl: no rain made or lost, never brighter than the core that
feeds it) and keeps the hook and the inflow notch from being smeared (falling drops do not follow the
turbulent eddies: Csanady's crossing trajectories).  Host state only, in world metres: patches merge and
move, the mesocyclones keep their own ids.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

MESO_EVERY = 30.0             # s of model time between looks
MESO_MAX = 32                 # candidates per patch, strongest first (a fixed domain is one patch: an outbreak's
                              # every supercell; more than this is noted once, MesoTracker.update)
MESO_REACH = 4000.0           # m (+ MESO_DRIFT x the time since): a candidate continues a mesocyclone
MESO_DRIFT = 30.0             # m/s
MESO_SPEED = 45.0             # m/s: its motion at most
MESO_EDGE_KM = 10.0           # km kept clear of a patch's rim (+ its relax zone) to be found at all
# No hook before the storm is about to make a tornado (the user, 2026-11-03: their supercells grew hooks long
# before any tornado): the couplet must reach what a forecaster warns on (warnings_auto.TOR_VROT, 12 m/s; on
# finer grids, where the same storm reads stronger, 0.75 of radar._hook_vrot's full value) and hold it, or a
# tornado be followed at it already.  The hook then grows over RAMP_UP as the tornado comes.
V_ON_HOOK = 0.75              # x radar._hook_vrot's full value at least (13.5 m/s at 500 m)
V_HOLD = 0.80                 # x the onset: keeps counting (9.6 m/s on 1 km)
MESO_CONFIRM = 300.0          # s held: established (two volume scans)
MESO_GAP = 180.0              # s: a dip this long pauses it, longer ends it
TORNADO_HOLD = True           # a tornado followed at the mesocyclone (sim._tornado_near) counts as established
MESO_KEEP = 1200.0            # s an ended mesocyclone still lends its storm's age ...
MESO_INHERIT = 10000.0        # m ... to a new one this near (cyclic mesocyclogenesis: the storm stays mature)
TRACK_LINK = 15000.0          # m: deep-updraft tracks seen within TRACK_SEEN s this near give the storm its age
TRACK_SEEN = 180.0            # s
W_UP = 3.0                    # m/s at 1-1.5 km within 3 km: a mesocyclone with its updraft, not a gust-front couplet
Q_SRC = (0.5e-3, 1.5e-3)      # kg/kg of precipitation at 0.5-3 km within 4 km: none .. full (rain within reach to wrap)
RFD = (0.3, 1.0)              # K below the environment: the coldest ground theta' within 6 km, none .. full
UNDERCUT = (7.0, 10.0)        # K below: the mean within 1.5 km this cold, full .. none (no more rain into an undercut circulation)
RAMP_UP, RAMP_DOWN = 720.0, 480.0     # s from none to full and back (applied as smoothstep(g): half at 6 min)
Z_BAND = (250.0, 1500.0)      # m: the layer the circulation is measured in
GAMMA_R = (3000.0, 4000.0)    # m: the ring its circulation is taken on (1 km keeps it, though it spreads the core)
EMA_TAU = 90.0                # s
VROT_TAU = 60.0               # s
NR = 13                       # rings of the resolved tangential wind: 0 .. 6 km every 500 m
RING_DR = 500.0
R_M = (1200.0, 1800.0)        # m: the target core's radius, half the resolved one within these ...
R_M_HP = 200.0                # ... plus up to this on a heavy-precipitation storm
HP_Q = (2.5e-3, 4.0e-3)       # kg/kg: q_src from which a storm counts as HP, fully at the second
OMEGA_TOT = 0.010             # 1/s: the target turns no faster than this (a near-closed curl, not a ring)
# The proportional swirl (the user, 2026-11-03).  Measured on their saved storm, a 1 km grid already turns a
# mature mesocyclone as fast as the target above outside ~2 km (it holds the right circulation there, and the
# target is that circulation), and OMEGA_TOT caps the target under it inside: the missing-circulation swirl
# added at most 0.08 m/s and the hook did not move.  So the rain is also carried as if the mesocyclone turned
# K_PROP faster than the model's own, wherever that is more than the missing part: a deliberate enhancement
# (x the user's gain, smoothstep(g) and hook_scale like the rest), still only the falling precipitation, never
# the wind.  0 is the missing-circulation swirl alone.
K_PROP = 0.3                  # x the model's own tangential wind (1 km: ~4.5 m/s at 3 km, ~50 deg more turn in 10 min)
R_PROP = (500.0, 1500.0)      # m: from none to full over these (the core, where the tornado is, turns as the model turns it)
DV_MAX = 10.0                 # m/s added at most (about half an orbit at r_m while the rain falls)
R_OUT = 4500.0                # m: nothing added beyond ...
R_TAPER = 3000.0              # ... tapered from here
NPSI = 64                     # streamfunction samples, 0 .. R_OUT

def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def hook_scale(dx: float) -> float:
    """How much of a mesocyclone a grid of ``dx`` leaves unresolved: 1 on 1 km and coarser, a third on 500 m,
    none on 250 m (it resolves the core itself)."""
    return min(1.0, max(0.0, (dx - 250.0) / 750.0))


def _ramp(x: float, a: float, b: float) -> float:
    return min(1.0, max(0.0, (x - a) / (b - a)))


def smooth(g: float) -> float:
    g = min(1.0, max(0.0, g))
    return g * g * (3.0 - 2.0 * g)


@dataclass
class Meso:
    id: int
    x: float                      # ground m at t_obs
    y: float
    vx: float                     # ground m/s
    vy: float
    t_obs: float
    born: float
    storm_born: float             # the storm's age: a running minimum, never reset by updraft ids or rollbacks
    vrot: float                   # m/s, smoothed over VROT_TAU
    t_upd: float = 0.0
    on: bool = False
    est: float = 0.0              # s the couplet has held
    gap: float = 0.0              # s it has been missing or weak
    found: bool = True
    g0: float = 0.0               # g(t) = g0 + gdot (t - t_g), clamped between g0 and g_tgt: exact, deterministic
    t_g: float = 0.0
    g_tgt: float = 0.0
    gdot: float = 0.0
    gamma: float | None = None    # m2/s, its circulation on GAMMA_R
    vres: np.ndarray | None = None    # m/s, the resolved tangential wind on the rings
    rmw: float = 0.0
    r_m: float = R_M[0]
    hp: float = 0.0
    q_src: float = 0.0
    w_up: float = 0.0
    rfd: float = 0.0
    tc: float = 0.0
    mu_ref: float = 0.0
    dhx: float = 0.0              # unit vector toward where the storm-relative inflow comes from
    dhy: float = 0.0
    psi: np.ndarray | None = None
    swirl: bool = True
    ended: float | None = None

    def g(self, t: float) -> float:
        v = self.g0 + self.gdot * (t - self.t_g)
        return min(max(v, min(self.g0, self.g_tgt)), max(self.g0, self.g_tgt))

    def at(self, t: float) -> tuple:
        return self.x + self.vx * (t - self.t_obs), self.y + self.vy * (t - self.t_obs)

    def to_json(self, t: float) -> dict:
        x, y = self.at(t)
        return {"id": self.id, "x": x, "y": y, "vrot": round(self.vrot, 1), "est": round(self.est),
                "age": round(t - self.storm_born), "g": round(self.g(t), 3), "target": round(self.g_tgt, 3),
                "gamma": round(self.gamma or 0.0), "r_m": round(self.r_m), "hp": round(self.hp, 2),
                "q_src": round(1000.0 * self.q_src, 2), "rfd": round(self.rfd, 1), "tc": round(self.tc, 1)}


@dataclass
class Active:
    """The mesocyclones a step's hook forcing acts on: rows (n, 8) of ground x, y (m), smoothstep(g), r_m (m),
    dhx, dhy, mu_ref (Pa), swirl (0/1), their streamfunctions psi (n, NPSI) in m2/s on the base grid, and the
    base grid's hook_scale."""
    rows: np.ndarray
    psi: np.ndarray
    f_base: float


class MesoTracker:
    def __init__(self):
        self.live: list[Meso] = []
        self.ended: list[Meso] = []
        self.next_id = 1
        self.t = -1.0e30
        self.version = 0
        self.cap_noted = False

    # ------------------------------------------------------------ looking
    def update(self, eng, t: float) -> None:
        """Find the mesocyclones on the base patches at model time t (the grid's offset already at t), follow
        them, and set where each one's weight g is heading."""
        if t < self.t - 1.0:                    # rolled back without a snapshot (the engine restores one)
            self.live = [m for m in self.live if m.born <= t]
            self.ended = [m for m in self.ended if m.born <= t]
            for m in self.live:
                m.g0, m.t_g, m.gdot = m.g(t), t, 0.0
                m.t_obs, m.t_upd = min(m.t_obs, t), min(m.t_upd, t)
        env = eng.env
        dx = env.grid.dx
        cands, stats = [], {}
        if dx <= 1500.0:
            for p in eng.patches:
                cands += _candidates(eng, p, stats)
        if stats.get("dropped") and not self.cap_noted:
            self.cap_noted = True
            note = getattr(eng, "note", None)
            if note is not None:
                note("meso", f"more low-level rotation peaks than the hook physics follows ({MESO_MAX} per patch): "
                             f"the weakest {stats['dropped']} left out")
        self._follow(eng, cands, t)
        self._gate(eng, t)
        self._profiles(dx)
        self.t = t
        self.version += 1

    def _follow(self, eng, cands: list, t: float) -> None:
        env = eng.env
        for m in self.live:
            m.found = False
        free = list(self.live)
        for c in sorted(cands, key=lambda c: -c["vrot"]):
            best, bd = None, None
            for m in free:
                px, py = m.at(t)
                d = math.hypot(c["x"] - px, c["y"] - py)
                if d <= MESO_REACH + MESO_DRIFT * max(t - m.t_obs, 0.0) and (bd is None or d < bd):
                    best, bd = m, d
            if best is not None:
                free.remove(best)
                m = best
                span = max(t - m.t_obs, 1.0)
                a = min(1.0, span / 300.0)
                ox, oy = (c["x"] - m.x) / span, (c["y"] - m.y) / span
                s = math.hypot(ox, oy)
                if s > MESO_SPEED:
                    ox, oy = ox * MESO_SPEED / s, oy * MESO_SPEED / s
                m.vx, m.vy = (1.0 - a) * m.vx + a * ox, (1.0 - a) * m.vy + a * oy
                m.vrot += (c["vrot"] - m.vrot) * min(1.0, max(t - m.t_upd, 0.0) / VROT_TAU)
                m.x, m.y, m.t_obs = c["x"], c["y"], t
            else:
                vx, vy = env.storm_motion
                tr = eng.tracks.nearest(c["x"], c["y"], t, within=TRACK_LINK) if eng.tracks is not None else None
                if tr is not None:
                    vx, vy = tr.velocity(env.storm_motion)
                born = t
                for o in self.live + [e for e in self.ended if t - (e.ended or t) <= MESO_KEEP]:
                    ox, oy = o.at(t)
                    if math.hypot(c["x"] - ox, c["y"] - oy) <= MESO_INHERIT:
                        born = min(born, o.storm_born)
                m = Meso(self.next_id, c["x"], c["y"], float(vx), float(vy), t, t, born, c["vrot"],
                         t_upd=t, t_g=t)
                self.next_id += 1
                self.live.append(m)
            m.found = True
            a = min(1.0, max(t - m.t_upd, 0.0) / EMA_TAU) if m.vres is not None else 1.0
            m.vres = c["vres"] if m.vres is None else m.vres + a * (c["vres"] - m.vres)
            m.gamma = c["gamma"] if m.gamma is None else m.gamma + a * (c["gamma"] - m.gamma)
            m.rmw = float(np.argmax(m.vres)) * RING_DR
            m.q_src, m.w_up, m.rfd, m.tc, m.mu_ref = c["q_src"], c["w_up"], c["rfd"], c["tc"], c["mu"]
        # the storm's age: the oldest deep updraft followed near it (TRACK_KEEP trims a track's start, an
        # updraft's new id restarts it, a rollback shortens it: none of them makes the storm younger)
        for m in self.live:
            mx, my = m.at(t)
            for tr in (eng.tracks.live if eng.tracks is not None else ()):
                lt, tx, ty, _ = tr.last
                if t - lt <= TRACK_SEEN and math.hypot(tx - mx, ty - my) <= TRACK_LINK:
                    m.storm_born = min(m.storm_born, tr.born)
            # the side the storm-relative inflow comes from (the 0-1 km environment wind less the motion)
            zh = np.asarray(env.z_h)
            k1 = max(int(np.searchsorted(zh, 1000.0)), 1)
            ux = float(np.mean(np.asarray(env.u_ground)[:k1])) - m.vx
            uy = float(np.mean(np.asarray(env.v_ground)[:k1])) - m.vy
            s = math.hypot(ux, uy)
            m.dhx, m.dhy = (-ux / s, -uy / s) if s > 0.5 else (0.0, 0.0)

    def _gate(self, eng, t: float) -> None:
        from . import radar as rd
        from .warnings_auto import TOR_VROT
        env = eng.env
        _, v1 = rd._hook_vrot(env.grid.dx)
        v_on = max(TOR_VROT, V_ON_HOOK * v1)
        scale = getattr(eng, "storm_scale", None)
        tornado_near = getattr(env, "tornado_near", None) if TORNADO_HOLD else None
        for m in list(self.live):
            d = max(t - m.t_upd, 0.0)
            m.t_upd = t
            mx, my = m.at(t)
            tornado = bool(tornado_near(mx, my)) if (tornado_near is not None and m.found) else False
            if m.found and (m.vrot >= v_on or tornado):
                m.on = True
            if m.on and m.found and (m.vrot >= V_HOLD * v_on or tornado):
                m.est += d
                m.gap = 0.0
                if tornado:
                    m.est = max(m.est, MESO_CONFIRM)
            elif m.on:
                m.gap += d
                if m.gap > MESO_GAP:
                    m.on, m.est = False, 0.0
            age_needed = rd.TORNADO_MIN_AGE * (scale(mx, my) if scale is not None else 1.0)
            mature = t - m.storm_born >= age_needed
            nudged = False
            for s in eng.starts:
                if s.kind == "nudge" and s.t0 <= t <= s.t1:
                    sx, sy = s.position(t)
                    if math.hypot(mx - sx, my - sy) < s.radius + 3000.0:
                        nudged = True
                        break
            # m.on, not m.found: a look that misses the couplet (or finds it weak) for up to MESO_GAP keeps the
            # target its last measurements give, as it pauses est; dropping to 0 on each miss let a couplet found
            # every other look never grow a hook (down 1/480 per s, up only 1/720)
            hard = (m.on and m.est >= MESO_CONFIRM and mature and m.w_up >= W_UP and not nudged
                    and getattr(env, "ocean", None) is None)
            tgt = 0.0
            if hard:
                tgt = (_ramp(m.q_src, *Q_SRC) * _ramp(-m.rfd, *RFD) * (1.0 - _ramp(-m.tc, *UNDERCUT)))
            gn = m.g(t)
            m.g0, m.t_g, m.g_tgt = gn, t, tgt
            m.gdot = 1.0 / RAMP_UP if tgt > gn else (-1.0 / RAMP_DOWN if tgt < gn else 0.0)
            if not m.found and t - m.t_obs > MESO_GAP and gn <= 0.0 and tgt <= 0.0:
                m.ended = t
                self.live.remove(m)
                self.ended.append(m)
        self.ended = [e for e in self.ended if t - e.ended <= MESO_KEEP]

    def _profiles(self, dx: float) -> None:
        """Each weighted mesocyclone's streamfunction, on the base grid: the missing part of its circulation, or
        K_PROP of the model's own where that is more."""
        f = hook_scale(dx)
        r = (np.arange(NPSI) + 0.5) * (R_OUT / NPSI)
        ring = np.arange(NR) * RING_DR
        taper = np.where(r <= R_TAPER, 1.0, np.cos(0.5 * np.pi * np.clip((r - R_TAPER) / (R_OUT - R_TAPER), 0.0, 1.0)) ** 2)
        band = np.array([smooth((x - R_PROP[0]) / (R_PROP[1] - R_PROP[0])) for x in r])
        for m in self.live:
            m.hp = smooth((m.q_src - HP_Q[0]) / (HP_Q[1] - HP_Q[0]))
            m.r_m = min(max(0.5 * m.rmw, R_M[0]), R_M[1]) + R_M_HP * m.hp
            if m.gamma is None or m.vres is None or max(m.g0, m.g_tgt) <= 0.0:
                m.psi = None
                continue
            r_m, gam, kp = m.r_m, m.gamma, K_PROP
            core = 1.0 - np.exp(-(r / r_m) ** 2)
            vt = np.minimum(gam / (2.0 * np.pi * r) * core, OMEGA_TOT * r)
            vres = np.interp(r, ring, m.vres)
            # the missing part, or K_PROP of the model's own turning where that is more (cyclonic only: an
            # anticyclonic ring adds nothing)
            dv = f * np.clip(np.maximum(vt - vres, kp * vres * band), 0.0, DV_MAX) * taper
            # psi(r) = -(the integral of dV from r out to R_OUT): psi(R_OUT) = 0, dpsi/dr = dV (cyclonic)
            re = np.append(r, R_OUT)
            de = np.append(dv, 0.0)
            seg = 0.5 * (de[1:] + de[:-1]) * np.diff(re)
            m.psi = -np.cumsum(seg[::-1])[::-1].astype(np.float32)
        # two swirls overlapping would double the wind between them: the one acting more keeps its own, ranked by
        # its circulation x the weight in use now (not the target: a neighbour just gated, g 0, took a full-g
        # one's swirl in one look), then x its target, then the older; positions at one time (the look, every
        # g0 set at it by _gate), and a swirl given up does not take another's (stronger first, greedy)
        for m in self.live:
            m.swirl = True
        T = max((m.t_g for m in self.live), default=0.0)
        kept = []
        weighted = [m for m in self.live if m.psi is not None]
        for m in sorted(weighted, key=lambda m: (-(m.gamma or 0.0) * smooth(m.g(T)), -(m.gamma or 0.0) * m.g_tgt, m.id)):
            mx, my = m.at(T)
            if any(math.hypot(mx - ox, my - oy) < 1.5 * R_OUT for ox, oy in kept):
                m.swirl = False
            else:
                kept.append((mx, my))

    # ------------------------------------------------------------ using
    def active(self, t: float, f_base: float) -> Active | None:
        """The mesocyclones the hook forcing acts on at model time t (None: none)."""
        rows, psi = [], []
        for m in self.live:
            if m.psi is None or max(m.g(t), m.g_tgt) <= 0.01:
                continue
            x, y = m.at(t)
            rows.append((x, y, smooth(m.g(t)), m.r_m, m.dhx, m.dhy, m.mu_ref, 1.0 if m.swirl else 0.0))
            psi.append(m.psi)
        if not rows:
            return None
        return Active(np.asarray(rows, dtype=np.float64), np.asarray(psi, dtype=np.float32), f_base)

    def weight_at(self, x: float, y: float, t: float, within: float = 3000.0) -> float:
        """smoothstep(g) of the most grown mesocyclone within ``within`` of (x, y) at t (0: none)."""
        best = 0.0
        for m in self.live:
            mx, my = m.at(t)
            if math.hypot(x - mx, y - my) <= within:
                best = max(best, smooth(m.g(t)))
        return best

    def drop_within(self, x0: float, y0: float, x1: float, y1: float) -> None:
        for m in list(self.live):
            if x0 <= m.x <= x1 and y0 <= m.y <= y1:
                m.ended = self.t
                self.live.remove(m)
                self.ended.append(m)

    def snapshot(self):
        return copy.deepcopy((self.live, self.ended, self.next_id, self.t, self.version))

    def restore(self, snap) -> None:
        self.live, self.ended, self.next_id, self.t, self.version = copy.deepcopy(snap)
        self.version += 1

    def to_json(self, t: float) -> list:
        return [m.to_json(t) for m in self.live]


# ---------------------------------------------------------------- finding
def _candidates(eng, p, stats: dict | None = None) -> list:
    """The mesocyclones on patch p now: radar.connect_hooks' anchors (low-level rotation of at least
    _hook_vrot's onset, a 4 km local maximum, an updraft of HOOK_UPDRAFT at ~1 km beside it), the strongest
    MESO_MAX, each with its surroundings measured (_measure).  ``stats["dropped"]`` counts the anchors left
    out."""
    import cupy as cp
    from cupyx.scipy import ndimage
    from . import radar as rd
    from .forcing import ground_target_maps

    st, env = p.state, p.env
    dx = env.grid.dx
    zh = np.asarray(env.z_h)
    nz, ny, nx = st.thp.shape
    e = 5 + int(math.ceil(getattr(eng, "rim", 0.0))) + int(math.ceil(MESO_EDGE_KM * 1000.0 / dx)) + 3
    if ny <= 2 * e + 2 or nx <= 2 * e + 2:
        return []
    k1 = min(int(np.searchsorted(zh, 1000.0)) + 1, nz)
    uc = 0.5 * (st.u[:k1, :, :-1] + st.u[:k1, :, 1:])          # grid-relative: vorticity does not see the motion
    vc = 0.5 * (st.v[:k1, :-1, :] + st.v[:k1, 1:, :])
    vrot = rd.lowlevel_vrot(uc, vc, zh, dx)
    del uc, vc
    kw = min(int(np.searchsorted(zh, 1000.0)), nz - 1)
    w1 = 0.5 * (st.w[kw] + st.w[kw + 1])
    v0, _ = rd._hook_vrot(dx)
    pk = ndimage.maximum_filter(vrot, size=max(3, int(round(4000.0 / dx)) | 1))
    m = max(3, int(round(2.0 * max(rd.TVS_RADIUS, 2.5 * dx) / dx)) | 1)
    anchors = (vrot >= v0) & (vrot >= pk) & (ndimage.maximum_filter(w1, size=m) >= rd.HOOK_UPDRAFT)
    anchors[:e] = False
    anchors[-e:] = False
    anchors[:, :e] = False
    anchors[:, -e:] = False
    jj, ii = cp.nonzero(anchors)
    if int(jj.size) == 0:
        return []
    if stats is not None and int(jj.size) > MESO_MAX:
        stats["dropped"] = stats.get("dropped", 0) + int(jj.size) - MESO_MAX
    vals = vrot[jj, ii]
    order = cp.argsort(-vals)[:MESO_MAX]
    jj, ii, vals = cp.asnumpy(jj[order]), cp.asnumpy(ii[order]), cp.asnumpy(vals[order])
    x0, y0 = p.world_x0(), p.world_y0()
    tg = ground_target_maps(p)
    thg = tg[0] if tg is not None else None
    out = []
    for j, i, v in zip(jj.tolist(), ii.tolist(), vals.tolist()):
        blk = cp.asnumpy(vrot[j - 1:j + 2, i - 1:i + 2]).astype(np.float64)
        di, dj = _peak_off(blk[1, 0], blk[1, 1], blk[1, 2]), _peak_off(blk[0, 1], blk[1, 1], blk[2, 1])
        x, y = x0 + (i + 0.5 + di) * dx, y0 + (j + 0.5 + dj) * dx
        c = _measure(p, j, i, x, y, thg)
        c.update(x=x, y=y, vrot=float(v))
        out.append(c)
    return out


def _peak_off(lo: float, c: float, hi: float) -> float:
    """Sub-cell offset of a peak (radar._peak_xy's parabola)."""
    den = lo - 2.0 * c + hi
    return 0.0 if den >= 0.0 else max(-0.5, min(0.5, 0.5 * (lo - hi) / den))


def _measure(p, j: int, i: int, x: float, y: float, thg=None) -> dict:
    """A candidate's surroundings, from one copy of a box +-6.5 km round cell (j, i): the resolved tangential
    wind on rings (NR, over Z_BAND, dz-weighted; the disc's mean wind taken out first, so the grid's and the
    storm's motion drop out of the inner rings too, which hold only a few cells), its circulation on GAMMA_R,
    the precipitation within reach (q_src), the updraft beside it (w_up), the coldest ground air within 6 km
    (rfd) and under it (tc), both less the ground's own theta' there (``thg``: the air mass's, ny x nx, where
    the patch has air-mass maps; else the environment's), and the column dry mass (mu)."""
    import cupy as cp

    st, env = p.state, p.env
    dx = env.grid.dx
    zh, zw = np.asarray(env.z_h), np.asarray(env.z_w)
    nz, ny, nx = st.thp.shape
    n = int(math.ceil(6500.0 / dx)) + 1
    j0, j1, i0, i1 = max(j - n, 0), min(j + n + 1, ny), max(i - n, 0), min(i + n + 1, nx)
    kb0 = min(int(np.searchsorted(zh, Z_BAND[0])), nz - 1)
    kb1 = min(max(int(np.searchsorted(zh, Z_BAND[1])), kb0 + 1), nz)
    kp0 = min(int(np.searchsorted(zh, 500.0)), nz - 1)
    kp1 = min(max(int(np.searchsorted(zh, 3000.0)), kp0 + 1), nz)
    kw0 = min(int(np.searchsorted(zw, 1000.0)), nz)
    kw1 = min(max(int(np.searchsorted(zw, 1500.0)) + 1, kw0 + 1), nz + 1)
    precip = None
    for name in ("qr", "qs", "qg", "qh"):
        a = getattr(st, name, None)
        if a is not None:
            b = a[kp0:kp1, j0:j1, i0:i1]
            precip = b if precip is None else precip + b
    if getattr(st, "qir", None) is not None:          # P3: rimed / large ice lives in qi
        b = st.qi[kp0:kp1, j0:j1, i0:i1]
        precip = b if precip is None else precip + b
    th0 = _env_theta0(env)
    threl = st.thp[0, j0:j1, i0:i1] - (thg[j0:j1, i0:i1] if thg is not None else th0)
    parts = [st.u[kb0:kb1, j0:j1, i0:i1 + 1], st.v[kb0:kb1, j0:j1 + 1, i0:i1],
             st.w[kw0:kw1, j0:j1, i0:i1].max(axis=0), threl,
             st.mub2d[j0:j1, i0:i1] + st.mup[j0:j1, i0:i1],
             precip.max(axis=0) if precip is not None else cp.zeros((j1 - j0, i1 - i0), cp.float32)]
    flat = cp.asnumpy(cp.concatenate([cp.ravel(a).astype(cp.float32) for a in parts])).astype(np.float64)
    shapes = [a.shape for a in parts]
    got, o = [], 0
    for s in shapes:
        k = int(np.prod(s))
        got.append(flat[o:o + k].reshape(s))
        o += k
    u, v, w, th, mu, pr = got
    uc = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vc = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    X = p.world_x0() + (np.arange(i0, i1) + 0.5) * dx - x
    Y = p.world_y0() + (np.arange(j0, j1) + 0.5) * dx - y
    X, Y = np.meshgrid(X, Y)
    R = np.hypot(X, Y)
    Rs = np.maximum(R, 1.0)
    # a full ring cancels a uniform wind, but the rings at 0 and 500 m are one to four cells on a 1 km grid: the
    # motion leaked into them (7.8 m/s at the centre of a vortex with none there, moving at 5.8 m/s) and set the
    # inner swirl (dV = the target less this) anywhere from none to DV_MAX.  The disc's mean wind, level by level,
    # is that motion (a vortex centred in it averages to nothing); a full ring keeps its mean as it was.
    disc = R <= 6000.0
    uc = uc - uc[:, disc].mean(axis=1)[:, None, None]
    vc = vc - vc[:, disc].mean(axis=1)[:, None, None]
    dz = np.diff(zw)[kb0:kb1][:, None, None]
    vt = ((-Y / Rs) * uc + (X / Rs) * vc) * dz                  # cyclonic tangential wind, dz-weighted
    vres = np.zeros(NR)
    for b in range(NR):
        wb = np.maximum(0.0, 1.0 - np.abs(R - b * RING_DR) / RING_DR)
        den = float(wb.sum() * dz.sum())
        vres[b] = float((vt * wb).sum() / den) if den > 0 else 0.0
    ring = (R >= GAMMA_R[0]) & (R <= GAMMA_R[1])
    vring = float(vt[:, ring].sum() / (dz.sum() * max(int(ring.sum()), 1)))
    near = lambda r: R <= r
    return {"vres": vres, "gamma": 2.0 * math.pi * 0.5 * (GAMMA_R[0] + GAMMA_R[1]) * vring,
            "q_src": float(pr[near(4000.0)].max()) if near(4000.0).any() else 0.0,
            "w_up": float(w[near(3000.0)].max()) if near(3000.0).any() else 0.0,
            "rfd": float(th[near(6000.0)].min()) if near(6000.0).any() else 0.0,
            "tc": float(th[near(1500.0)].mean()) if near(1500.0).any() else 0.0,
            "mu": float(mu.mean())}


def _env_theta0(env) -> float:
    """The environment's theta' at the lowest level (what large-scale ascent has done to it so far)."""
    dth = getattr(env, "ls_dth", None)
    return float(np.asarray(dth)[0]) if dth is not None and np.any(dth) else 0.0

"""Rotation indicators: where the model's air is turning, for the icons over the couplets on the map and in the 3-D view.

Every EVERY model seconds the finest grids that cover each storm are searched for rotation:
- the low-level rotational velocity a radar would see (radar.lowlevel_vrot: the mean tangential wind on a disc about
  each column, in the lowest km), on the fields block-averaged to DS_DX so a 1 km grid and a 55 m tornado-zoom grid are
  read at the same scale: a couplet's, not one gust's;
- the 2-5 km updraft helicity (w x vertical vorticity, integrated), the mesocyclone's own signature, which is there
  before the spin reaches the ground;
- the 1 km updraft under it, which says whether the rotation is being stretched.
Each local maximum, one per MIN_SEP, becomes a rotation, coloured as GR2Analyst's: ``rotation`` (green: MIN_VROT under a
rotating updraft, or MESO_VROT), ``strong`` (yellow: STRONG_VROT under a stretching updraft, or STRONG_UH), ``tornado`` (red:
a confirmed tornado of the model's tracker inside it), ``violent`` (pink: a possible violent tornado, a couplet of
VIOLENT_VROT or a tracked tornado of EF4 strength) or ``anticyclonic`` (blue: the opposite spin, strong ones only).  A rotation is followed
from search to search (its Vrot smoothed, its trend and peak kept), shown after ROTATION_SHOW seconds unless it is
already a mesocyclone, and kept FADE seconds after it is lost."""
from __future__ import annotations

import math

import numpy as np

EVERY = 30.0            # s of model time between searches
DS_DX = 250.0           # m: the fields are block-averaged to at least this spacing
MIN_VROT = 12.0         # m/s (23 kt): the weakest rotation shown
MESO_VROT = 15.0        # m/s (29 kt): rotation that is a real mesocyclone: it shows at once
STRONG_VROT = 20.0      # m/s (39 kt): a tornadic-strength couplet (radar.TORNADO_STRONG_VROT)
MIN_UH = 60.0           # m2/s2, 2-5 km updraft helicity: a rotating updraft
WEAK_NEEDS_UH = 40.0    # m2/s2: rotation under MESO_VROT must sit under a rotating updraft to count
STRONG_UH = 300.0       # m2/s2: a mesocyclone this strong is strong rotation
MESO_UH = 150.0
STRETCH_W = 4.0         # m/s of updraft at 1 km under a couplet (radar.TVS_UPDRAFT)
MIN_SEP = 8000.0        # m: two rotations closer than this are one (the strongest stays): one icon per storm area
VIOLENT_VROT = 32.0     # m/s (63 kt, radar EF4): a couplet this strong is a possible violent tornado
VIOLENT_S = 0.87        # a tracked tornado's strength (0..1 over 35..80 m/s) at 74 m/s: EF4
REACH = 5000.0          # m (plus 25 m/s of the time between searches): how far a rotation may move and stay itself
SHOW_AFTER = 90.0       # s a weak rotation is seen before it gets an icon
FADE = 45.0             # s a lost rotation stays on the map
HIST = 40               # points of a rotation's track kept
MAX_ITEMS = 12
SHOWN_MAX = 8            # icons on the whole map at once, the strongest
DONE_KEEP = 40
SMOOTH = 0.5            # share of each new Vrot in the smoothed one
TOR_REACH = 3000.0      # m: a confirmed tornado this near makes the rotation a tornado
STATES = ("rotation", "strong", "tornado", "violent", "anticyclonic")   # GR2Analyst's colours: green, yellow, red, pink


def _block(xp, a, f: int):
    """Block mean of a 2-D array over f x f cells (the edge that does not fill a block dropped)."""
    if f <= 1:
        return a
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:ny, :nx].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))


def patch_rotation(patch, sign: float = 1.0) -> list:
    """The rotations one patch holds now (strongest first): [{x, y, vrot, uh, w, sign}] in metres, Vrot in m/s.
    ``sign``: +1 for the cyclonic spin of the northern hemisphere (positive vorticity), -1 for the south's."""
    import cupy as cp
    from cupyx.scipy import ndimage as cnd
    from .radar import lowlevel_vrot
    st, env = patch.state, patch.env
    if st is None:
        return []
    dx = env.grid.dx
    f = max(1, int(round(DS_DX / dx)))
    ds = dx * f
    z_h = np.asarray(env.z_h)
    z_w = np.asarray(env.z_w)
    k1 = max(int(np.searchsorted(z_h, 1000.0)), 1)
    ka = int(np.searchsorted(z_h, 2000.0))
    kb = max(int(np.searchsorted(z_h, 5000.0)), ka + 1)
    nk = min(kb, st.u.shape[0])
    if nk < 2:
        return []
    ub, vb, wb = [], [], []
    for k in range(nk):
        uc = 0.5 * (st.u[k, :, 1:] + st.u[k, :, :-1])
        vc = 0.5 * (st.v[k, 1:, :] + st.v[k, :-1, :])
        wc = 0.5 * (st.w[k] + st.w[k + 1])
        ub.append(_block(cp, uc, f))
        vb.append(_block(cp, vc, f))
        wb.append(_block(cp, wc, f))
    U, V, W = cp.stack(ub), cp.stack(vb), cp.stack(wb)
    if U.shape[1] < 5 or U.shape[2] < 5:
        return []
    out = []
    # both senses of rotation: the second on the negated winds (vorticity is linear in them)
    for spin, scale in ((1, sign), (-1, -sign)):
        s = float(scale)
        vr = lowlevel_vrot(s * U[:k1], s * V[:k1], z_h, ds)
        zeta = cp.gradient(s * V[ka:nk], ds, axis=2) - cp.gradient(s * U[ka:nk], ds, axis=1)
        dz = cp.asarray(np.diff(z_w)[ka:nk], dtype=cp.float32)[:, None, None]
        uh = (cp.maximum(W[ka:nk], 0.0) * zeta * dz).sum(axis=0)
        r = max(1, int(round(1500.0 / ds))) | 1
        uh = cnd.uniform_filter(uh, r, mode="nearest")
        w1 = W[min(k1, nk - 1)]
        score = cp.maximum(vr / MIN_VROT, uh / MIN_UH)
        ok = (vr >= MESO_VROT) | ((vr >= MIN_VROT) & (uh >= WEAK_NEEDS_UH)) | (uh >= MESO_UH)
        score = cp.where(ok, score, 0.0)
        ny, nx = score.shape
        m = max(3, 2 * int(round(MIN_SEP / 2.0 / ds)) + 1)
        peak = (score >= 1.0) & (score >= cnd.maximum_filter(score, size=m))
        edge = 2
        peak[:edge], peak[-edge:], peak[:, :edge], peak[:, -edge:] = False, False, False, False
        jj, ii = cp.nonzero(peak)
        if not int(jj.size):
            continue
        order = cp.argsort(-score[jj, ii])[:MAX_ITEMS]
        jj, ii = cp.asnumpy(jj[order]), cp.asnumpy(ii[order])
        vv, uu, ww = (cp.asnumpy(a[jj, ii]) for a in (vr, uh, w1))
        x0, y0 = patch.world_x0(), patch.world_y0()
        for j, i, a, b, c in zip(jj, ii, vv, uu, ww):
            out.append({"x": float(x0 + (i + 0.5) * ds), "y": float(y0 + (j + 0.5) * ds), "vrot": float(a),
                        "uh": float(b), "w": float(c), "sign": spin})
    out.sort(key=lambda d: -max(d["vrot"] / MIN_VROT, d["uh"] / MIN_UH))
    return out


def merge(found: list) -> list:
    """Rotations from several patches, finest first: one within MIN_SEP of a kept one is dropped."""
    keep = []
    for d in found:
        if all(math.hypot(d["x"] - k["x"], d["y"] - k["y"]) >= MIN_SEP or d["sign"] != k["sign"] for k in keep):
            keep.append(d)
    return keep


def classify(d: dict, tor=None) -> str:
    """The rotation's colour class (``tor``: the model's tracked tornado inside it, or None)."""
    if d["sign"] < 0:
        return "anticyclonic"
    big = d["vrot"] >= VIOLENT_VROT or (tor is not None and getattr(tor, "s", 0.0) >= VIOLENT_S)
    if tor is not None or (big and d["w"] >= STRETCH_W):
        return "violent" if big else "tornado"
    if (d["vrot"] >= STRONG_VROT and d["w"] >= STRETCH_W) or d["uh"] >= STRONG_UH:
        return "strong"
    return "rotation"


class RotationFinder:
    """The run's rotations from search to search (see the module's docstring)."""

    def __init__(self):
        self.items: list[dict] = []
        self.done: list[dict] = []
        self.next = 0.0
        self.t = None
        self._id = 1

    def reset(self) -> None:
        self.items, self.done, self.next, self.t = [], [], 0.0, None

    def step(self, t: float, patches, tors=(), sign: float = 1.0, force: bool = False) -> bool:
        """A search when one is due (model time ``t``): ``patches`` finest first, ``tors`` the confirmed tornadoes
        (objects with x, y, id).  True when it ran."""
        if self.t is not None and t < self.t - 1.0:                 # a rollback: start again
            self.reset()
        if not force and t < self.next:
            return False
        self.next = t + EVERY
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        found = []
        for p in patches:
            try:
                found += patch_rotation(p, sign)
            except Exception:                                        # a patch the search cannot read: the others still count
                continue
        found = merge(found)
        self._update(t, dt, found, list(tors))
        return True

    def _update(self, t: float, dt: float, found: list, tors: list) -> None:
        reach = REACH + 25.0 * dt
        pairs = sorted((math.hypot(c["x"] - d["x"], c["y"] - d["y"]), ci, di)
                       for ci, c in enumerate(self.items) for di, d in enumerate(found)
                       if c["cyc"] == d["sign"])
        used_c, used_d = set(), set()
        for dist, ci, di in pairs:
            if dist > reach or ci in used_c or di in used_d:
                continue
            used_c.add(ci)
            used_d.add(di)
            c, d = self.items[ci], found[di]
            c["x"], c["y"], c["lost"] = d["x"], d["y"], 0.0
            c["vrot"] = (1.0 - SMOOTH) * c["vrot"] + SMOOTH * d["vrot"]
            c["uh"], c["w"] = d["uh"], d["w"]
            c["raw"] = d["vrot"]
            c["seen"] += dt
        for ci, c in enumerate(self.items):
            if ci not in used_c:
                c["lost"] += dt if dt > 0 else EVERY
        for di, d in enumerate(found):
            if di not in used_d:
                self.items.append({"id": self._id, "x": d["x"], "y": d["y"], "vrot": d["vrot"], "raw": d["vrot"],
                                   "uh": d["uh"], "w": d["w"], "cyc": d["sign"], "t0": t, "seen": 0.0, "lost": 0.0,
                                   "peak": d["vrot"], "hist": [], "state": "rotation", "tor": None})
                self._id += 1
        for c in self.items:
            c["age"] = t - c["t0"]
            c["peak"] = max(c["peak"], c["vrot"])
            tor = None
            for q in tors:
                if math.hypot(q.x - c["x"], q.y - c["y"]) <= TOR_REACH:
                    tor = q
                    break
            c["tor"] = None if tor is None else tor.id
            d = {"vrot": c["vrot"], "uh": c["uh"], "w": c["w"], "sign": c["cyc"]}
            c["state"] = classify(d, tor)
            if tor is not None and not c["lost"]:
                c["x"], c["y"] = float(tor.x), float(tor.y)         # a tornado's own position: where its couplet is
            if not c["lost"]:
                c["hist"].append([round(t), round(c["x"]), round(c["y"]), round(c["vrot"] * 1.943844, 1)])
                del c["hist"][:-HIST]
        for c in [c for c in self.items if c["lost"] > FADE]:
            if c["peak"] >= MESO_VROT and len(c["hist"]) > 1 and c["cyc"] > 0:
                self.done.append(self._json(c, True))
                del self.done[:-DONE_KEEP]
        self.items = [c for c in self.items if c["lost"] <= FADE]

    @staticmethod
    def _trend(h: list) -> str:
        if len(h) < 3:
            return "new"
        now = h[-1][3]
        before = next((p[3] for p in h if h[-1][0] - p[0] <= 150 and h[-1][0] - p[0] >= 90), h[0][3])
        return "strengthening" if now - before >= 3.0 else "weakening" if now - before <= -3.0 else "steady"

    def _json(self, c: dict, full: bool = False) -> dict:
        kt = c["vrot"] * 1.943844
        return {"id": c["id"], "x": round(c["x"]), "y": round(c["y"]), "vrot_kt": round(kt), "peak_kt": round(c["peak"] * 1.943844),
                "uh": round(c["uh"]), "w": round(c["w"], 1), "state": c["state"], "cyc": c["cyc"],
                "age": round(c["age"]), "trend": self._trend(c["hist"]), "fading": c["lost"] > 0.0, "tor": c["tor"],
                "track": c["hist"][-(HIST if full else 12):]}

    def to_json(self) -> list:
        """The rotations to show now: a weak one only after SHOW_AFTER, a stronger one at once; anticyclonic ones only when strong;
        the strongest of any MIN_SEP, at most SHOWN_MAX."""
        rank = {"violent": 4, "tornado": 3, "strong": 2, "rotation": 1, "anticyclonic": 0}
        cand = [c for c in self.items
                if (c["seen"] >= SHOW_AFTER or c["peak"] >= MESO_VROT or rank[c["state"]] >= 2)
                and (c["cyc"] > 0 or c["peak"] >= STRONG_VROT)]
        cand.sort(key=lambda c: (-rank[c["state"]], c["lost"] > 0, -c["vrot"]))
        keep = []
        for c in cand:
            if all(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) >= MIN_SEP or c["cyc"] != k["cyc"] for k in keep):
                keep.append(c)
        return [self._json(c) for c in keep[:SHOWN_MAX]]

    def done_json(self) -> list:
        return list(self.done)

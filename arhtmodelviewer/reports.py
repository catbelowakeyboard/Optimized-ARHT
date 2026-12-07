"""Tornado reports: the stage of every tornado, and what a spotter would say about it.

Every confirmed tornado of the model's tracker has a stage read off its own track -- forming, intensifying, mature,
weakening, roping out, dissipated -- and a shape: rope (a narrow, weak or dying tornado), cone, stovepipe, wedge (a
violent tornado wide enough to be seen as wider than tall).  They go on the radar as tornado reports.

A spotter sees it only when someone is near enough: a town within SEE_BASE + SEE_STRONG x its strength metres (a big
tornado is seen from further), in daylight (at night the chance is NIGHT_SHARE of the day's).  The reporter is not in the
tornado: a chaser on the road CHASE_BASE + CHASE_STRONG x its strength metres off it, on the inflow side (to the right of its
motion and a little behind), on the nearest paved road when the road data (landscape.roads) is in, else out in the open.  The spotter then reports a short
description -- "weak rope tornado", "wedge tornado producing possible EF3 damage" -- and again every few minutes and when it changes
stage; more chasers join a big, long-lived tornado (up to MAX_CHASERS, each from its own spot on the road) and each gives
a last report when it lifts; MIN_GAP, PER_CHASER and MAX_REPORTS keep it to what a real chase gives, not a stream.  A report is what makes the National Weather Service's warning an *observed* tornado
(warnings_auto), and the page attaches a photo of the tornado from its 3-D view to it."""
from __future__ import annotations

import datetime as dt
import math
import random
import zlib

import numpy as np

from . import swath as swm

SEE_BASE = 6000.0        # m: how far a spotter sees the smallest tornado
SEE_STRONG = 7000.0      # m more for the strongest
P_REPORT = 0.35          # chance a spotter that can see a tornado reports it at each update
NIGHT_SHARE = 0.3        # share of that at night
MIN_AGE = 40.0           # s on the ground before the first report
MAX_REPORTS = 14         # on one tornado, all its chasers
PER_CHASER = 5
MIN_GAP = 90.0           # s between any two reports on one tornado
JOIN_P = 0.06            # chance a further chaser joins, at each update, up to MAX_CHASERS
MAX_CHASERS = 4
REPORT_EVERY = (260.0, 520.0)   # s between one chaser's reports
CHASE_BASE = 2800.0      # m: how far off the tornado a chaser stands
CHASE_STRONG = 2600.0    # m more for the strongest
CHASE_BEHIND = 900.0     # m behind it along its motion
SAFE = 1500.0            # m: no road nearer the tornado than this is used
SNAP = 3000.0            # m: how far from the wanted spot a road is looked for
MIN_POP = 300
KEEP_DONE = 900.0        # s a dissipated tornado stays a report on the map
WEDGE_WIDTH = 500.0      # m: the EF1-wind width of a wedge
ROPE_WIDTH = 110.0       # m: under this, a rope
TREND = 3.0              # m/s a minute: strengthening / weakening

_DIRS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
FIRST = ["Jake", "Dana", "Marcus", "Tessa", "Cole", "Imani", "Reed", "Sofia", "Wyatt", "Priya", "Nate", "Lena", "Gus", "Maya", "Tobias", "Rosa",
         "Dylan", "Hannah", "Omar", "Kayla", "Brett", "Nadia", "Ezra", "Carmen", "Luke", "Joon", "Whitney", "Andre", "Bailey", "Felix"]
LAST = ["Moreno", "Whitfield", "Okafor", "Lindqvist", "Hale", "Brandt", "Castillo", "Mercer", "Nakamura", "Doyle", "Kessler", "Abara", "Pruitt",
        "Vance", "Reyes", "Holloway", "Sutter", "Bianchi", "Calder", "Ng", "Thatcher", "Quintero", "Boyd", "Ferreira", "Rowe", "Haskell", "Dunn", "Ibarra"]
HAIL_SIZES = [0.25, 0.5, 0.75, 0.88, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 2.75, 3.0, 4.0]
HAIL_NAMES = {0.25: "pea size", 0.5: "half inch", 0.75: "penny size", 0.88: "nickel size", 1.0: "quarter size", 1.25: "half dollar size",
              1.5: "ping pong ball size", 1.75: "golf ball size", 2.0: "hen egg size", 2.5: "tennis ball size", 2.75: "baseball size",
              3.0: "teacup size", 4.0: "softball size"}
STORM_MIN_HAIL = 1.0     # in: a storm with this much hail (by its radar) or
STORM_MIN_MPH = 58.0     # this much wind has chasers on it giving hail and wind reports
STORM_CHASERS = 1        # a second one only on a storm giving 2 in hail or 75 mph gusts
STORM_EVERY = (900.0, 1800.0)
STORM_GAP = 600.0
STORM_PER = 3
STORM_MAX = 4
ROT_P = 0.4              # chance a chaser gets onto a rotating storm's lowering at each search (a 30 s bucket)
ROT_PER = 4              # reports one chaser gives on one rotation
ROT_REPEAT = 720.0       # s before the same sight is reported again
CLOUD_KINDS = ("wall", "rotwall", "funnel")
STORM_KEEP = 1800.0      # s a hail / wind report stays on the map and counts toward a warning
STORM_NEAR = 16000.0     # m: a report counts for a storm this near
STAGES = ("Forming", "Intensifying", "Mature", "Weakening", "Roping out", "Dissipated")


def stage_of(pts: list, now: float, active: bool) -> dict:
    """{stage, shape, width, wind, peak} of a track (points [t, x, y, EF, wind, vrot, cc, zoom wind, rmw, dp])."""
    t0, t = pts[0][0], pts[-1][0]
    wind = [float(p[4]) for p in pts]
    peak = max(wind)
    cur = float(np.mean(wind[-2:]))
    back = next((w for p, w in zip(pts, wind) if t - p[0] <= 100.0), wind[0])
    span = max(t - next((p[0] for p in pts if t - p[0] <= 100.0), t0), 1.0)
    trend = (cur - back) / span * 60.0
    rm = [float(p[8]) for p in pts if len(p) > 8 and p[8]]
    rmw_now, rmw_peak = (rm[-1], max(rm)) if rm else (None, None)
    ef = max(int(pts[-1][3]), 0)
    if rmw_now is None:
        rmw_now = swm.RMW_DEFAULT[0] + swm.RMW_DEFAULT[1] * min(max((cur - 35.0) / 45.0, 0.0), 1.0)
    # the width of its damage at EF1 winds, from the same wind profile as the swath
    hl, hr = swm._half_widths(np.array([max(cur, 39.0)]), np.array([rmw_now]), np.array([12.0]), swm.EF_WIND[1])
    width = float(hl[0] + hr[0])
    narrowing = rmw_peak is not None and rmw_now < 0.7 * rmw_peak
    if not active:
        stage = "Dissipated"
    elif t - t0 < 100.0 and cur < 0.85 * peak + 1.0:
        stage = "Forming"
    elif trend >= TREND and cur < 0.93 * peak:
        stage = "Intensifying"
    elif trend <= -TREND or (cur < 0.75 * peak and t - t0 > 300.0):
        stage = "Roping out" if (cur < 0.6 * peak or narrowing) else "Weakening"
    else:
        stage = "Mature"
    if (stage in ("Roping out", "Dissipated") and cur < 0.7 * peak) or width < ROPE_WIDTH or (ef == 0 and width < 2.5 * ROPE_WIDTH):
        shape = "rope"
    elif ef >= 3 and (width >= WEDGE_WIDTH or (rmw_now or 0) >= 150.0):
        shape = "wedge"
    elif ef >= 3:
        shape = "stovepipe"
    else:
        shape = "cone"
    return {"stage": stage, "shape": shape, "width": width, "wind": cur, "peak": peak, "ef": ef, "trend": trend}


def describe(st: dict, ef_est: int) -> str:
    """The spotter's few words: "weak rope tornado", "wedge tornado producing possible EF3 damage"."""
    ef, shape, stage = st["ef"], st["shape"], st["stage"]
    size = "weak" if ef <= 1 else "strong" if ef <= 3 else "violent"
    if shape == "rope":
        text = f"{size} rope tornado"
    elif shape == "wedge":
        text = ("violent " if ef >= 4 else "large ") + "wedge tornado"
    elif shape == "stovepipe":
        text = f"{size} stovepipe tornado" if ef >= 4 else "large stovepipe tornado"
    else:
        text = f"{size} cone tornado" if ef <= 1 else "cone tornado"
    if stage == "Forming":
        text = "tornado touching down" if ef <= 1 else f"developing {text}"
    elif ef_est >= 1 and shape != "rope":
        text += f" producing possible EF{ef_est} damage"
    elif ef_est >= 1:
        text += f", damage possibly EF{ef_est}"
    if stage == "Roping out" and shape != "rope":
        text += ", roping out"
    elif stage == "Dissipated":
        text += ", now lifted"
    return text


def _seed(*parts) -> int:
    """A seed that is the same in every run of Python (hash() of a string is not)."""
    return zlib.crc32(repr(parts).encode())


class TornadoReports:
    """The run's tornado reports (see the module's docstring)."""

    def __init__(self, sim):
        self.sim = sim
        self.rows: dict[int, dict] = {}        # tornado id -> {stage..., reports: [...]}
        self._next = 1
        self._towns = None
        self.last = None
        self.storm_chasers: dict[int, list] = {}
        self.rot_chasers: dict[int, list] = {}
        self.srep: list[dict] = []              # hail and wind reports
        self._names: set = set()
        self._storm_seen: dict[int, float] = {}

    def reset(self) -> None:
        self.rows, self._next, self.last = {}, 1, None
        self.storm_chasers, self.rot_chasers, self.srep, self._names, self._storm_seen = {}, {}, [], set(), {}

    # -------------------------------------------------------------- towns (the spotters)
    def _cities(self):
        if self._towns is None:
            from . import geo
            cs = [c for c in geo.cities() if c["pop"] >= MIN_POP]
            x, y = self.sim.proj.fwd(np.array([c["lat"] for c in cs]), np.array([c["lon"] for c in cs]))
            self._towns = (cs, np.ravel(x).astype(float), np.ravel(y).astype(float))
        return self._towns

    def _daylight(self, t: float, x: float, y: float) -> bool:
        utc = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=self.sim.start_ms / 1000.0 + t)
        lon = float(np.ravel(self.sim.proj.inv(np.array([x]), np.array([y]))[1])[0])
        h = (utc.hour + utc.minute / 60.0 + lon / 15.0) % 24.0
        return 6.5 <= h < 20.0

    # -------------------------------------------------------------- where the chaser is
    def _chaser(self, pts, x: float, y: float, strength: float, rng, dmul: float = 1.0, side: float = 1.0,
                behind: float = CHASE_BEHIND) -> tuple:
        """(x, y, on a road) of a chaser reporting the tornado at (x, y): off its right side (the inflow side, where chasers
        stay), a little behind it, on the nearest paved road."""
        a, b = pts[max(0, len(pts) - 4)], pts[-1]
        dx, dy = float(b[1] - a[1]), float(b[2] - a[2])
        n = math.hypot(dx, dy)
        mx, my = (dx / n, dy / n) if n > 1.0 else (0.7, 0.7)
        d = (CHASE_BASE + CHASE_STRONG * float(strength)) * dmul + rng.uniform(-400.0, 400.0)
        wx, wy = x - mx * behind + side * my * d, y - my * behind - side * mx * d
        try:
            from . import landscape
            box = ((wx - SNAP) / 1000.0, (wy - SNAP) / 1000.0, (wx + SNAP) / 1000.0, (wy + SNAP) / 1000.0)
            best, bd = None, 1e18
            for _cls, paved, xy in landscape.roads(self.sim.proj, box, False).get("roads", []):
                if not paved:
                    continue
                P = np.asarray(xy, float).reshape(-1, 2) * 1000.0
                if len(P) < 2:
                    continue
                A, B = P[:-1], P[1:]
                AB = B - A
                L2 = np.maximum((AB ** 2).sum(axis=1), 1e-9)
                t = np.clip((((wx, wy) - A) * AB).sum(axis=1) / L2, 0.0, 1.0)
                Q = A + AB * t[:, None]
                dist = np.hypot(Q[:, 0] - wx, Q[:, 1] - wy)
                dist = np.where(np.hypot(Q[:, 0] - x, Q[:, 1] - y) < SAFE, 1e18, dist)
                k = int(np.argmin(dist))
                if dist[k] < bd:
                    bd, best = float(dist[k]), (float(Q[k, 0]), float(Q[k, 1]))
            if best is not None and bd <= SNAP:
                return best[0], best[1], True
        except Exception:
            pass
        return wx, wy, False

    # -------------------------------------------------------------- update
    def update(self, t: float) -> None:
        """After the tracks' update: stages for every tornado, and the chasers' reports."""
        sim = self.sim
        self.storm_reports(t)
        try:
            self.rotation_reports(t)
        except Exception:                       # a sight that cannot be placed never stops the run
            pass
        live = {c.id: c for c in sim.tornadoes.items if c.found and c.seen >= 2}
        cs, cx, cy = self._cities()
        for tid, pts in sim.tor_paths.items():
            if len(pts) < 2:
                continue
            active = tid in live and t - pts[-1][0] < 90.0
            if not active and t - pts[-1][0] > KEEP_DONE:
                self.rows.pop(tid, None)
                continue
            tp = [[q[0], q[1], q[2], max(q[7], 0), q[3], q[5] if q[5] is not None else q[4], q[6],
                   q[8] if len(q) > 8 else None, q[9] if len(q) > 9 else None, q[10] if len(q) > 10 else None] for q in pts]
            st = stage_of(tp, t, active)
            x, y = float(pts[-1][1]), float(pts[-1][2])
            row = self.rows.setdefault(tid, {"tid": tid, "reports": [], "t0": pts[0][0], "n_stage": None})
            row.update(x=x, y=y, t=float(pts[-1][0]), active=active, stage=st["stage"], shape=st["shape"], ef=st["ef"],
                       wind=st["wind"], width=st["width"])
            row["s"] = float(live[tid].s) if tid in live else row.get("s", 0.0)
            age = pts[-1][0] - pts[0][0]
            if age < MIN_AGE:
                continue
            seed = int(sim.settings.get("seed", 0) or 0)
            d = np.hypot(cx - x, cy - y)
            k = int(np.argmin(d))
            near = d[k] <= SEE_BASE + SEE_STRONG * row["s"]
            day = self._daylight(t, x, y)
            chasers = row.setdefault("chasers", [])
            if active and near and len(chasers) < min(MAX_CHASERS, 1 + (st["ef"] >= 2) + (st["ef"] >= 3) + (age > 600.0)):
                rj = random.Random(_seed(seed, int(tid), int(t // 20), "join"))
                p = (P_REPORT if not chasers else JOIN_P) * (1.0 if day else NIGHT_SHARE)
                if rj.random() < p:
                    u = rj.random()
                    chasers.append({"cid": len(chasers) + 1, "name": self._name(rj), "who": "Storm chaser" if u < 0.6 else "Trained spotter" if u < 0.9 else "Law enforcement",
                                    "next": t + rj.uniform(15.0, 60.0), "n": 0, "last_stage": None, "react": None, "done": False,
                                    "dmul": rj.uniform(0.8, 1.5), "side": 1.0 if rj.random() < 0.75 else -1.0,
                                    "behind": rj.uniform(400.0, 1500.0), "final": None})
            if not active:
                row["t_end"] = row.get("t_end") if row.get("t_end") is not None else t
            for c in chasers:
                if c["done"] or len(row["reports"]) >= MAX_REPORTS or c["n"] >= PER_CHASER:
                    continue
                rg = random.Random(_seed(seed, int(tid), c["cid"], c["n"], int(t // 10)))
                due = False
                if active:
                    if c["last_stage"] is not None and st["stage"] != c["last_stage"] and c["react"] != st["stage"] \
                            and st["stage"] in ("Intensifying", "Mature", "Roping out"):
                        c["react"] = st["stage"]                 # it changed: they will say so soon
                        c["next"] = min(c["next"], t + rg.uniform(20.0, 75.0))
                    due = t >= c["next"]
                else:
                    if c["final"] is None:
                        c["final"] = row["t_end"] + rg.uniform(20.0, 150.0)       # it lifted: one last word from each
                    due = t >= c["final"]
                    if due:
                        c["done"] = True
                if not due or (row["reports"] and t - row["reports"][-1]["t"] < MIN_GAP):
                    continue
                ef_est = max(st["ef"] - (1 if rg.random() < 0.4 else 0), 0)
                cxx, cyy, road = self._chaser(pts, x, y, row["s"], rg, c["dmul"], c["side"], c["behind"])
                off = math.hypot(cxx - x, cyy - y)
                brg = (math.degrees(math.atan2(x - cxx, y - cyy)) + 360.0) % 360.0
                kk = int(np.argmin(np.hypot(cx - cxx, cy - cyy)))
                row["reports"].append({"id": self._next, "cid": c["cid"], "name": c["name"], "kind": "tornado", "t": float(t), "who": c["who"], "stage": st["stage"],
                                       "ef_est": ef_est, "desc": describe(st, ef_est), "town": f"{cs[kk]['name']}, {cs[kk]['state']}",
                                       "dist_mi": round(float(np.hypot(cx[kk] - cxx, cy[kk] - cyy)) / 1609.344, 1),
                                       "x": round(cxx), "y": round(cyy), "road": road, "tx": round(x), "ty": round(y),
                                       "off_mi": round(off / 1609.344, 1), "toward": _DIRS[int((brg + 22.5) // 45) % 8], "photo": False})
                self._next += 1
                c["n"] += 1
                c["last_stage"] = st["stage"]
                c["next"] = t + rg.uniform(*REPORT_EVERY) * (0.7 if st["ef"] >= 3 else 1.0)

    # -------------------------------------------------------------- names, hail and wind reports
    def _name(self, rng) -> str:
        for _ in range(40):
            n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if n not in self._names:
                break
        self._names.add(n)
        return n

    def storm_reports(self, t: float) -> None:
        """Chasers on the severe storms give hail sizes and wind gusts as they see them: a chaser a few km off the storm's core, on
        the road, every few minutes, the hail as the nearest standard size (quarter, golf ball ...) to the radar's estimate with a
        little spread, the gust in mph, measured (a vehicle's anemometer) or estimated.  The warnings read them (storm_obs)."""
        sim = self.sim
        cs, cx, cy = self._cities()
        storms = getattr(getattr(sim, "warnings", None), "last_storms", None) or []
        seed = int(sim.settings.get("seed", 0) or 0)
        self.srep = [r for r in self.srep if t - r["t"] <= STORM_KEEP]
        for s in storms:
            sid = int(s["storm"])
            hail, mph = float(s.get("hail_radar", 0.0)), float(s.get("wind_radar", 0.0)) * 2.23694
            if hail < STORM_MIN_HAIL and mph < STORM_MIN_MPH:
                continue
            self._storm_seen[sid] = t
            chasers = self.storm_chasers.setdefault(sid, [])
            d = np.hypot(cx - s["cx"], cy - s["cy"])
            near = float(d.min()) <= 14000.0
            rs = random.Random(_seed(seed, sid, int(t // 30), "storm"))
            if near and len(chasers) < STORM_CHASERS + (1 if (hail >= 2.0 or mph >= 75.0) else 0) and rs.random() < 0.06 * (1.0 if self._daylight(t, s["cx"], s["cy"]) else NIGHT_SHARE):
                u = rs.random()
                chasers.append({"cid": len(chasers) + 1, "name": self._name(rs), "who": "Storm chaser" if u < 0.7 else "Trained spotter",
                                "next": t + rs.uniform(20.0, 90.0), "n": 0, "dmul": rs.uniform(1.0, 2.0),
                                "side": 1.0 if rs.random() < 0.7 else -1.0, "behind": rs.uniform(-1500.0, 2500.0)})
            mine = [r for r in self.srep if r.get("storm") == sid]     # wall / funnel cloud reports have no storm
            for c in chasers:
                if t < c["next"] or c["n"] >= STORM_PER or len(mine) >= STORM_MAX:
                    continue
                if mine and t - max(r["t"] for r in mine) < STORM_GAP:
                    continue
                rg = random.Random(_seed(seed, sid, c["cid"], c["n"], "rep"))
                fake = [[0.0, s["x"] - s["vx"] * 60.0, s["y"] - s["vy"] * 60.0], [60.0, s["x"], s["y"]]]
                x, y, road = self._chaser(fake, float(s["cx"]), float(s["cy"]), 0.2, rg, c["dmul"], c["side"], c["behind"])
                kk = int(np.argmin(np.hypot(cx - x, cy - y)))
                town = f"{cs[kk]['name']}, {cs[kk]['state']}"
                base = {"cid": c["cid"], "name": c["name"], "who": c["who"], "storm": sid, "t": float(t), "x": round(x), "y": round(y),
                        "road": road, "town": town}
                made = []
                if hail >= STORM_MIN_HAIL and (mph < STORM_MIN_MPH or rg.random() < 0.5):
                    want = hail * rg.uniform(0.85, 1.1)
                    size = min(HAIL_SIZES, key=lambda v: abs(v - want))
                    made.append(dict(base, kind="hail", hail=size, desc=f"{HAIL_NAMES[size]} hail ({size:.2f} in)"))
                if not made and mph >= STORM_MIN_MPH:
                    gust = int(round(mph * rg.uniform(0.9, 1.05) / 5.0) * 5)
                    how = "measured" if rg.random() < 0.4 else "estimated"
                    made.append(dict(base, kind="wind", mph=gust, desc=f"{gust} mph wind gust ({how})"))
                for r in made:
                    r["id"] = self._next
                    self._next += 1
                    self.srep.append(r)
                c["n"] += 1
                c["next"] = t + rg.uniform(*STORM_EVERY)
        for sid in [k for k, v in self._storm_seen.items() if t - v > 600.0]:        # the storm is gone: so are its chasers
            self._storm_seen.pop(sid, None)
            self.storm_chasers.pop(sid, None)

    def rotation_reports(self, t: float) -> None:
        """Chasers on a rotating storm's base report what they see before a tornado: a wall cloud (a rotation, MIN_VROT under a rotating
        updraft), a rotating wall cloud (a mesocyclone), a funnel cloud (a tornadic-strength couplet with no tornado on the ground
        yet).  One chaser to a rotation, off it on the road; each sight once, and again only after ROT_REPEAT s.  A rotation that has
        a tornado is the tornado reports'."""
        sim = self.sim
        cs, cx, cy = self._cities()
        seed = int(sim.settings.get("seed", 0) or 0)
        items = [c for c in getattr(getattr(sim, "rotations", None), "items", []) if c["cyc"] > 0 and not c["lost"]]
        for c in items:
            rid = int(c["id"])
            vr, uh = float(c["vrot"]), float(c["uh"])
            young = False
            if c.get("tor") is not None or c["state"] in ("tornado", "violent"):
                tp = sim.tor_paths.get(c.get("tor")) if c.get("tor") is not None else None
                young = bool(tp) and t - tp[0][0] <= 120.0          # a tornado seconds old was a funnel cloud a moment ago
                if not young:
                    continue
            if young:
                kind = "funnel"
            elif c["state"] == "strong" and vr >= 19.0:
                kind = "funnel"
            elif vr >= 13.0 and uh >= 60.0:
                kind = "rotwall"
            elif vr >= 10.0 and uh >= 25.0:
                kind = "wall"
            else:
                continue
            chasers = self.rot_chasers.setdefault(rid, [])
            rs = random.Random(_seed(seed, rid, int(t // 30), "rotwatch"))
            if len(chasers) < (2 if vr >= 18.0 else 1) and float(np.hypot(cx - c["x"], cy - c["y"]).min()) <= 40000.0 \
                    and rs.random() < (ROT_P if not chasers else ROT_P * 0.25) * (1.0 if self._daylight(t, c["x"], c["y"]) else 0.6):
                u = rs.random()
                chasers.append({"cid": len(chasers) + 1, "name": self._name(rs), "who": "Storm chaser" if u < 0.7 else "Trained spotter",
                                "next": t + rs.uniform(5.0, 40.0), "n": 0, "said": {}, "dmul": rs.uniform(1.1, 2.0),
                                "side": 1.0 if rs.random() < 0.75 else -1.0, "behind": rs.uniform(-500.0, 2500.0)})
            for ch in chasers:
                last = ch["said"].get(kind)
                if t < ch["next"] or ch["n"] >= ROT_PER or (last is not None and t - last < ROT_REPEAT):
                    continue
                rg = random.Random(_seed(seed, rid, ch["n"], "rotrep"))
                h = c.get("hist") or []
                mv = ([[0.0, float(h[0][1]), float(h[0][2])], [60.0, float(c["x"]), float(c["y"])]] if len(h) > 1
                      else [[0.0, c["x"] - 600.0, c["y"] - 300.0], [60.0, c["x"], c["y"]]])
                x, y, road = self._chaser(mv, float(c["x"]), float(c["y"]), 0.15, rg, ch["dmul"], ch["side"], ch["behind"])
                kk = int(np.argmin(np.hypot(cx - x, cy - y)))
                fast = float(c.get("raw", vr)) >= 18.0 or (len(h) > 2 and h[-1][3] - h[0][3] > 6.0)
                desc = {"wall": "wall cloud", "rotwall": ("rapidly rotating wall cloud" if fast else "rotating wall cloud"),
                        "funnel": ("funnel cloud, rapidly rotating" if fast else "funnel cloud, not on the ground")}[kind]
                if last is not None:                                       # the same sight again: an update, not a repeat
                    desc += {"wall": ", still there", "rotwall": ", still rotating", "funnel": ", still aloft"}[kind]
                self.srep.append({"id": self._next, "cid": ch["cid"], "name": ch["name"], "who": ch["who"], "kind": kind, "rot": rid,
                                  "t": float(t), "x": round(x), "y": round(y), "road": road, "desc": desc,
                                  "town": f"{cs[kk]['name']}, {cs[kk]['state']}", "vrot_kt": round(vr * 1.943844)})
                self._next += 1
                ch["n"] += 1
                ch["said"][kind] = t
                ch["next"] = t + rg.uniform(30.0, 120.0)
        live = {int(c["id"]) for c in items}
        for rid in [k for k in self.rot_chasers if k not in live]:
            self.rot_chasers.pop(rid, None)

    def storm_obs(self, x: float, y: float, t: float) -> tuple:
        """(largest hail in, strongest gust mph) reported within STORM_NEAR of (x, y) in the last 20 minutes."""
        h = m = 0.0
        for r in self.srep:
            if t - r["t"] <= 1200.0 and math.hypot(r["x"] - x, r["y"] - y) <= STORM_NEAR:
                h, m = max(h, r.get("hail", 0.0)), max(m, float(r.get("mph", 0.0)))
        return h, m

    def storm_report_near(self, x: float, y: float):
        near = [r for r in self.srep if r["kind"] in ("hail", "wind") and math.hypot(r["x"] - x, r["y"] - y) <= STORM_NEAR]
        return max(near, key=lambda r: r["t"]) if near else None

    def storm_json(self) -> list:
        return list(self.srep)

    # -------------------------------------------------------------- what the rest of the run reads
    def reported_near(self, x: float, y: float, reach: float = 4000.0):
        """The first spotter report on a tornado within ``reach`` m of (x, y), or None (the warning goes observed)."""
        for row in self.rows.values():
            if row["reports"] and math.hypot(row.get("x", 1e12) - x, row.get("y", 1e12) - y) <= reach:
                return row["reports"][0]
        return None

    def find(self, rid: int):
        for row in self.rows.values():
            for r in row["reports"]:
                if r["id"] == rid:
                    return r
        return None

    def to_json(self) -> list:
        out = []
        for row in self.rows.values():
            last = row["reports"][-1] if row["reports"] else None
            out.append({"tid": row["tid"], "x": round(row.get("x", 0.0)), "y": round(row.get("y", 0.0)), "stage": row.get("stage"),
                        "shape": row.get("shape"), "ef": row.get("ef"), "mph": round(row.get("wind", 0.0) * 2.23694),
                        "active": row.get("active"), "t0": row["t0"], "t": row.get("t"),
                        "desc": last["desc"] if last else None, "reports": row["reports"]})
        return out

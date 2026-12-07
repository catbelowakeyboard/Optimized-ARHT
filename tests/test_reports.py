import random
import types
import unittest
from unittest.mock import patch

import numpy as np

from arhtmodelviewer import geo, landscape, reports as R, swath as sw

PROJ = geo.Lambert(35.2, -97.6)
X0, Y0 = (float(np.ravel(v)[0]) for v in PROJ.fwd(np.array([35.34]), np.array([-97.49])))
NO_ROADS = patch.object(landscape, "roads", lambda proj, box, major: {"roads": []})


def pts_for(n, peak_ef=4):
    """A tornado track rising to peak_ef and back: (t, x, y, wind, Vrot, CC, EF, zoom wind, rmw, dp)."""
    out = []
    for i in range(n):
        f = 1 - abs(i - n * 0.55) / (n * 0.6)
        ef = int(np.clip(round(f * peak_ef), 0, 5))
        wind = sw.EF_WIND[ef] + 3 + 4 * f
        out.append((i * 20.0, X0 + i * 300.0, Y0 + i * 150.0, round(wind, 1), 30.0, 30.0, 0.6, ef, None,
                    150.0 * f + 40 if i % 2 == 0 else None, None))
    return out


def make_sim():
    tor = types.SimpleNamespace(id=1, found=True, seen=9, s=0.9, x=0, y=0, vrot=40.0)
    return types.SimpleNamespace(proj=PROJ, start_ms=1.7e12 + 18 * 3.6e6, settings={"seed": 3}, tor_paths={1: pts_for(60)},
                                 tornadoes=types.SimpleNamespace(items=[tor]))


class ReportTests(unittest.TestCase):
    def setUp(self):
        NO_ROADS.start()
        self.addCleanup(NO_ROADS.stop)

    def test_a_tornado_goes_through_its_stages_and_gets_a_few_chasers_reports(self):
        sim = make_sim()
        rp = R.TornadoReports(sim)
        seen = []
        for t in range(100, 1200, 20):
            sim.tor_paths[1] = [p for p in pts_for(60) if p[0] <= t]
            if len(sim.tor_paths[1]) < 2:
                continue
            rp.update(float(t))
            seen.append(rp.rows[1]["stage"])
        self.assertIn("Mature", seen)
        row = rp.to_json()[0]
        self.assertTrue(2 <= len(row["reports"]) <= R.MAX_REPORTS)
        self.assertIsNotNone(rp.reported_near(row["x"], row["y"]))
        self.assertIsNotNone(rp.find(row["reports"][0]["id"]))
        sim.tornadoes.items = []
        rp.update(1300.0)
        self.assertEqual(rp.to_json()[0]["stage"], "Dissipated")

    def test_descriptions(self):
        self.assertTrue(R.describe({"ef": 1, "shape": "rope", "stage": "Mature"}, 1).startswith("weak rope tornado"))
        self.assertIn("wedge", R.describe({"ef": 3, "shape": "wedge", "stage": "Mature"}, 3))

    def test_a_chaser_snaps_to_a_paved_road_clear_of_the_tornado(self):
        sim = make_sim()
        x, y = sim.tor_paths[1][-1][1], sim.tor_paths[1][-1][2]
        road = [[0, True, [(x + 2000) / 1000, (y - 6000) / 1000, (x + 2000) / 1000, (y + 6000) / 1000]]]
        with patch.object(landscape, "roads", lambda proj, box, major: {"roads": road}):
            cx, cy, on = R.TornadoReports(sim)._chaser(sim.tor_paths[1], x, y, 0.8, random.Random(1))
        self.assertTrue(on)
        self.assertLess(abs(cx - (x + 2000)), 1)
        self.assertGreaterEqual(np.hypot(cx - x, cy - y), R.SAFE)

    def test_hail_and_wind_reports_on_a_severe_storm_count_for_its_warning(self):
        sim = make_sim()
        x, y = sim.tor_paths[1][-1][1], sim.tor_paths[1][-1][2]
        sim.warnings = types.SimpleNamespace(last_storms=[dict(storm=7, x=x, y=y, cx=x, cy=y, vx=12.0, vy=6.0,
                                                               hail_radar=1.75, wind_radar=30.0)])
        rp = R.TornadoReports(sim)
        seen, obs = {}, (0.0, 0.0)
        for t in range(100, 7000, 30):
            rp.update(float(t))
            seen.update({r["id"]: r for r in rp.storm_json()})
            obs = max(obs, rp.storm_obs(x, y, float(t)))
        self.assertTrue(seen and all(r["name"] for r in seen.values()))
        self.assertTrue(obs[0] >= 1.0 or obs[1] >= 58)
        self.assertLessEqual(len(seen), 12)                       # rare: a few over nearly two hours

    def test_wall_cloud_then_funnel_cloud_under_a_strengthening_rotation(self):
        sim = make_sim()
        x, y = sim.tor_paths[1][-1][1], sim.tor_paths[1][-1][2]
        sim.rotations = types.SimpleNamespace(items=[dict(id=5, x=x, y=y, vrot=13.0, raw=13.0, uh=70.0, w=6.0, cyc=1, lost=0.0,
                                                          tor=None, state="rotation",
                                                          hist=[[0, x - 800, y - 400, 25.0], [200, x, y, 30.0]])])
        rp = R.TornadoReports(sim)
        seen = {}
        for t in range(100, 6000, 30):
            it = sim.rotations.items[0]
            it["vrot"] = 13.0 if t < 1500 else 17.0 if t < 3000 else 24.0
            it["uh"] = 70.0 if t < 1500 else 160.0 if t < 3000 else 350.0
            it["state"] = "rotation" if t < 3000 else "strong"
            rp.rotation_reports(float(t))
            seen.update({r["id"]: r for r in rp.storm_json()})
        kinds = [r["kind"] for r in seen.values()]
        self.assertTrue(set(kinds) <= set(R.CLOUD_KINDS))
        self.assertTrue(2 <= len(kinds) <= 2 * R.ROT_PER)
        self.assertTrue({"rotwall", "funnel"} <= set(kinds))
        self.assertIsNone(rp.storm_report_near(x, y))             # not hail or wind: no severe warning from it

    def test_a_wall_cloud_report_never_stops_the_hail_and_tornado_reports(self):
        # a wall cloud report (no storm id) next to a severe storm once broke every update for half an hour
        sim = make_sim()
        x, y = sim.tor_paths[1][-1][1], sim.tor_paths[1][-1][2]
        sim.warnings = types.SimpleNamespace(last_storms=[dict(storm=7, x=x, y=y, cx=x, cy=y, vx=12.0, vy=6.0,
                                                               hail_radar=1.75, wind_radar=30.0)])
        rp = R.TornadoReports(sim)
        rp.srep.append({"id": 99, "kind": "wall", "rot": 5, "t": 90.0, "x": x, "y": y, "desc": "wall cloud"})
        rp.storm_chasers[7] = [{"cid": 1, "name": "A B", "who": "Storm chaser", "next": 0.0, "n": 0, "dmul": 1.0,
                                "side": 1.0, "behind": 0.0}]
        rp.update(100.0)
        self.assertIn("hail", [r["kind"] for r in rp.storm_json()])
        self.assertIn(1, rp.rows)                                  # the tornado's row: its reports go on


if __name__ == "__main__":
    unittest.main()

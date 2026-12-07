"""Hurricane mode: the cyclone fix interval is a setting; category hold, motion and track are in model time."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer import hurricane, sim as simmod
from arhtmodelviewer.sim import KT, Simulation, _thin_track


def cyclone_sim(fix_every):
    s = Simulation.__new__(Simulation)
    s.settings = {"hurricane": {"on": True, "fix_every_s": fix_every, "core_pushes": False}}
    notes = []
    s.engine = SimpleNamespace(t=0.0, patches=[], hold_point=None, note=lambda k, txt: notes.append(txt))
    s.env = SimpleNamespace(ocean=object())
    s.cyclones = [{"id": 1, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "t": 0.0, "t0": 0.0, "rmw": 5e4,
                   "pmin": None, "vmax": 15.0, "track": [], "active": True, "cat": "TD",
                   "next_push": 0.0, "pushes": 0, "seed_rmw": 5e4}]
    s._next_cyclone = 0.0
    return s, notes


def run(s, until, kt, start=0.0):
    fixes = []
    fix = lambda env, patches, x, y, **k: {"x": x, "y": y, "pmin": 1000.0, "vmax": kt * KT, "rmw": 5e4}
    with patch.object(hurricane, "cyclone_fix", fix):
        t = start
        while t <= until:
            s.engine.t = t
            before = s._next_cyclone
            s._cyclones_step()
            if s._next_cyclone != before:
                fixes.append(t)
            t += 5.0
    return fixes


class CycloneUpdateTests(unittest.TestCase):
    def test_fix_interval_follows_the_setting_and_is_clamped(self):
        for every, want in ((10.0, 10.0), (60.0, 60.0), (1.0, 10.0), (5000.0, 600.0)):
            s, _ = cyclone_sim(every)
            fixes = run(s, 1300.0, 30.0, start=5.0)
            self.assertEqual(fixes[1] - fixes[0], want, every)

    def test_category_announced_after_the_same_model_time_at_any_interval(self):
        for every in (10.0, 60.0):
            s, notes = cyclone_sim(every)
            run(s, 30.0, 30.0, start=5.0)                    # a depression for a while
            start = s.engine.t + 5.0
            run(s, start + 50.0, 40.0, start=start)          # tropical-storm winds for under CAT_HOLD
            self.assertEqual(s.cyclones[0]["cat"], "TD", every)
            run(s, start + 130.0, 40.0, start=start + 55.0)
            self.assertEqual(s.cyclones[0]["cat"], "TS", every)
            self.assertEqual(sum("tropical storm" in n for n in notes), 1, every)

    def test_motion_waits_for_enough_model_time(self):
        s, _ = cyclone_sim(10.0)
        with patch.object(hurricane, "cyclone_fix",
                          lambda env, patches, x, y, **k: {"x": 5.0 * env_t[0], "y": 0.0, "pmin": 1000.0,
                                                           "vmax": 20.0, "rmw": 5e4}):
            env_t = [0.0]
            for t in range(5, 400, 5):
                s.engine.t = env_t[0] = float(t)
                s._cyclones_step()
                if t < simmod.MOTION_SPAN:
                    self.assertEqual(s.cyclones[0]["vx"], 0.0, t)
        self.assertAlmostEqual(s.cyclones[0]["vx"], 5.0, places=6)

    def test_track_sent_to_the_page_is_thinned_and_windowed(self):
        track = [[float(t), 0.0, 0.0, 1000.0, 30.0] for t in range(0, 100001, 10)]
        out = _thin_track(track)
        self.assertIs(out[-1], track[-1])
        self.assertGreaterEqual(out[0][0], track[-1][0] - 1500 * 60.0)
        self.assertTrue(all(b[0] - a[0] >= 60.0 - 1e-6 for a, b in zip(out[:-2], out[1:-1])))
        self.assertLessEqual(len(out), 1502)


if __name__ == "__main__":
    unittest.main()


class CycloneTrackingTests(unittest.TestCase):
    def test_grid_steers_with_the_cyclone_not_its_rainband_cells(self):
        from arhtmodelviewer.engine import Engine
        eng = Engine.__new__(Engine)
        eng.patches = [SimpleNamespace(updraft_track=[[t, 1000.0 * t, 0.0, 20.0] for t in range(0, 1200, 60)])]
        eng.hold_point, eng.hold_motion = None, None
        self.assertAlmostEqual(eng.storm_motion_measured()[0], 1000.0)      # storms: their updrafts' motion
        eng.hold_point = (0.0, 0.0, 150000.0)
        self.assertIsNone(eng.storm_motion_measured(), "a hurricane run waits for the cyclone's own motion")
        eng.hold_motion = (-7.0, 2.0)
        self.assertEqual(eng.storm_motion_measured(), (-7.0, 2.0))

    def test_steering_waits_for_half_an_hour_of_fixes_and_holds_the_fitted_centre(self):
        s, _ = cyclone_sim(60.0)
        with patch.object(hurricane, "cyclone_fix", lambda env, patches, x, y, **k: {
                "x": -5.0 * s.engine.t + (8000.0 if int(s.engine.t) % 120 else -8000.0), "y": 0.0,
                "pmin": 1005.0, "vmax": 20.0, "rmw": 5e4}):
            for t in range(60, 3700, 60):
                s.engine.t = float(t)
                s._cyclones_step()
                if t < simmod.STEER_SPAN:
                    self.assertIsNone(s.engine.hold_motion, t)
        vx, vy = s.engine.hold_motion
        self.assertAlmostEqual(vx, -5.0, delta=0.2)
        self.assertAlmostEqual(s.engine.hold_point[0], -5.0 * s.engine.t, delta=2000.0,
                               msg="the fitted centre, not the fix hopping 8 km either side")


class EyeNestTests(unittest.TestCase):
    def nests(self, hold):
        from arhtmodelviewer import nest
        n = nest.Nests.__new__(nest.Nests)
        n.engine = SimpleNamespace(hold_point=hold, t=0.0, env=SimpleNamespace(grid=SimpleNamespace(dx=5000.0), offset=(0.0, 0.0)),
                                   note=lambda *a: None)
        n.items, n.excluded, n.placed = [], set(), []
        n._side_cells = lambda: 24
        n._parent_rect_at = lambda x, y: (x, y)
        def place(pr, track_id, old=None, why=""):
            n.placed.append((pr, track_id, old is not None))
            if old is None:
                n.items.append(SimpleNamespace(track_id=track_id, pin=None, hand=False, patch=SimpleNamespace(to_json=lambda: {
                    "x0": pr[0] - 60000.0, "x1": pr[0] + 60000.0, "y0": pr[1] - 60000.0, "y1": pr[1] + 60000.0})))
            return True
        n.place = place
        n.drop = lambda m, why: n.items.remove(m)
        return n

    def test_one_nest_on_the_eye_replaced_as_it_moves_and_storm_nests_dropped(self):
        from arhtmodelviewer import nest
        n = self.nests((0.0, 0.0, 150000.0))
        n.items.append(SimpleNamespace(track_id=4, pin=None, hand=False, patch=None))           # a rainband cell's nest
        n._manage_eye()
        self.assertEqual([m.track_id for m in n.items], [nest.EYE])
        self.assertEqual(n.placed, [((0.0, 0.0), nest.EYE, False)])
        n.engine.hold_point = (10000.0, 0.0, 150000.0)                     # under REPLACE_FRAC of its 120 km side
        n._manage_eye()
        self.assertEqual(len(n.placed), 1)
        n.engine.hold_point = (40000.0, 0.0, 150000.0)
        n._manage_eye()
        self.assertEqual(n.placed[-1], ((40000.0, 0.0), nest.EYE, True))

    def test_an_eye_nest_deleted_by_hand_stays_off(self):
        from arhtmodelviewer import nest
        n = self.nests((0.0, 0.0, 150000.0))
        n.excluded.add(nest.EYE)
        n._manage_eye()
        self.assertEqual(n.items, [])

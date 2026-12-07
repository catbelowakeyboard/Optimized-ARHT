"""The tornado track generator (tornado track generator/tornado_tracks.py): UH points + the model's own tornadoes
-> rated, described tornado tracks."""
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("tornado_tracks", ROOT / "tornado track generator" / "tornado_tracks.py")
tt = importlib.util.module_from_spec(spec)
sys.modules["tornado_tracks"] = tt          # (its dataclasses look themselves up there)
spec.loader.exec_module(tt)


def surge(peak, at=40, base=None, width=6):
    """0-3 km UH by minute: a steady mesocyclone (``base``, default half the peak) surging to ``peak`` for
    ``width`` minutes from minute ``at``."""
    base = 0.5 * peak if base is None else base
    return lambda m: peak if at <= m < at + width else base


def storm(x0, y0, vx, vy, t0, minutes, uh03, uh25=400.0, wind=20.0):
    """One storm's points, a minute apart, with 0-3 km UH ``uh03(minute)``."""
    return [[t0 + 60.0 * m, x0 + vx * 60.0 * m, y0 + vy * 60.0 * m, uh25, uh03(m), wind] for m in range(minutes)]


def model_tornado(minutes, ef=2, vx=15, vy=5, dx=0.0, **kw):
    """The model's own tornado on storm() (x = vx t, y = vy t), every 30 s over ``minutes`` (a range)."""
    pts = [[30.0 * h, vx * 30.0 * h + dx, vy * 30.0 * h, ef] for h in range(2 * minutes.start, 2 * minutes.stop)]
    return dict(id=1, ef=ef, pts=pts, wind=kw.get("wind", 50.0), vrot=kw.get("vrot", 30.0), cc=kw.get("cc", 0.7),
                t0=pts[0][0], t1=pts[-1][0])


def ratings(points, model=(), dx=1000.0):
    return [t.rating for t in tt.tornadoes(tt.link(points), dx, model=model)]


class TornadoTrackTests(unittest.TestCase):
    def test_two_storms_side_by_side_stay_two_tracks(self):
        a = storm(0, 0, 15, 5, 0, 60, lambda m: 50.0)
        b = storm(30000, 0, 15, 5, 0, 60, lambda m: 50.0)
        tracks = tt.link(a + b)
        self.assertEqual(sorted(len(t.pts) for t in tracks), [60, 60])
        for t in tracks:
            xs = {round(p[1] - 15 * 60 * (p[0] / 60)) for p in t.pts}
            self.assertEqual(len(xs), 1, "a track took points of the other storm")

    def test_a_storm_that_drops_out_for_a_few_minutes_is_still_the_same_storm(self):
        pts = [p for p in storm(0, 0, 15, 5, 0, 90, lambda m: 50.0) if not 40 <= p[0] / 60 < 46]
        self.assertEqual([len(t.pts) for t in tt.link(pts)], [84])

    def test_a_steady_mesocyclone_is_no_tornado_its_surges_are(self):
        # a supercell's mesocyclone lasts hours; its tornadoes come with the surges (cyclic tornadogenesis)
        steady = storm(0, 0, 15, 5, 0, 120, lambda m: 500.0)
        self.assertEqual(tt.tornadoes(tt.link(steady), 1000.0), [])
        cyclic = storm(0, 0, 15, 5, 0, 120, lambda m: 900.0 if 40 <= m < 48 or 80 <= m < 90 else 500.0)
        tors = tt.tornadoes(tt.link(cyclic), 1000.0)
        self.assertEqual([len(t.pts) for t in tors], [8, 10])
        self.assertEqual([t.nth for t in tors], [1, 2])

    def test_a_long_surge_is_one_tornado_not_cut_up_as_the_storms_median_catches_up(self):
        pts = storm(0, 0, 15, 5, 0, 120, lambda m: 900.0 if 40 <= m < 85 else 400.0)
        self.assertEqual([len(t.pts) for t in tt.tornadoes(tt.link(pts), 1000.0)], [45])

    def test_no_tornado_while_the_storm_is_young_and_a_one_minute_blip_is_left_out(self):
        early = storm(0, 0, 15, 5, 0, 60, surge(800.0, at=5, width=10))
        self.assertEqual(ratings(early), [], "nothing in the first 20 min")
        blip = storm(0, 0, 15, 5, 0, 60, surge(800.0, width=1))
        self.assertEqual(ratings(blip), [])

    def test_uh_alone_rates_no_higher_than_ef1_and_less_on_coarser_grids(self):
        self.assertEqual(ratings(storm(0, 0, 15, 5, 0, 60, surge(tt.EF_UH03[0] + 1))), ["(E)F0"])
        self.assertEqual(ratings(storm(0, 0, 15, 5, 0, 60, surge(tt.EF_UH03[5] * 3))), ["(E)F1"])
        weak = tt.EF_UH03[1] * tt.grid_scale(1000.0) - 1        # EF1 on 1 km, ...
        self.assertEqual(ratings(storm(0, 0, 15, 5, 0, 60, surge(weak)), dx=1000.0), ["(E)F0"])
        self.assertEqual(ratings(storm(0, 0, 15, 5, 0, 60, surge(weak)), dx=3000.0), ["(E)F1"], "... thresholds scale")

    def test_the_model_wind_can_raise_a_uh_only_rating(self):
        pts = storm(0, 0, 15, 5, 0, 60, surge(tt.EF_UH03[0] + 1), wind=tt.EF_WIND[1] + 1)
        self.assertEqual(ratings(pts), ["(E)F1"])

    def test_the_models_own_tornado_is_drawn_once_as_it_is(self):
        pts = storm(0, 0, 15, 5, 0, 90, lambda m: 3000.0 if 40 <= m < 75 else 1000.0)
        m = model_tornado(range(39, 76), ef=4)
        tors = tt.tornadoes(tt.link(pts), 1000.0, model=[m])
        self.assertEqual([(t.rating, t.model is m) for t in tors], [("(E)F4", True)])
        self.assertEqual(tors[0].pts[0][0], m["t0"])
        self.assertEqual(tors[0].pts[-1][0], m["t1"], "from the model's touchdown to its lift-off")
        self.assertEqual(tors[0].path()[1], [round(m["pts"][1][1] / 1000, 2), round(m["pts"][1][2] / 1000, 2)])

    def test_uh_only_tornadoes_need_the_rotation_this_runs_own_tornadoes_had(self):
        # the run's own tornado sits at 3000 m2/s2: a surge to 800 elsewhere is a mesocyclone, not a tornado
        pts = storm(0, 0, 15, 5, 0, 90, lambda m: 3000.0 if 40 <= m < 50 else 400.0)
        pts += storm(60000, 0, 15, 5, 0, 90, surge(800.0, at=60))
        model = [model_tornado(range(39, 51), ef=2)]
        self.assertEqual(ratings(pts, model), ["(E)F2"])
        pts += storm(-60000, 0, 15, 5, 0, 90, surge(2800.0, at=60))
        self.assertEqual(ratings(pts, model), ["(E)F2", "(E)F1"], "this one has it (UH-only: EF1 at most)")

    def test_a_model_tornado_elsewhere_is_its_own_track(self):
        pts = storm(0, 0, 15, 5, 0, 60, surge(tt.EF_UH03[5] * 3))
        far = model_tornado(range(38, 46), ef=0, dx=40000.0)
        tors = tt.tornadoes(tt.link(pts), 1000.0, model=[far])
        self.assertEqual(sorted((t.rating, t.model is not None) for t in tors), [("(E)F0", True), ("(E)F1", False)])

    def test_the_description_tells_where_when_which_way_and_why(self):
        pts = storm(0, 0, 15, 5, 0, 90, lambda m: 3000.0 if 40 <= m < 60 else 1000.0)
        m = model_tornado(range(39, 61), ef=3, vrot=40.0, cc=0.62)
        t = tt.tornadoes(tt.link(pts), 1000.0, model=[m])[0]
        towns = [(-5000.0, 20000.0, "Testville", "OK", "town")]          # north-west of the touchdown
        s = t.summary(925774200000.0, towns)
        text = s["text"]
        self.assertIn("of Testville, OK", text)
        self.assertIn("at 00:09Z", text)                          # 23:30Z + 39 min
        self.assertIn(" ENE at ", text)
        self.assertIn("Vrot", text)
        self.assertIn("CC 0.62", text)
        self.assertTrue(any(w.split("{")[0] in text for w in tt.STORM_ONLY), "its storm's only tornado")
        self.assertIn("strong", text.lower(), "an EF3 of 22 min gets a fitting remark")
        uh_only = tt.tornadoes(tt.link(storm(0, 0, 15, 5, 0, 60, surge(600.0))), 1000.0)[0]
        uh_text = uh_only.summary(None)["text"]
        self.assertTrue(any(w.split(":")[0].split(";")[0] in uh_text for w in tt.UH_ONLY), "estimated from UH")
        self.assertNotIn("lifting.", uh_text, "no dangling clause without a place or time")

    def test_stronger_tornadoes_get_a_longer_survey_like_account(self):
        def account(ef_along):
            n = len(ef_along)
            pts = storm(0, 0, 15, 5, 0, 120, lambda m: 3000.0 if 40 <= m < 40 + n // 2 + 2 else 1000.0)
            m = model_tornado(range(40, 40 + n // 2), ef=max(ef_along))
            for q, e in zip(m["pts"], ef_along):
                q[3] = e
            towns = [(15 * 60.0 * 50, 5 * 60.0 * 50 + 1000.0, "Midway", "KS", "town")]   # on the path at minute 50
            t = tt.tornadoes(tt.link(pts), 1000.0, model=[m])[0]
            return t.summary(925774200000.0, towns)["text"]
        weak = account([0] * 10 + [1] * 10 + [0] * 10)
        violent = account([1] * 6 + [2] * 6 + [3] * 6 + [4] * 30 + [3] * 6 + [1] * 6)
        self.assertGreater(len(violent), 1.3 * len(weak), "even against a long weak tornado")
        self.assertEqual(sum(sc in violent for sc in tt.PEAK_SCENE + tt.PEAK_SCENE_TOWNS), 2, "two peak scenes")
        self.assertFalse(any(sc in violent for sc in tt.PEAK_SCENE_OPEN), "its path passed a town")
        self.assertIn("(E)F4", violent)
        self.assertIn("Midway, KS", violent, "the towns its path passed")
        self.assertIn("strengthened from (E)F1 to (E)F4", violent)
        self.assertIn("eakened to (e)f1" if "eakened" in violent else "eakening to (e)f1", violent.lower())
        self.assertTrue(any(w in violent for w in ("levelled", "level well-built")), "what EF4 winds do")
        self.assertNotIn("Winds of that strength", weak)

    def test_brief_tornadoes_before_a_strong_one_say_so_each_in_its_own_words(self):
        pts = storm(0, 0, 15, 5, 0, 130, lambda m: 1000.0)
        model = [dict(model_tornado(range(a, a + 3), ef=0), id=a) for a in (30, 38, 46, 54)]   # brief, weak
        model.append(dict(model_tornado(range(60, 80), ef=3), id=60))                          # the strong one
        model.append(dict(model_tornado(range(90, 93), ef=0), id=90))                          # brief, after it
        tors = tt.tornadoes(tt.link(pts), 1000.0, model=model)
        self.assertEqual([t.rating for t in tors], ["(E)F0"] * 4 + ["(E)F3", "(E)F0"])
        tt._precursors(tors)               # analyse() deals the notes out once the survey has set the ratings
        texts = [t.summary(None)["text"] for t in tors]
        lines = []
        for t, text in zip(tors[:4], texts[:4]):
            self.assertIs(t.before[1], tors[4])
            lines.append(t.before[0])
            self.assertIn("(E)F3 tornado", text)
        self.assertEqual(len(set(lines)), 4, "no two precursors worded alike")
        self.assertIn("4 min later", texts[3], "lifted at minute 56.5, the EF3 touched down at 60")
        self.assertIsNone(tors[5].before, "a brief tornado after the strong one is no precursor")
        self.assertEqual([t.of for t in tors], [6] * 6)
        self.assertTrue(any(w.split("{")[0] in texts[0] for w in tt.STORM_FIRST), "the storm's first tornado")
        self.assertTrue(any(w.split("{")[0] in texts[5] for w in tt.STORM_LAST), "the storm's last tornado")
        self.assertTrue(any(w.split("{")[0] in texts[2] for w in tt.STORM), "one in between")
        for line in tt.CYCLED:
            self.assertNotIn(line, texts[0], "the storm's first tornado had no earlier one")
        self.assertGreaterEqual(len(tt.PRECURSOR), 10)

    def test_the_shape_fits_the_strength_and_long_ones_change_through_their_life(self):
        def text(ef, minutes, cc=0.9):
            pts = storm(0, 0, 15, 5, 0, 130, lambda m: 1000.0)
            m = model_tornado(range(40, 40 + minutes), ef=ef, cc=cc)
            return tt.tornadoes(tt.link(pts), 1000.0, model=[m])[0].summary(None)["text"]
        has = lambda t, shapes: any(sh in t for sh in shapes)
        self.assertTrue(has(text(0, 4), tt.SHAPE_WEAK))
        self.assertTrue(has(text(3, 4), tt.SHAPE_STRONG))
        self.assertTrue(has(text(5, 4), tt.SHAPE_VIOLENT))
        long = text(4, 40)
        self.assertTrue(has(long, tt.SHAPE_BIRTH) and has(long, tt.SHAPE_DEATH), "birth, peak and death")
        self.assertFalse(has(text(4, 40, cc=0.9), tt.DEBRIS))
        self.assertTrue(has(text(4, 40, cc=0.3), tt.DEBRIS), "a debris signature shows as a debris cloud")

    def test_every_tornado_type_has_several_descriptions_and_the_map_names_the_type(self):
        for kind, words in tt.TYPES.items():
            self.assertGreaterEqual(len(words), 3, kind)
            self.assertEqual(len(set(words)), len(words), kind)
        for group in (tt.WEAK_TYPES, tt.STRONG_TYPES, tt.VIOLENT_TYPES):
            self.assertGreaterEqual(len(group), 3)
            self.assertTrue(all(k in tt.TYPES for k in group))
        pts = storm(0, 0, 15, 5, 0, 130, lambda m: 1000.0)
        t = tt.tornadoes(tt.link(pts), 1000.0, model=[model_tornado(range(40, 60), ef=5)])[0]
        s = t.summary(None)
        self.assertIn(s["look"], tt.VIOLENT_TYPES)
        self.assertTrue(any(d in s["text"] for d in tt.TYPES[s["look"]]), "the account describes that type")

    def test_descriptions_are_worded_differently_but_the_same_each_time_a_map_is_made(self):
        texts = set()
        for k in range(12):
            pts = storm(1000.0 * k, 0, 15, 5, 60.0 * k, 90, lambda m: 3000.0 if 40 <= m < 60 else 1000.0)
            t = tt.tornadoes(tt.link(pts), 1000.0, model=[model_tornado(range(39 + k, 61 + k), ef=3, dx=1000.0 * k)])[0]
            again = tt.tornadoes(tt.link(pts), 1000.0, model=[model_tornado(range(39 + k, 61 + k), ef=3, dx=1000.0 * k)])[0]
            self.assertEqual(t.summary(None)["text"], again.summary(None)["text"])
            texts.add(t.summary(None)["text"].split(" for ")[0].split(" ")[0])     # the first word
        self.assertGreater(len(texts), 1)

    def test_a_map_is_written_for_a_run(self):
        pts = storm(0, 0, 15, 5, 0, 60, surge(600.0))
        state = {"run_id": "test", "proj": {"lat0": 35.2, "lon0": -97.6}, "dx": 1000.0,
                 "start_ms": 925774200000.0, "uh_points": pts}
        with tempfile.TemporaryDirectory() as d:
            run = pathlib.Path(d) / "run"
            run.mkdir()
            (run / "state.json").write_text(json.dumps(state), encoding="utf-8")
            out = pathlib.Path(d) / "map.html"
            self.assertEqual(tt.main([str(run), "--out", str(out), "--no-open"]), 0)
            html = out.read_text(encoding="utf-8")
        data = json.loads(html.split("const D = ")[1].split(";\nconst cv")[0])
        self.assertEqual(len(data["tornadoes"]), 1)
        self.assertEqual(data["tornadoes"][0]["start"], "1999-05-04 00:10Z")      # 23:30Z + 40 min
        self.assertTrue(data["tornadoes"][0]["text"])
        self.assertIn("(E)F5", data["ratings"])
        self.assertIn('id="info"', html, "clicking a track opens its account")
        self.assertIn('id="sumbtn"', html, "the outbreak summary button")
        self.assertIn('id="storm"', html, "the storm filter")
        self.assertIn("hidden.has(t.rating)", html, "the strength filter")
        pops = [c[3] for c in data["cities"]]
        self.assertTrue(any(1000 <= p < 15000 for p in pops), "small towns near the tracks, for zooming in")
        self.assertTrue(any(p >= 15000 for p in pops))

    def test_a_map_takes_the_runs_own_tornadoes(self):
        pts = storm(0, 0, 15, 5, 0, 60, surge(tt.EF_UH03[5] * 3))
        state = {"run_id": "test", "proj": {"lat0": 35.2, "lon0": -97.6}, "dx": 1000.0,
                 "start_ms": 925774200000.0, "uh_points": pts, "tornado_tracks": [model_tornado(range(39, 47), ef=1)]}
        data = json.loads(tt.build_map(state).split("const D = ")[1].split(";\nconst cv")[0])
        self.assertEqual([(t["rating"], t["source"]) for t in data["tornadoes"]], [("(E)F1", "model")])
        o = data["outbreak"]
        self.assertEqual((o["count"], o["by_rating"], o["storms"]), (1, {"(E)F1": 1}, 1))
        self.assertIn("1 tornado touched down", o["text"])
        self.assertIn("The strongest was an (E)F1", o["text"])

    def test_the_outbreak_summary_counts_ratings_storms_and_names_the_strongest(self):
        a = dict(rating="(E)F1", storm=1, t0=0.0, minutes=5, miles=3.0, source="uh", start="1999-05-04 00:00Z",
                 end="00:04Z", **{"from": "", "to": ""})
        b = dict(a, rating="(E)F4", storm=2, t0=600.0, minutes=40, miles=30.5, source="model", end="00:50Z",
                 **{"from": "3 mi W of A, OK", "to": "in B, OK"})
        o = tt.outbreak([a, b])
        self.assertEqual(o["by_rating"], {"(E)F4": 1, "(E)F1": 1})
        self.assertEqual((o["count"], o["storms"], o["significant"]), (2, 2, 1))
        self.assertIn("between 00:00Z and 00:50Z", o["text"])
        self.assertIn("(E)F4 that lasted 40 min and tracked 30.5 mi from 3 mi W of A, OK to B, OK", o["text"])
        self.assertEqual(tt.outbreak([])["count"], 0)

    def test_a_uh_only_path_is_smooth_not_the_cell_to_cell_zigzag(self):
        # a straight track whose UH maxima hop a 1 km cell either side
        pts = [[60.0 * m, 15 * 60.0 * m, 1000.0 * (m % 2), 400, 400, 20] for m in range(10)]
        path = tt.smooth_path(pts)
        ys = [q[1] for q in path]
        self.assertLess(max(ys) - min(ys), 0.4, "the 1 km hops are gone")
        self.assertAlmostEqual(path[-1][0] - path[0][0], 15 * 60 * 9 / 1000.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()

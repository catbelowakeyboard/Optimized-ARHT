"""GR2Analyst's polling feed (polling.py): which of a run's volumes it lists, and under what time."""
import os
import tempfile
import time
import unittest
from pathlib import Path

from arhtmodelviewer import polling

SITE = "KDDC"


class FeedTimingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        (self.run / SITE).mkdir(parents=True)
        self.t0 = int(time.time()) - 10000

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, every, n, start=0):
        """n volumes written ``every`` s apart (their files' modification times)."""
        for k in range(start, start + n):
            f = self.run / SITE / f"{SITE}20261102_{k // 3600:02d}{k // 60 % 60:02d}{k % 60:02d}_V06"
            f.write_bytes(b"volume")
            t = self.t0 + every * k
            os.utime(f, (t, t))

    def listed(self):
        return [(p.name, t) for p, t in polling.volumes(self.run, SITE)]

    def test_a_run_slower_than_the_feed_lists_every_volume_when_it_was_made(self):
        self.make(every=60, n=10)
        got = self.listed()
        self.assertEqual(len(got), 10)
        self.assertEqual([t - self.t0 for _, t in got], [60 * k for k in range(10)])

    def test_a_fast_run_skips_ahead_to_its_newest_volume_instead_of_queueing(self):
        self.make(every=3, n=100)                     # one volume every 3 s for 5 minutes
        got = self.listed()
        times = [t for _, t in got]
        self.assertTrue(all(b - a >= polling.SPACING for a, b in zip(times, times[1:])),
                        "never two volumes within one of GR2Analyst's polls")
        last_made = self.t0 + 3 * 99
        self.assertEqual(got[-1][0], sorted(p.name for p in (self.run / SITE).iterdir())[-1], "the newest is listed")
        self.assertLessEqual(times[-1] - last_made, polling.SPACING, "the feed is current, not 15 min behind")
        mtimes = {p.name: int(p.stat().st_mtime) for p in (self.run / SITE).iterdir()}
        for name, t in got:
            newer = [n for n, m in mtimes.items() if n > name and m <= t]
            self.assertEqual(newer, [], "each listed volume is the newest one made by its time")

    def test_a_listed_volume_keeps_its_name_and_time_as_the_run_goes_on(self):
        self.make(every=3, n=40)
        before = self.listed()
        self.make(every=3, n=60, start=40)
        after = dict(self.listed())
        released = [(n, t) for n, t in before if t <= self.t0 + 3 * 39]
        self.assertTrue(released)
        for name, t in released:
            self.assertEqual(after.get(name), t)

    def test_skipped_volumes_stay_in_the_run_with_the_models_times(self):
        self.make(every=3, n=50)
        listed = {n for n, _ in self.listed()}
        files = sorted(p.name for p in (self.run / SITE).iterdir())
        self.assertEqual(len(files), 50, "the run keeps every volume")
        skipped = [n for n in files if n not in listed]
        self.assertTrue(skipped)
        f, _ = polling.volume_file(self.run, SITE, skipped[0])
        self.assertEqual(f, self.run / SITE / skipped[0], "still served by its own (archive) name")


if __name__ == "__main__":
    unittest.main()

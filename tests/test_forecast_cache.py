"""HRRR / ERA5 forecast-hour cache: at most KEEP_HOURS hours stay in memory."""
import datetime as dt
import threading
import unittest
from unittest.mock import patch

from arhtmodelviewer import era5, hrrr


def world(cls):
    w = cls.__new__(cls)
    w._hours, w._hsurf, w._hlock = {}, {}, threading.Lock()
    w.start_fh, w.fh_last, w.progress = 0, 30, None
    w.cycle, w.area = dt.datetime(2024, 5, 6, 12), None
    return w


class ForecastCacheTests(unittest.TestCase):
    def check(self, cls, module):
        w = world(cls)
        with patch.object(module, "fetch_hour", side_effect=lambda *a: {"sfc": object()}):
            for fh in range(25):                  # the run marching forward
                w._hsurf[fh] = object()
                w._hour(fh)
            self.assertEqual(sorted(w._hours), [20, 21, 22, 23, 24])
            self.assertEqual(sorted(w._hsurf), [20, 21, 22, 23, 24], "stacks go with their hours")
            first = w._hours[24]
            self.assertIs(w._hour(24), first, "a held hour is not fetched again")
            w._hour(10)                           # a preview far back: kept, the hour farthest from it goes
            self.assertEqual(sorted(w._hours), [10, 20, 21, 22, 23])
            w._hour(25, keep=False)               # prefetch does not enter the cache
            self.assertNotIn(25, w._hours)

    def test_hrrr_keeps_five_hours(self):
        self.check(hrrr.HrrrWorld, hrrr)

    def test_era5_keeps_five_hours(self):
        self.check(era5.Era5World, era5)

    def test_ties_drop_the_earlier_hour(self):
        w = world(hrrr.HrrrWorld)
        with patch.object(hrrr, "fetch_hour", side_effect=lambda *a: {}):
            for fh in (0, 1, 2, 4, 5, 3):
                w._hour(fh)
        self.assertEqual(sorted(w._hours), [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()

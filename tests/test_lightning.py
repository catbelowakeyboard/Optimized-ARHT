import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from arhtmodelviewer import geo, lightning as L


def field(n=61, dx=1000.0, rate=0.5):
    """One patch's flash fields (storm_fields): one charging column in the middle, ``rate`` flashes/s."""
    F = np.zeros((n, n)); F[n // 2, n // 2] = rate
    return {"F": F, "land": np.ones((n, n)), "anvil": np.zeros((n, n)), "x0": 0.0, "y0": 0.0, "dx": dx}


class LightningTests(unittest.TestCase):
    def test_strikes_of_the_last_hour_with_placefilenation_icons_by_age(self):
        log = L.LightningLog(seed=4)
        with patch.object(L, "storm_fields", lambda sim: [field()]):
            for t in range(0, 4800, 60):
                log.step(None, float(t))
        self.assertGreater(len(log.t), 100)
        self.assertGreaterEqual(log.t.min(), 4740.0 - L.KEEP - 1.0)       # the last hour only
        text = log.placefile(geo.Lambert(35.2, -97.6), 4740.0)
        self.assertIn("IconFile: 1,30,30,15,15,http://placefilenation.com/Placefiles/images/strikes.png", text)
        icons = re.findall(r"^Icon: [-\d.]+,[-\d.]+,0,1,(\d+),Strike within last (\d+) min$", text, re.M)
        self.assertEqual(len(icons), len(log.t))
        self.assertEqual({(i, m) for i, m in icons}, {("12", "20"), ("23", "40"), ("34", "60")})
        self.assertEqual([i for i, _ in icons], sorted((i for i, _ in icons), key=lambda i: -int(i)))   # newest on top

    def test_a_rolled_back_run_starts_again_and_no_run_gives_an_empty_file(self):
        log = L.LightningLog()
        with patch.object(L, "storm_fields", lambda sim: [field(rate=4.0)]):
            log.step(None, 600.0); log.step(None, 660.0)
            self.assertTrue(len(log.t))
            log.step(None, 60.0)
        self.assertTrue((log.t <= 60.0).all())
        self.assertNotIn("Icon:", L.empty_placefile())

    def test_strikes_come_down_in_the_precipitation_shaft_not_the_updraft_and_some_under_the_anvil(self):
        n, dx = 121, 1000.0
        f = field(n, dx)
        j, i = np.mgrid[:n, :n]
        r = np.hypot(i - n // 2, j - n // 2)
        f["land"] = np.where(r < 3, 0.0, np.exp(-((i - n // 2 - 5) ** 2 + (j - n // 2) ** 2) / 18.0))   # hole; shaft 5 km east
        f["anvil"] = np.where((i - n // 2 > 15) & (i - n // 2 < 45) & (abs(j - n // 2) < 8), 1.0, 0.0)  # downshear
        x, y = L.land_strikes(np.random.default_rng(3), f, 4000)
        d = np.hypot(x / dx - (n // 2 + 0.5), y / dx - (n // 2 + 0.5))
        self.assertFalse((d < 2.5).any(), "none in the updraft's lightning hole")
        east = x / dx - (n // 2 + 0.5)
        core = (d < 12).mean()
        self.assertGreater(core, 0.8, "most land in the shaft near the storm")
        self.assertLess(core, 0.95, "a share runs out under the anvil")
        far = east > 15
        self.assertAlmostEqual(far.mean(), L.ANVIL_SHARE, delta=0.03)
        self.assertTrue((abs(y[far] / dx - (n // 2 + 0.5)) < 8.5).all(), "the anvil strikes stay under the anvil")

    def test_a_column_with_no_shaft_in_reach_strikes_under_itself(self):
        f = field()
        f["land"][:] = 0.0
        x, y = L.land_strikes(np.random.default_rng(1), f, 50)
        x, y = x[np.abs(x - 30500.0) < 1000.0], y[np.abs(x - 30500.0) < 1000.0]
        self.assertGreater(len(x), 30)
        self.assertTrue((np.abs(y - 30500.0) < 1000.0).all())


class FlashFieldTests(unittest.TestCase):
    def test_the_shaft_is_low_level_precipitation_less_under_a_strong_updraft(self):
        import cupy as cp
        nz, ny, nx = 30, 20, 20
        zw = np.linspace(0.0, 15000.0, nz + 1).astype(np.float32)
        zh = 0.5 * (zw[1:] + zw[:-1])
        thb = (300.0 + 0.004 * zh).astype(np.float32)
        p = (1e5 * np.exp(-zh / 8000.0)).astype(np.float32)
        z3 = lambda v: cp.asarray(np.broadcast_to(np.asarray(v, np.float32)[:, None, None], (nz, ny, nx)).copy())
        zeros = lambda: cp.zeros((nz, ny, nx), cp.float32)
        st = SimpleNamespace(thb=None, thp=zeros(), p=z3(p), w=cp.zeros((nz + 1, ny, nx), cp.float32), qg=zeros(),
                             qr=zeros(), qi=zeros(), qs=zeros())
        st.w[:, 10, 5] = 30.0                         # the updraft
        st.qg[:, 10, 5] = 4e-3                        # graupel all the way up it: the charging column
        st.qr[:5, 10, 12] = 5e-3                      # a rain shaft 7 km east
        st.qr[:5, 10, 5] = 5e-3                       # rain under the updraft too, but the updraft holds it up
        st.qi[25:, 2, 15] = 1e-3                      # anvil ice aloft, nothing under it
        env = SimpleNamespace(z_h=zh, z_w=zw, base=SimpleNamespace(thb=thb), grid=SimpleNamespace(dx=1000.0))
        patch_ = SimpleNamespace(state=st, env=env, world_x0=lambda: 0.0, world_y0=lambda: 0.0)
        f = L.flash_fields(patch_)
        F, land, anvil = (cp.asnumpy(f[k]) for k in ("F", "land", "anvil"))
        self.assertEqual(np.unravel_index(F.argmax(), F.shape), (10, 5))
        self.assertGreater(land[10, 12], 1.0)
        self.assertEqual(land[10, 5], 0.0, "no strikes into the 30 m/s updraft")
        self.assertGreater(anvil[2, 15], 0.0)
        self.assertLess(anvil[10, 12], 1e-3, "the rain shaft is no anvil")


if __name__ == "__main__":
    unittest.main()

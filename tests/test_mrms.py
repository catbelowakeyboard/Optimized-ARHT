"""The MRMS-style mosaic (arhtmodelviewer/mrms.py): the model as the radar network samples it."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer  # selects the backend before CuPy
import cupy as cp
import numpy as np

from arhtmodelviewer import geo, mrms, products
from tests.test_products import product_patch

LEVELS = np.linspace(100, 7000, 8)          # product_patch's z_h


class MrmsTests(unittest.TestCase):
    def setUp(self):
        mrms._SITES.clear()
        self.proj = geo.Lambert(35., -97.)

    def sites(self, *xy_km):
        rows = []
        for x, y in xy_km:
            lat, lon = self.proj.inv(x * 1000., y * 1000.)
            rows.append({'icao': 'KSIM', 'lat': float(lat), 'lon': float(lon), 'elev': 0., 'type': 1, 'state': '', 'name': ''})
        rows.append({'icao': 'TDWR', 'lat': 35., 'lon': -97., 'elev': 0., 'type': 3, 'state': '', 'name': ''})
        return patch.object(geo, 'radar_sites', lambda: rows)

    def run_products(self, p, f, *xy_km):
        with self.sites(*xy_km):
            return products.patch_products(p, f, proj=self.proj)

    @staticmethod
    def dbz(codes):
        return np.where(codes > 0, (codes.astype(float) - 66) / 2, np.nan)

    def test_each_column_is_seen_by_the_site_with_the_lowest_beam(self):
        p, _ = product_patch()
        with self.sites((-200, 0), (100, 0)):      # the TDWR over the patch is not in the mosaic
            g = mrms.geometry(p, self.proj)
        x = -8000. + (np.arange(16) + .5) * 1000.
        y = -6000. + (np.arange(12)[:, None] + .5) * 1000.
        np.testing.assert_allclose(cp.asnumpy(g.r), np.broadcast_to(np.hypot(x - 100000., y), (12, 16)), rtol=1e-6)
        h = cp.asnumpy(g.level(math.radians(0.5)))
        ke, e, r = 4 / 3 * 6371000.0, math.radians(0.5), np.hypot(x - 100000., y)
        np.testing.assert_allclose(h, np.sqrt(r * r + ke * ke + 2 * r * ke * np.sin(e)) - ke + mrms.TOWER, rtol=1e-5)
        self.assertTrue((h > 1300).all() and (h < 1700).all(), 'the site ~100 km away sees the patch from ~1.5 km up')

    def test_no_site_in_reach_means_no_data(self):
        p, f = product_patch()
        got = self.run_products(p, f, (900, 0))
        for name in mrms.NAMES:
            self.assertFalse(got[name].any(), name)

    def test_a_uniform_echo_reads_its_own_value(self):
        p, f = product_patch()
        f.dbz[:] = 40.0
        got = self.run_products(p, f, (60, 0))
        for name in ('mrmsbase', 'mrmsref'):
            np.testing.assert_allclose(self.dbz(got[name]), 40.0, atol=.5, err_msg=name)

    def test_the_beam_averages_power_over_its_width(self):
        # one thin 60 dBZ level at the beam's height, 20 dBZ around it: the 2.5 km-wide beam 150 km out reads less
        p, f = product_patch()
        prof = np.full(8, 20.0, 'f')
        with self.sites((150, 0)):
            lv = float(cp.asnumpy(mrms.geometry(p, self.proj).level(math.radians(0.5))).mean())
        prof[int(np.argmin(abs(LEVELS - lv)))] = 60.0
        f.dbz[:] = cp.asarray(prof)[:, None, None]
        base = self.dbz(self.run_products(p, f, (150, 0))['mrmsbase'])
        self.assertTrue((base < 57).all() and (base > 40).all(), f'smeared, not the spike: {np.nanmin(base)}..{np.nanmax(base)}')

    def test_the_cone_of_silence_hides_tops_over_a_site(self):
        # echo only at the top level (7 km): 10 km from a site even the 19.5 deg tilt passes under it
        p, f = product_patch()
        f.dbz[:] = -30.0
        f.dbz[-1] = 50.0
        got = self.run_products(p, f, (0, 0))
        self.assertFalse(got['mrmsref'].any(), 'MRMS composite misses it')
        self.assertTrue((got['cref'] > 0).all(), 'the model composite sees it')

    def test_velocity_is_plus_moving_left(self):
        p, f = product_patch()
        f.dbz[:] = 40.0
        p.state.u.fill(12.); p.env.motion = (3., -1.)          # air moving right (east) at 15 m/s
        got = self.run_products(p, f, (60, 0))
        np.testing.assert_allclose((got['mrmsvel'].astype(float) - 128) / 2, -15., atol=.5)

    def test_no_echo_no_velocity_and_weak_echo_dropped(self):
        p, f = product_patch()
        f.dbz[:] = 3.0
        got = self.run_products(p, f, (60, 0))
        for name in mrms.NAMES:
            self.assertFalse(got[name].any(), name)

    def test_far_echo_is_broadened_near_echo_stays_sharp(self):
        a = cp.zeros((41, 41)); a[20, 20] = 1.0
        near = mrms.broaden(SimpleNamespace(r=cp.full((41, 41), 20000.)), a, 1000.)
        far = mrms.broaden(SimpleNamespace(r=cp.full((41, 41), 300000.)), a, 1000.)
        self.assertGreater(float(near[20, 20]), 0.6, 'a 20 km beam is under a cell wide')
        self.assertLess(float(far[20, 20]), 0.1, '300 km out the beam is ~5 km wide')
        self.assertAlmostEqual(float(far.sum()), 1.0, places=3)

    @unittest.skipIf(__import__('arhtmodelviewer.backend', fromlist=['x']).is_cpu(), 'the fused kernel is GPU-only')
    def test_the_gpu_kernel_matches_the_array_version(self):
        from arhtmodelviewer import backend
        p, f = product_patch()
        rng = np.random.default_rng(5)
        f.dbz[:] = cp.asarray(rng.uniform(-20, 65, f.dbz.shape).astype('f'))
        with self.sites((140, 30), (-90, -200)):
            g = mrms.geometry(p, self.proj)
        zh = cp.asarray(LEVELS)
        got = mrms.sample(g, zh, f.dbz, p.state.u, 3.0)
        with patch.object(backend, 'is_cpu', lambda: True):
            want = mrms.sample(g, zh, f.dbz, p.state.u, 3.0)
        for name, a, b in zip(('zb', 'ub', 'zc'), got, want):
            np.testing.assert_allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=2e-5, atol=1e-6, err_msg=name)

    def test_fine_cells_show_the_001_degree_grid(self):
        p, _ = product_patch()
        p.env.grid.dx = 250.
        p.rect = SimpleNamespace(nx=40, ny=40)
        p.world_x0 = p.world_y0 = lambda: 0.
        with self.sites((60, 0)):
            pick = cp.asnumpy(mrms.geometry(p, self.proj).pick)
        self.assertLess(len(np.unique(pick)), 40 * 40 / 8, '~1 km blocks over 250 m cells')
        self.assertTrue(((pick >= 0) & (pick < 1600)).all())


if __name__ == '__main__':
    unittest.main()

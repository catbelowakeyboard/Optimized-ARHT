import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer
import cupy as cp
import numpy as np
from arhtmodelviewer import radar as rd
from arhtmodelviewer.sim import Simulation


def sweep(kind='both', alias=False, radar_kind='wsr88d', far=False):
    r = rd.Radar('KTLX', 35.3, -97.3, alias=alias, kind=radar_kind)
    cut = rd.Cut(.5, kind, 1.0, nyquist=28.0, super_res=True, n_ref=12, n_dop=8, n_far=16, radials=4)
    rng = np.random.default_rng(41)
    shape = (4, 16 if far else 12)
    data = {m: cp.asarray(rng.uniform(lo, hi, shape).astype('f'))
            for m, lo, hi in [('REF', -40, 90), ('VEL', -180, 180), ('SW', 0, 90),
                              ('ZDR', -5, 10), ('RHO', .2, 1.1), ('PHI', 0, 360)]}
    data.update(_has=cp.asarray(rng.random(shape)>.1), _contam=cp.asarray(rng.random(shape)>.8),
                _rf=cp.asarray(rng.random(shape)>.7), _ngate=12)
    sim = Simulation.__new__(Simulation)
    sim.proj = SimpleNamespace(convergence=lambda lon: 2.7)
    sim.diag = {'rm': (11.3, -4.2)}
    sim.env = SimpleNamespace(storm_motion=(11.3, -4.2))   # the storm-relative motion, on the grid
    return sim, r, cut, data


class RadarOutputTests(unittest.TestCase):
    def test_scan_offsets_are_cached_without_changing_times(self):
        sim = Simulation.__new__(Simulation)
        for vcp, kind in ((212, 'wsr88d'), (215, 'cband'), (212, 'tdwr')):
            r = rd.Radar('TEST', 35, -97, vcp=vcp, kind=kind)
            acc, want = 0.0, []
            for cut in r.cuts:
                want.append(acc); acc += cut.seconds
            got = sim._cut_offsets(r)
            self.assertEqual(tuple(got), tuple(want))
            self.assertIs(got, sim._cut_offsets(r), 'do not rebuild the same scan schedule every timestep')
            self.assertEqual(r.volume_seconds, sum(c.seconds for c in r.cuts))

    def test_display_reuses_export_codes_with_identical_bytes_and_metadata(self):
        for kind, alias, radar_kind, far in itertools.product(
                ('surv', 'dop', 'both'), (False, True), ('wsr88d', 'tdwr', 'cband'), (False, True)):
            with self.subTest(kind=kind, alias=alias, radar=radar_kind, far=far):
                sim, r, cut, data = sweep(kind, alias, radar_kind, far)
                sim._store_display(r, cut, data, 12345)
                want = dict(r.latest)
                r.latest = {}
                enc = rd.encode(r, cut, data)
                with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
                    sim._store_display(r, cut, data, 12345, encoded=enc)
                self.assertEqual(want.keys(), r.latest.keys())
                for moment, (meta, arr) in want.items():
                    self.assertEqual(r.latest[moment][0], meta)
                    np.testing.assert_array_equal(r.latest[moment][1], arr, err_msg=moment)
                expected_transfers = int(kind in ('dop', 'both')) + int(far and kind in ('surv', 'both'))
                self.assertEqual(transfer.call_count, expected_transfers)



class ClutterNoiseTests(unittest.TestCase):
    def test_a_legacy_radar_displays_its_1_km_reflectivity_gates(self):
        # Atmos-WRF 1.2's legacy WSR-88D path, fitted into OARHT's export-reusing display (merge 2026-11-07)
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                sim, r, cut, data = sweep('surv', radar_kind='legacy')
                sim._store_display(r, cut, data, 12345, encoded=rd.encode(r, cut, data) if encoded else None)
                has = data['_has'] & (data['REF'] >= r.floor_dbz)
                has = has | (data['_has'] & data['_contam'])
                ref, rh = rd.legacy_ref(data['REF'][:, :12], has[:, :12])
                want = cp.asnumpy(cp.where(rh, cp.clip(cp.rint(ref * 2 + 66), 2, 255), 0).astype(cp.uint8))
                meta, arr = r.latest['REF']
                np.testing.assert_array_equal(arr, want)
                self.assertEqual((meta['ngate'], meta['first'], meta['gate']),
                                 (want.shape[1], rd.LEGACY_REF_FIRST, cut.gate * rd.LEGACY_REF_GATES))

    def test_fused_noise_kernels_match_the_separate_operations_bit_for_bit(self):
        # as in a run: gpuwm's compiler hook is installed (it makes CuPy drop ElementwiseKernel options)
        import gpuwm.cuda_subnormals
        gpuwm.cuda_subnormals.install()
        sk = cp.asarray(np.linspace(0.1, 72, 97), dtype=cp.float32)[None, :]
        az = cp.asarray(np.radians((np.arange(64) + .5) * 360 / 64), dtype=cp.float32)[:, None]
        x, y = sk * cp.sin(az), sk * cp.cos(az)
        gi, gj = cp.arange(64)[:, None], cp.arange(97)[None, :]

        def outputs():
            out = []
            for seed in (0, 731, 2**31 - 1, 2**31 + 500):
                out += [rd._hash01(gi + 0 * gj, gj + 0 * gi, seed, cp),
                        rd._hash01(cp.floor(x / 0.25), cp.floor(y / 0.25), seed, cp),
                        rd._fbm(x, y, seed, 3, cp), rd._fbm(-x / 2.2 - 50.3, y / 2.2, seed + 7, 2, cp)]
            return out
        fused = outputs()
        with patch.object(rd, '_fused', return_value=False):
            plain = outputs()
        for f, p in zip(fused, plain):
            self.assertEqual(f.dtype, p.dtype)
            self.assertTrue(bool(cp.array_equal(f, p)))



def clear_air_outside_float64(acc, radar, cut, proj, az0_deg, wind):
    """_clear_air_outside before range pruning and float32 (every gate, float64): the reference."""
    import math
    z0 = rd.clear_air_z0(radar)
    nrad, ngate = acc.shape[:2]
    out = ~(acc[..., 0] > 0)
    zw, ug, vg = (np.asarray(a, dtype=np.float64) for a in wind)
    R = cut.first + np.arange(ngate) * cut.gate
    conv = math.radians(float(proj.convergence(radar.lon)))
    azg = cp.asarray(np.radians(az0_deg + (np.arange(nrad) + 0.5) * 360.0 / nrad) - conv)[:, None]
    sa, ca = cp.sin(azg), cp.cos(azg)
    for off in rd.SUB_OFFSETS:
        el = math.radians(cut.elev + off * radar.beamwidth)
        h = np.sqrt(R * R + rd.KE_RE ** 2 + 2.0 * R * rd.KE_RE * math.sin(el)) - rd.KE_RE + radar.tower_m
        s = rd.KE_RE * np.arcsin(np.clip(R * math.cos(el) / (rd.KE_RE + h), -1.0, 1.0))
        ce = np.cos(el + s / rd.KE_RE)
        hc, sc = cp.asarray(h)[None, :], cp.asarray(s)[None, :]
        Za = rd.clear_air_z(z0, rd.CLEAR_AIR_TOP, hc, radar.x + sc * sa, radar.y + sc * ca, cp) * out
        va = cp.asarray(np.interp(h, zw, ug) * ce)[None, :] * sa + cp.asarray(np.interp(h, zw, vg) * ce)[None, :] * ca
        wa = (math.exp(-rd.TWO_WAY * off * off) * Za).astype(cp.float32)
        acc[..., 8] += wa
        acc[..., 9] += wa * va


class ClearAirTests(unittest.TestCase):
    def test_pruned_float32_clear_air_matches_the_full_float64_layer(self):
        proj = SimpleNamespace(convergence=lambda lon: 0.5)
        wind = (np.array([0., 1500., 4000., 1e4]), np.array([3., 12., 18., 25.]), np.array([8., 10., -2., 5.]))
        rng = np.random.default_rng(4)
        for kind, elev in (('wsr88d', 0.5), ('wsr88d', -0.3), ('wsr88d', 19.5), ('tdwr', 0.1)):
            r = rd.Radar('KTLX', 35.3, -97.3, kind=kind)
            cut = rd.Cut(elev, 'both', 1.0, nyquist=28.0, super_res=True)
            acc0 = cp.asarray(rng.uniform(0, 1, (360, 1832, 10)).astype(np.float32))
            acc0[..., 0] = cp.asarray((rng.random((360, 1832)) < 0.3) * rng.uniform(.1, 1, (360, 1832))).astype(cp.float32)
            acc0[..., 8:] = 0.0
            ref, got = acc0.copy(), acc0.copy()
            clear_air_outside_float64(ref, r, cut, proj, 0.0, wind)
            rd._clear_air_outside(got, r, cut, proj, 0.0, wind)
            with self.subTest(kind=kind, elev=elev):
                # channels 0-7 untouched, and gates without clear air left exactly as they were
                self.assertTrue(bool(cp.array_equal(got[..., :8], acc0[..., :8])))
                self.assertTrue(bool(cp.array_equal(got[..., 8] == 0, ref[..., 8] == 0)))
                w, wr = got[..., 8], ref[..., 8]
                m = wr > 0
                if bool(m.any()):
                    self.assertLess(float(cp.abs(10 * cp.log10(w[m] / wr[m])).max()), 1e-3)   # dB
                    self.assertLess(float(cp.abs(got[..., 9] - ref[..., 9]).max()), 1e-4 * float(cp.abs(ref[..., 9]).max()) + 1e-12)




class CompressionWorkerTests(unittest.TestCase):
    def test_level2_workers_follow_the_usable_cpus_and_stay_small_on_the_cpu_backend(self):
        from arhtmodelviewer import backend, level2
        cases = [(False, 32, 12), (False, 8, 6), (False, 3, 2), (True, 8, 2), (True, 32, 2)]
        for cpu, usable, want in cases:
            with patch.object(backend, 'is_cpu', return_value=cpu),                     patch('arhtmodelviewer.cpu.usable_cpus', return_value=usable):
                self.assertEqual(level2._compression_workers(), want, (cpu, usable))


if __name__ == '__main__':
    unittest.main()


class ThreeBodySpikeTests(unittest.TestCase):
    def _cut(self, data_dbz, elev=3.0, wavelength=0.1071):
        cut = rd.Cut(elev, "both", 20.0, 28.0, True, first=2000.0, gate=250.0, n_ref=400, wavelength=wavelength)
        dbz = cp.asarray(data_dbz, dtype=cp.float32)
        data = {"REF": dbz, "_has": dbz > -50.0, "VEL": cp.full(dbz.shape, 10.0, cp.float32),
                "SW": cp.full(dbz.shape, 2.0, cp.float32), "ZDR": cp.full(dbz.shape, 0.5, cp.float32),
                "RHO": cp.full(dbz.shape, 0.99, cp.float32)}
        rd.add_three_body_spike(cut, data)
        return data

    def test_a_hail_core_throws_a_weak_high_zdr_low_cc_spike_downrange_only(self):
        ray = np.full(400, -99.0)
        ray[200:208] = 68.0                           # a hail core ~52 km out
        data = self._cut(np.stack([ray, np.full(400, -99.0)]))
        ref, has = data["REF"].get(), data["_has"].get()
        self.assertFalse(has[0, :200].any())          # nothing in front of the core
        self.assertTrue(has[0, 208:230].all())        # a spike behind it
        self.assertTrue(5.0 < ref[0, 208] < 30.0)
        self.assertLess(ref[0, 228], ref[0, 208])     # fading outward
        self.assertGreater(float(data["ZDR"][0, 210]), 3.0)
        self.assertLess(float(data["RHO"][0, 210]), 0.6)
        self.assertLess(float(data["VEL"][0, 210]), 0.0)
        self.assertFalse(has[1].any())                # an empty ray stays empty

    def test_cores_under_the_threshold_and_x_band_throw_none(self):
        ray = np.full(400, -99.0)
        ray[200:208] = 52.0
        self.assertFalse(self._cut(ray[None, :])["_has"][0, 208:].any())
        ray[200:208] = 68.0
        self.assertFalse(self._cut(ray[None, :], wavelength=0.032)["_has"][0, 208:].any())

    def test_the_spike_grows_with_its_core_so_a_cores_flanks_throw_short_weak_ones(self):
        rays = np.full((2, 400), -99.0)
        rays[0, 200:208] = rd.TBSS_MIN['S'] + 1.0     # a ray through the core's flank
        rays[1, 200:208] = rd.TBSS_MIN['S'] + 8.0     # one through its middle
        data = self._cut(rays)
        ref, has = data["REF"].get(), data["_has"].get()
        self.assertGreater(ref[1, 208] - ref[0, 208], 10.0)
        r_km = (2000.0 + np.arange(400) * 250.0) / 1000.0
        seen = ref >= rd.SENS_50KM + 20.0 * np.log10(r_km / 50.0) + rd.SNR_THRESHOLD
        self.assertGreater((seen[1] & has[1])[208:].sum(), 3 * (seen[0] & has[0])[208:].sum())

    def test_the_spikes_velocity_is_the_cores_less_the_hails_fall_speed(self):
        ray = np.full(400, -99.0)
        ray[200:208] = 68.0
        out = self._cut(ray[None, :])                 # the core moving away at 10 m/s
        fall = rd.TBSS_FALL[0] + rd.TBSS_FALL[1] * (68.0 - rd.TBSS_MIN['S'])
        self.assertAlmostEqual(float(out["VEL"][0, 215]), 10.0 - fall, delta=0.5)

    def test_a_core_that_samples_at_60_dbz_throws_a_spike_seen_past_the_storm(self):
        ray = np.full(400, -99.0)
        ray[200:208] = 60.0                           # the run's hail cores read 57-62 dBZ (graupel_echo, the beam)
        data = self._cut(ray[None, :])
        ref, has = data["REF"].get(), data["_has"].get()
        r_km = (2000.0 + np.arange(400) * 250.0) / 1000.0
        seen = (ref >= rd.SENS_50KM + 20.0 * np.log10(r_km / 50.0) + rd.SNR_THRESHOLD) & has
        self.assertGreaterEqual(seen[0, 208:].sum() * 0.25, 3.0, 'at least 3 km of it shows')

    def test_rain_beyond_the_core_swamps_the_spike(self):
        ray = np.full(400, -99.0)
        ray[200:208] = 68.0
        ray[208:240] = 45.0
        data = self._cut(ray[None, :])
        self.assertAlmostEqual(float(data["REF"][0, 212]), 45.0, delta=0.2)
        self.assertAlmostEqual(float(data["ZDR"][0, 212]), 0.5, delta=0.1)


class SharpenEchoTests(unittest.TestCase):
    def _edge(self, dx):
        """A 60 -> 0 dBZ edge spread over ~4 cells, as a 1 km model holds one; sharpened on a grid of dx."""
        x = np.arange(40, dtype=np.float32)
        dbz = 30.0 - 30.0 * np.tanh((x - 20.0) / 2.5)
        dbz[30:] = -40.0                              # no echo past the edge's foot
        zh = cp.asarray(np.broadcast_to(10.0 ** (0.1 * dbz), (2, 6, 40)).copy(), cp.float32)
        f = SimpleNamespace(dx=dx, nz=2, zh=zh, zv=zh / 1.12, rz=0.99 * zh / 1.06)
        rd.sharpen_echo(f)
        return dbz, 10.0 * np.log10(np.maximum(f.zh[0, 3].get(), 1e-3)), f.zh[0, 3].get()

    def test_a_coarse_grids_edges_come_out_steeper_with_no_new_extremes_or_echo(self):
        before, after, zh = self._edge(1000.0)
        step = lambda d: float(-np.diff(d[:30]).min())           # the edge's steepest step, dB per cell
        self.assertGreater(step(after), step(before) + 2.5)
        self.assertLessEqual(after.max(), before.max() + 1e-3)
        self.assertGreaterEqual(after[:30].min(), before[:30].min() - 1e-3)
        self.assertFalse((zh[30:] > 1e-3).any())

    def test_fine_grids_are_sharpened_less(self):
        step = lambda d: float(-np.diff(d[:30]).min())
        self.assertGreater(step(self._edge(1000.0)[1]), step(self._edge(250.0)[1]) + 2.0)

"""Fast diffusion (arhtmodelviewer/fastdiff.py): w's horizontal Smagorinsky stress in two passes."""
import copy
import shutil
import unittest

import arhtmodelviewer  # selects the backend before CuPy
import numpy as np

from arhtmodelviewer import backend, fastdiff, sim as S


class FastDiffusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = copy.deepcopy(S.DEFAULT_SETTINGS)
        s.update(seed=731, grid="3km", grid_motion="none", radars=[], storms=[{"x": 0.0, "y": 0.0}],
                 domain={"mode": "fixed", "size_km": 120.0, "max_km": 0.0})
        cls.sim = S.Simulation(s)
        cls.sim.build()
        for _ in range(40):                                # real winds and a growing storm
            cls.sim.engine.step()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.sim.run_dir, ignore_errors=True)
        fastdiff.enable(True)

    def tendency(self, on, km, base, time_t):
        import cupy as cp
        from gpuwm.core import dycore as D
        p = self.sim.engine.patches[0]
        fastdiff.enable(on)
        tend = cp.asarray(base)
        D.launch_wrf_smag2d_hd(p.state, p.cfg, p.state.w, km, tend, stagger="z", time_t=time_t)
        return cp.asnumpy(tend)

    def test_the_two_passes_match_gpuwm_to_rounding(self):
        import cupy as cp
        st = self.sim.engine.patches[0].state
        nz, ny, nx = st.thp.shape
        rng = np.random.default_rng(3)
        km = cp.asarray(rng.uniform(0, 3000, (nz, ny, nx)).astype(np.float32))
        base = np.zeros((nz + 1, ny, nx), np.float32)
        for time_t in (False, True):
            stock, fast = self.tendency(False, km, base, time_t), self.tendency(True, km, base, time_t)
            scale = float(np.abs(stock).max())
            self.assertGreater(scale, 0.0, "the test field mixes something")
            self.assertLess(float(np.abs(fast.astype(np.float64) - stock).max()), 1e-5 * scale,
                            f"time_t={time_t}: more than rounding apart")
            self.assertTrue((fast[0] == 0).all() and (fast[-1] == 0).all(), "the w surface and top stay untouched")

    def uv(self, on, km, deformation, time_t, stagger):
        import cupy as cp
        from gpuwm.core import dycore as D
        p = self.sim.engine.patches[0]
        fastdiff.enable(on)
        f = p.state.u if stagger == "x" else p.state.v
        tend = cp.zeros(f.shape, cp.float32)
        D.launch_wrf_smag2d_hd(p.state, p.cfg, f, km, tend, stagger=stagger, time_t=time_t, deformation=deformation)
        return cp.asnumpy(tend)

    def test_u_and_v_match_gpuwm_to_rounding(self):
        import cupy as cp
        self.assertTrue(fastdiff._module() is not None and fastdiff._UV, "gpuwm's default diffusion build: u / v on")
        st = self.sim.engine.patches[0].state
        nz, ny, nx = st.thp.shape
        rng = np.random.default_rng(11)
        km = cp.asarray(rng.uniform(0, 3000, (nz, ny, nx)).astype(np.float32))
        defo = tuple(cp.asarray(rng.normal(0, 2e-3, (nz, ny, nx)).astype(np.float32)) for _ in range(3))
        for time_t in (False, True):
            for stagger in ("x", "y"):
                stock = self.uv(False, km, defo, time_t, stagger)
                fast = self.uv(True, km, defo, time_t, stagger)
                scale = float(np.abs(stock).max())
                self.assertGreater(scale, 0.0)
                self.assertLess(float(np.abs(fast.astype(np.float64) - stock).max()), 1e-5 * scale,
                                f"{stagger} time_t={time_t}: more than rounding apart")

    @unittest.skipUnless(backend.is_cpu(), "on CUDA gpuwm contracts FMAs, differently in the two kernels")
    def test_on_the_cpu_the_passes_are_bit_identical(self):
        import cupy as cp
        st = self.sim.engine.patches[0].state
        nz, ny, nx = st.thp.shape
        rng = np.random.default_rng(13)
        km = cp.asarray(rng.uniform(0, 3000, (nz, ny, nx)).astype(np.float32))
        defo = tuple(cp.asarray(rng.normal(0, 2e-3, (nz, ny, nx)).astype(np.float32)) for _ in range(3))
        base = np.zeros((nz + 1, ny, nx), np.float32)
        for time_t in (False, True):
            np.testing.assert_array_equal(self.tendency(True, km, base, time_t),
                                          self.tendency(False, km, base, time_t), f"w time_t={time_t}")
            for stagger in ("x", "y"):
                np.testing.assert_array_equal(self.uv(True, km, defo, time_t, stagger),
                                              self.uv(False, km, defo, time_t, stagger), f"{stagger} time_t={time_t}")

    def test_v_takes_u_factors_only_for_the_same_k(self):
        import cupy as cp
        st = self.sim.engine.patches[0].state
        nz, ny, nx = st.thp.shape
        rng = np.random.default_rng(12)
        km1, km2 = (cp.asarray(rng.uniform(0, 3000, (nz, ny, nx)).astype(np.float32)) for _ in range(2))
        defo = tuple(cp.asarray(rng.normal(0, 2e-3, (nz, ny, nx)).astype(np.float32)) for _ in range(3))
        alone = self.uv(True, km2, defo, True, "y")
        self.uv(True, km1, defo, True, "x")                       # u's factors are for km1
        after_u = self.uv(True, km2, defo, True, "y")              # v with another K must not take them
        np.testing.assert_array_equal(after_u, alone)
        self.uv(True, km2, defo, True, "x")
        np.testing.assert_array_equal(self.uv(True, km2, defo, True, "y"), alone, "with u's K: the same result")

    def test_the_switch_routes_only_w_and_switches_back(self):
        from gpuwm.core import dycore as D
        fastdiff.enable(False)
        stock = D.launch_wrf_smag2d_hd
        self.assertFalse(fastdiff.enabled())
        fastdiff.enable(True)
        self.assertTrue(fastdiff.enabled())
        fastdiff.enable(False)
        self.assertIs(D.launch_wrf_smag2d_hd, stock)

    def test_the_setting_reaches_the_engine(self):
        from arhtmodelviewer.engine import Engine, EngineOptions
        for on in (False, True):
            Engine(self.sim.env, EngineOptions(fast_diffusion=on))
            self.assertIs(fastdiff.enabled(), on)


if __name__ == "__main__":
    unittest.main()

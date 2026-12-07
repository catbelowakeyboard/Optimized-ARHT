import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer
import cupy as cp
import numpy as np

from arhtmodelviewer.engine import Engine


class CFLTests(unittest.TestCase):
    def test_cfl_keeps_original_reductions_with_one_host_transfer_per_patch(self):
        eng = Engine.__new__(Engine)
        eng.env = SimpleNamespace(grid=SimpleNamespace(dx=1000.0))
        eng.dt = 6.0
        eng._rdz_face = cp.asarray(np.array([0, .02, .01, 0], 'f'))[:, None, None]
        rng = np.random.default_rng(193)
        def model_patch(dx):
            st = SimpleNamespace(**{name: cp.asarray(rng.normal(size=(4, 7, 9)).astype('f') * 40)
                                    for name in ('u', 'v', 'w')})
            return SimpleNamespace(state=st, env=SimpleNamespace(grid=SimpleNamespace(dx=dx)))
        eng.patches = [model_patch(1000)]
        nests = [model_patch(500)]
        eng.nest_patches = lambda: nests
        ch = cv = 0.0
        for p in eng.patches + nests:
            st = p.state
            umax, vmax = float(cp.abs(st.u).max()), float(cp.abs(st.v).max())
            wv = float((cp.abs(st.w) * eng._rdz_face).max())
            ch = max(ch, max(umax, vmax) * eng.dt / 1000)
            cv = max(cv, wv * eng.dt * p.env.grid.dx / 1000)
        with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            self.assertEqual(eng._cfl(), (ch, cv))
        self.assertEqual(transfer.call_count, 2, 'batch the three scalar results for each patch')



class DeferredHealthTests(unittest.TestCase):
    """Engine.step reads gpuwm's scheme health words once, after the step's work and before the clock."""

    def engine(self, defer=True):
        from arhtmodelviewer.engine import EngineOptions
        eng = Engine.__new__(Engine)
        eng.opt = EngineOptions(defer_health=defer)
        eng.finished = 0
        eng._finish_step = lambda: setattr(eng, 'finished', eng.finished + 1)
        return eng

    @staticmethod
    def site(flag, reads=None):
        from gpuwm.core import health_ledger

        def describe(flags):
            raise FloatingPointError(f'microphysics flagged {flags:#x}')

        def work():
            got = health_ledger.read_status(cp.asarray([flag], dtype=cp.uint32), site='microphysics', describe=describe)
            if reads is not None:
                reads.append(got)
            if got:                       # as gpuwm's sites do with an immediate read
                describe(got)
        return work

    def test_a_flagged_step_raises_the_schemes_error_before_the_clock_advances(self):
        eng, reads = self.engine(), []
        eng._advance = self.site(4, reads)
        with self.assertRaisesRegex(FloatingPointError, 'flagged 0x4'):
            eng.step()
        self.assertEqual(reads, [0], 'the read was deferred, not taken inside the step')
        self.assertEqual(eng.finished, 0)

    def test_healthy_steps_reuse_one_ledger_and_finish(self):
        eng = self.engine()
        eng._advance = self.site(0)
        eng.step(); eng.step()
        self.assertEqual(eng.finished, 2)
        self.assertEqual(eng._ledger.drains, 2)

    def test_a_step_that_fails_otherwise_leaves_no_flag_for_the_next(self):
        eng = self.engine()
        flagged = self.site(2)

        def broken():
            flagged()
            raise RuntimeError('out of memory')
        eng._advance = broken
        with self.assertRaises(RuntimeError):
            eng.step()
        eng._advance = self.site(0)
        eng.step()
        self.assertEqual(eng.finished, 1)

    def test_turning_deferral_off_keeps_the_immediate_read(self):
        eng = self.engine(defer=False)
        eng._advance = self.site(8)
        with self.assertRaisesRegex(FloatingPointError, 'flagged 0x8'):
            eng.step()
        self.assertIsNone(getattr(eng, '_ledger', None))


class ReferenceStreamTests(unittest.TestCase):
    """The reference column's step on its own stream (Engine._reference_aside / _launch_reference)."""

    def engine(self):
        from arhtmodelviewer.engine import EngineOptions
        eng = Engine.__new__(Engine)
        eng.opt = EngineOptions(follow_environment=True, drift_correction=False)
        eng._ref, eng.dt, eng.nstep = object(), 6.0, 0
        eng._ref_stream = eng._ref_ledger = eng._ref_done = eng._ref_prev = None
        eng._ref_settled = 0
        return eng

    def aside(self, eng, refresh=False, ledger=True):
        from gpuwm.core import health_ledger
        if not ledger:
            return eng._reference_aside(refresh)
        with health_ledger.deferring(health_ledger.HealthLedger()):
            return eng._reference_aside(refresh)

    def test_only_settled_steps_go_aside(self):
        from arhtmodelviewer.engine import REF_STREAM_SETTLE
        eng = self.engine()
        got = []
        for n in range(REF_STREAM_SETTLE + 2):
            eng.nstep = n
            got.append(self.aside(eng) is not None)
        self.assertEqual(got, [False] * REF_STREAM_SETTLE + [True, True])
        cases = {
            'new time step': lambda e: setattr(e, 'dt', 5.0),
            'rollback': lambda e: setattr(e, 'nstep', 1),
            'new column': lambda e: setattr(e, '_ref', object()),
        }
        for why, change in cases.items():
            eng = self.engine()
            for n in range(REF_STREAM_SETTLE + 1):
                eng.nstep = n
                self.aside(eng)
            eng.nstep += 1
            change(eng)
            self.assertIsNone(self.aside(eng), why)
        eng = self.engine()
        for n in range(REF_STREAM_SETTLE + 1):
            eng.nstep = n
            self.aside(eng)
        eng.nstep += 1
        self.assertIsNone(self.aside(eng, refresh=True), 'radiation refresh')
        eng.nstep += 1
        self.assertIsNone(self.aside(eng, ledger=False), 'no deferred ledger')

    def test_the_columns_health_flags_reach_its_own_ledger(self):
        from gpuwm.core import health_ledger

        def flagged(st, cfg):
            def describe(flags):
                raise FloatingPointError(f'reference flagged {flags:#x}')
            health_ledger.read_status(cp.asarray([4], dtype=cp.uint32), site='microphysics', describe=describe)
        eng = self.engine()
        eng._ref_cfg = None
        step_ledger = health_ledger.HealthLedger()
        with patch('gpuwm.core.dycore.step', flagged), patch('arhtmodelviewer.engine._clamp_vapour', lambda st: None):
            with health_ledger.deferring(step_ledger):
                eng._launch_reference(cp.cuda.get_current_stream().record())
            eng._join_reference()
        step_ledger.drain()                        # nothing ORed into the patches' ledger from the other stream
        with self.assertRaisesRegex(FloatingPointError, 'reference flagged 0x4'):
            eng._ref_ledger.drain()

    def test_a_run_with_the_column_aside_matches_the_inline_one_to_the_bit(self):
        import copy
        import shutil
        from arhtmodelviewer import engine as E, sim as S

        def run(settle):
            s = copy.deepcopy(S.DEFAULT_SETTINGS)
            s.update(seed=731, grid='3km', grid_motion='none', radars=[], storms=[{'x': 0.0, 'y': 0.0}],
                     domain={'mode': 'fixed', 'size_km': 120.0, 'max_km': 0.0})
            with patch.object(E, 'REF_STREAM_SETTLE', settle):
                sim = S.Simulation(s)
                try:
                    sim.build()
                    eng = sim.engine
                    for _ in range(30):
                        eng.step()
                    self.assertTrue(eng.opt.follow_environment, 'the default suite runs a reference column')
                    aside = eng._ref_stream is not None
                    out = {f'ref.{n}': cp.asnumpy(x) for n, x in vars(eng._ref).items() if isinstance(x, cp.ndarray)}
                    out.update({f'patch.{n}': cp.asnumpy(x) for n, x in vars(eng.patches[0].state).items()
                                if isinstance(x, cp.ndarray)})
                    return out, (eng.t, eng.dt, eng.nstep), aside
                finally:
                    shutil.rmtree(sim.run_dir, ignore_errors=True)
        a, clock_a, aside_a = run(10 ** 9)
        b, clock_b, aside_b = run(E.REF_STREAM_SETTLE)
        self.assertFalse(aside_a)
        self.assertTrue(aside_b)
        self.assertEqual(clock_a, clock_b)
        self.assertEqual(set(a), set(b))
        for name in a:
            self.assertTrue(np.array_equal(a[name], b[name], equal_nan=True), f'{name} differs')


class ReleaseTests(unittest.TestCase):
    def test_stopped_run_drops_patches_and_rollback_checkpoint(self):
        eng = Engine.__new__(Engine)
        freed = []
        eng.patches = [SimpleNamespace(free=lambda: freed.append(1))]
        eng.nest_patches = lambda: []
        eng._ref = object()
        eng._checkpoint = (60.0, 10, [(1, object(), {}, [])], {})
        eng._ls_checkpoint = (np.zeros(3), np.zeros(3), 0.0)
        eng._edge_w, eng._keep = {(4, 4): cp.zeros((1, 4, 4))}, (0.3, cp.zeros(3))
        eng.release_gpu()
        self.assertEqual(freed, [1])
        self.assertIsNone(eng._checkpoint)
        self.assertIsNone(eng._ls_checkpoint)
        self.assertEqual(eng._edge_w, {})
        self.assertIsNone(eng._keep)


if __name__ == '__main__':
    unittest.main()

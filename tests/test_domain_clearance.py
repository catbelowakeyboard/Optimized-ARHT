"""Geometry regressions; real fitting/management, no GPU allocations or solver calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer.meso import MesoTracker
from arhtmodelviewer.engine import Engine, EngineOptions
from arhtmodelviewer.patch import Rect


class MemoryPatch:
    def __init__(self, rect):
        self.rect, self.id = rect, 1
        self.moved_at, self.created_at = -10000.0, 0.0
        self.quiet_seconds = self.oversize_seconds = 0.0
        self.storm_center, self.storm_velocity = None, (0.0, 0.0)
        self.relocations = []

    def replace(self, rect):
        self.relocations.append(rect)
        self.rect = rect


def geometry(core, *, side=160, capped=False, motion=(15.0, 10.0), domain=(15.0, 10.0)):
    eng = Engine.__new__(Engine)
    eng.env = SimpleNamespace(grid=SimpleNamespace(dx=1000.0, nz=48), motion=motion,
                              storm_motion=(15.0, 10.0), offset=(0.0, 0.0))
    eng.opt = EngineOptions(fixed_km=None if capped else side, max_km=side if capped else None,
                            max_cells=10000000)
    eng.fixed, eng.cap, eng.min_side = (0, side, 32) if capped else (side, 0, 96)
    eng.fixed_ny, eng.hold_point = eng.fixed, None
    eng.trigger, eng.rim, eng.margin = min(20, side // 6), 16, 45
    eng.t, eng.domain_motion, eng.ls = 7200.0, domain, None
    eng.mesos, eng._next_meso, eng._hook_gain_now = MesoTracker(), 0.0, 0.0
    model = MemoryPatch(Rect(-side // 2, -side // 2, side, side))
    eng.patches, eng.starts = [model], []
    eng._storms_core = lambda p, n: core
    eng._main_updraft = lambda p: core
    eng._activity_box = lambda p: core
    eng._refresh_budget = eng._update_tracks = eng._retry_waiting = lambda: None
    eng.note = lambda *args: None
    eng._last_manage = None
    return eng, model


def clearance(rect, core):
    return min(core.i0 - rect.i0, core.j0 - rect.j0, rect.i1 - core.i1, rect.j1 - core.j1)


class DomainClearanceTests(unittest.TestCase):
    def test_default_requested_motion_rescues_core_already_inside_physical_rim(self):
        core = Rect(55, -10, 21, 21)
        eng, model = geometry(core)
        eng._follow_fixed(model, core)
        self.assertTrue(model.relocations, 'default rm must not bypass core clearance')
        self.assertGreaterEqual(clearance(model.rect, core), 16)
        self.assertEqual((model.rect.nx, model.rect.ny), (160, 160))

    def test_safely_interior_core_keeps_requested_motion_without_recentering(self):
        core = Rect(-10, -10, 21, 21)
        eng, model = geometry(core)
        eng._follow_fixed(model, core)
        eng.t += 600
        eng._follow_fixed(model, core)
        self.assertEqual(model.relocations, [])

    def test_ground_fixed_domain_still_drifts_at_requested_speed_when_safe(self):
        core = Rect(-10, -10, 21, 21)
        eng, model = geometry(core, motion=(0.0, 0.0), domain=(20.0, 0.0))
        eng._follow_fixed(model, core)  # establish the drift origin
        eng.t += 600  # 12 km rounds to one 16 km block
        eng._follow_fixed(model, core)
        self.assertEqual(model.rect, Rect(-64, -80, 160, 160))
        self.assertEqual(len(model.relocations), 1)

    def test_ground_fixed_requested_drift_cannot_leave_core_in_rim(self):
        core = Rect(-60, -10, 21, 21)
        eng, model = geometry(core, motion=(0.0, 0.0), domain=(20.0, 0.0))
        eng._follow_fixed(model, core)
        eng.t += 1200
        eng._follow_fixed(model, core)
        self.assertGreaterEqual(clearance(model.rect, core), 16)

    def test_rectangular_domain_rescue_keeps_its_width_and_height(self):
        core = Rect(55, -10, 21, 21)
        eng, model = geometry(core)
        eng.fixed_ny = 96
        model.rect = Rect(-80, -48, 160, 96)
        eng._follow_fixed(model, core)
        self.assertTrue(model.relocations)
        self.assertEqual((model.rect.nx, model.rect.ny), (160, 96))
        self.assertGreaterEqual(clearance(model.rect, core), 16)

    def test_cyclone_hold_takes_precedence_over_requested_domain_motion(self):
        core = Rect(-10, -10, 21, 21)
        eng, model = geometry(core, motion=(0.0, 0.0), domain=(20.0, 0.0))
        eng.hold_point = (0.0, 60000.0, 10000.0)      # ground x, y, radius (m): 60 km north of the centre
        eng._follow_fixed(model, core)
        self.assertEqual(len(model.relocations), 1)
        self.assertEqual((model.rect.nx, model.rect.ny), (160, 160))
        self.assertAlmostEqual(model.rect.j0 + model.rect.ny / 2, 60, delta=eng.opt.block)
        self.assertAlmostEqual(model.rect.i0 + model.rect.nx / 2, 0, delta=eng.opt.block)

    def test_clearance_emergency_bypasses_recent_shift_settle(self):
        core = Rect(55, -10, 21, 21)
        for requested in ((15.0, 10.0), None):
            with self.subTest(domain_motion=requested):
                eng, model = geometry(core, domain=requested)
                model.moved_at = eng.t - 30
                eng._follow_fixed(model, core)
                self.assertGreaterEqual(clearance(model.rect, core), 16)

    def test_follow_mode_settle_preserves_safe_domain(self):
        core = Rect(20, -10, 21, 21)
        eng, model = geometry(core, domain=None)
        model.moved_at = eng.t - 30
        eng._follow_fixed(model, core)
        self.assertEqual(model.relocations, [])

    def test_follow_mode_small_domain_settle_does_not_hide_physical_rim(self):
        core = Rect(9, -5, 11, 11)  # 12-cell clearance: outside trigger=10, inside rim=16
        eng, model = geometry(core, side=64, domain=None)
        model.moved_at = eng.t - 30
        eng._follow_fixed(model, core)
        self.assertGreaterEqual(clearance(model.rect, core), 16)

    def test_emergency_reanchors_drift_and_does_not_snap_back_or_chatter(self):
        core = Rect(55, -10, 21, 21)
        eng, model = geometry(core)
        model.drift_anchor = (0.0, -80.0, -80.0, 160, 160)
        eng._follow_fixed(model, core)
        rescued = model.rect
        self.assertNotEqual(rescued, Rect(-80, -80, 160, 160))
        for _ in range(12):
            eng.t += 60
            eng._follow_fixed(model, core)
            self.assertEqual(model.rect, rescued)
        self.assertEqual(len(model.relocations), 1)

    def test_capped_unlimited_management_also_rescues_core(self):
        core = Rect(55, -10, 21, 21)
        eng, model = geometry(core, capped=True)
        eng._activity_box = lambda p: Rect(-65, -65, 145, 145)
        eng.manage()
        self.assertGreaterEqual(clearance(model.rect, core), 16)
        self.assertEqual((model.rect.nx, model.rect.ny), (160, 160))

    def test_small_domain_uses_feasible_block_aligned_clearance_without_growing(self):
        core = Rect(19, -5, 11, 11)
        eng, model = geometry(core, side=64)
        eng._follow_fixed(model, core)
        self.assertGreaterEqual(clearance(model.rect, core), 16)
        self.assertEqual((model.rect.nx, model.rect.ny), (64, 64))
        self.assertEqual(model.rect.i0 % 16, 0)
        self.assertEqual(model.rect.j0 % 16, 0)
        for _ in range(12):
            eng.t += 60
            eng._follow_fixed(model, core)
        self.assertEqual(len(model.relocations), 1)

    def test_refused_geometry_change_does_not_reanchor_existing_drift(self):
        core = Rect(55, -10, 21, 21)
        eng, model = geometry(core)
        old = model.drift_anchor = (0.0, -80.0, -80.0, 160, 160)
        eng.opt.max_cells = 1
        eng._follow_fixed(model, core)
        self.assertEqual(model.rect, Rect(-80, -80, 160, 160))
        self.assertEqual(model.drift_anchor, old)

    def test_checkpoint_retains_rescued_drift_origin(self):
        core = Rect(-10, -10, 21, 21)
        eng, model = geometry(core)
        model.drift_anchor = (7140.0, -64.0, -80.0, 160, 160)
        eng.nstep = 100
        with patch('arhtmodelviewer.engine.HostCopy', side_effect=lambda p: SimpleNamespace(rect=p.rect)):
            eng._save_checkpoint()
        self.assertEqual(eng._checkpoint[2][0][2].get('drift_anchor'), model.drift_anchor)


if __name__ == '__main__':
    unittest.main()

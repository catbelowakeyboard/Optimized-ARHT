"""CPU-only storm identity and nest ownership regressions (no GPU allocations)."""
import unittest
import itertools
from types import SimpleNamespace
from unittest.mock import patch

from arhtmodelviewer.interactions import Tracks
from arhtmodelviewer.nest import Nest, Nests
from arhtmodelviewer.patch import Rect


class MemoryPatch:
    ids = itertools.count(10)

    def __init__(self, rect, dx=500.0, pid=None):
        self.rect, self.id, self.dx = rect, next(self.ids) if pid is None else pid, dx
        self.freed = False

    def free(self):
        self.freed = True

    def to_json(self):
        q, dx = self.rect, self.dx
        return dict(x0=q.i0 * dx, y0=q.j0 * dx, x1=q.i1 * dx, y1=q.j1 * dx)


def manager(tracks, max_nests=1, parent=None):
    """Keep actual geometry/placement/ownership; replace only GPU patch allocation."""
    n = Nests.__new__(Nests)
    n.engine = (parent.engine if parent else SimpleNamespace(
        t=600.0, tracks=tracks, hold_point=None, env=SimpleNamespace(grid=SimpleNamespace(dx=1000.0), offset=(0, 0)),
        patches=[MemoryPatch(Rect(-200, -200, 400, 400), 1000, 1)], note=lambda *args: None))
    n.parent, n.level = parent, 2 if parent else 1
    n.ratio, n.size_km, n.max_nests = 2, 16.0 if parent else 40.0, max_nests
    n.base = parent.env if parent else n.engine.env
    n.env = SimpleNamespace(grid=SimpleNamespace(dx=n.base.grid.dx / 2, label='test'))
    n.items, n.inner, n._next_place, n.excluded = [], None, 0.0, set()
    n.pins, n.mem_note = {}, None
    n._new_patch = lambda rect, parent, pr, old: MemoryPatch(rect, n.env.grid.dx)
    n._room_for = lambda rect, old=None: True       # GPU memory (Engine.gpu_room), like the allocation above
    return n


def two_storms():
    tracks = Tracks()
    for t in range(0, 601, 60):
        tracks.update(t, [(0, 0, 55), (30000, 0, 25)])
    return tracks


class TrackingTests(unittest.TestCase):
    def test_right_split_keeps_parent_id_even_when_left_peak_is_closer_and_stronger(self):
        tr = Tracks()
        for t in range(0, 601, 60):
            tr.update(t, [(10 * t, 0, 50)], (10, 0))
        # Two distinct peaks straddle the prior motion. The clockwise branch inherits the ID.
        tr.update(660, [(6600, 1800, 75), (6600, -4300, 42)], (10, 0))
        self.assertEqual(tr.get(1).last[1:3], (6600, -4300))
        right_id = 1
        for t in range(720, 1021, 60):
            tr.update(t, [(10 * t, 1800 + (t - 660) * 3, 75),
                          (10 * t, -4300 - (t - 660) * 3, 42)], (10, 0))
            self.assertLess(tr.get(right_id).last[2], 0)
        self.assertEqual(len(tr.live), 2)

    def test_existing_left_mover_keeps_its_id(self):
        tr = Tracks()
        for t in range(0, 601, 60):
            tr.update(t, [(10 * t, 15 * t, 40)], (10, 0))
        tr.update(660, [(6600, 9900, 35), (6600, 3800, 70)], (10, 0))
        self.assertEqual(tr.get(1).last[1:3], (6600, 9900))

    def test_fork_preference_does_not_steal_another_established_tracks_peak(self):
        tr = Tracks()
        for t in range(0, 601, 60):
            tr.update(t, [(10 * t, 0, 50), (10 * t, -6100, 40)], (10, 0))
        tr.update(660, [(6600, 1800, 75), (6600, -4300, 42)], (10, 0))
        self.assertEqual(tr.get(1).last[1:3], (6600, 1800))
        self.assertEqual(tr.get(2).last[1:3], (6600, -4300))

    def test_birth_time_survives_rolling_history_for_age_and_merge_resolution(self):
        tr = Tracks()
        for t in range(0, 3601, 60):
            tr.update(t, [(0, 0, 40)])
        self.assertEqual(tr.get(1).born, 0)
        self.assertGreater(tr.get(1).pts[0][0], 0)


class NestOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tracks = two_storms()
        self.nests = manager(self.tracks)
        self.nests.manage()
        self.assertEqual(self.nests.items[0].track_id, 1)

    def advance(self, t, owner=25, challenger=55):
        self.tracks.update(t, [(0, 0, owner), (30000, 0, challenger)])
        self.nests.engine.t = t
        self.nests.manage()

    def test_sustained_strength_advantage_hands_off_existing_nest(self):
        nest_id = self.nests.items[0].id
        for t in range(660, 1561, 60):
            self.advance(t)
        self.assertEqual(self.nests.items[0].track_id, 2)
        self.assertEqual(self.nests.items[0].id, nest_id)
        d = self.nests.items[0].patch.to_json()
        self.assertEqual((d['x0'] + d['x1']) / 2, 30000)

    def test_transient_strength_spike_does_not_switch_owner(self):
        for t in range(660, 1561, 60):
            self.advance(t, owner=40, challenger=90 if t <= 780 else 25)
            self.assertEqual(self.nests.items[0].track_id, 1)

    def test_sustained_advantage_does_not_jump_to_distant_storm(self):
        self.tracks = Tracks()
        for t in range(0, 601, 60):
            self.tracks.update(t, [(0, 0, 55), (90000, 0, 25)])
        self.nests = manager(self.tracks)
        self.nests.manage()
        for t in range(660, 1801, 60):
            self.tracks.update(t, [(0, 0, 25), (90000, 0, 70)])
            self.nests.engine.t = t
            self.nests.manage()
        self.assertEqual(self.nests.items[0].track_id, 1)

    def test_handoff_rejects_target_outside_the_fitted_nest(self):
        tracks = Tracks()
        for t in range(0, 601, 60):
            tracks.update(t, [(165000, 0, 55), (202000, 0, 25)])
        nests = manager(tracks)
        nests.manage()
        for t in range(660, 1801, 60):
            tracks.update(t, [(165000, 0, 25), (202000, 0, 70)])
            nests.engine.t = t
            nests.manage()
        self.assertEqual(nests.items[0].track_id, 1)

    def test_alternating_challengers_do_not_accumulate_each_others_hold_time(self):
        tracks = Tracks()
        for t in range(0, 601, 120):
            tracks.update(t, [(0, 0, 55), (30000, 0, 25), (0, 30000, 25)])
        nests = manager(tracks)
        nests.manage()
        # Each challenger wins only one placement check at a time, including in the means.
        for t in range(720, 2401, 120):
            strong_a = (t // 120) % 2 == 0
            tracks.update(t, [(0, 0, 25), (30000, 0, 65 if strong_a else 45),
                              (0, 30000, 45 if strong_a else 65)])
            nests.engine.t = t
            nests.manage()
        self.assertEqual(nests.items[0].track_id, 1)

    def test_handoff_cooldown_prevents_immediate_reversal(self):
        switched = None
        for t in range(660, 1801, 60):
            self.advance(t)
            if self.nests.items[0].track_id == 2:
                switched = t
                break
        self.assertIsNotNone(switched)
        for t in range(switched + 60, switched + 601, 60):
            self.advance(t, owner=85, challenger=25)
            self.assertEqual(self.nests.items[0].track_id, 2)

    def test_relocation_failure_preserves_old_owner_and_patch(self):
        old = self.nests.items[0].patch
        with patch.object(self.nests, '_new_patch', side_effect=RuntimeError('no room')), \
                patch('arhtmodelviewer.nest.log.exception'):
            for t in range(660, 1561, 60):
                self.advance(t)
        self.assertEqual(self.nests.items[0].track_id, 1)
        self.assertIs(self.nests.items[0].patch, old)
        self.assertFalse(old.freed)

    def test_two_nests_cannot_acquire_same_successor(self):
        nests = manager(self.tracks, max_nests=2)
        nests.manage()
        self.assertEqual(len(nests.items), 2)
        first = self.tracks.get(1)
        first.ended = 600
        self.tracks.live.remove(first)
        self.tracks.done.append(first)
        self.tracks.successor[1] = 2
        nests.engine.t = 720
        with patch('arhtmodelviewer.nest.release_freed'):
            nests.manage()
        owners = [n.track_id for n in nests.items]
        self.assertEqual(len(owners), len(set(owners)))

    def test_place_changes_ownership_even_when_grid_rectangle_is_unchanged(self):
        n = self.nests.items[0]
        self.nests.place(n.parent_rect(), 2, old=n)
        self.assertEqual(n.track_id, 2)

    def test_inner_nest_stays_with_own_outer_after_parent_handoff(self):
        outer = self.nests.items[0]
        inner = manager(self.tracks, parent=self.nests)
        self.nests.inner = inner
        inner.place(inner._parent_rect_at(0, 0), outer.id)
        self.nests.engine.t = 1200
        self.nests.place(self.nests._parent_rect_at(60000, 0), 2, old=outer)
        with patch('arhtmodelviewer.nest.uh03_peak', return_value=(60000, 0, 100)), \
                patch('arhtmodelviewer.nest.release_freed'):
            inner.manage()
        self.assertEqual(len(inner.items), 1)
        n = inner.items[0]
        self.assertEqual(n.track_id, outer.id)
        self.assertTrue(outer.rect.contains(n.parent_rect()))
        d = n.patch.to_json()
        self.assertEqual((d['x0'] + d['x1']) / 2, 60000)



class NestFocusTests(unittest.TestCase):
    """The nest goes to the storm that matters (mature, rotating), and a deleted nest's storm stays without one."""

    def test_rotating_storm_outranks_a_stronger_non_rotating_cell(self):
        tracks = Tracks()
        for t in range(0, 1201, 60):
            # storm 1: 40 m/s with a mesocyclone; storm 2: a 50 m/s updraft with no rotation
            tracks.update(t, [(0, 0, 40), (30000, 0, 50)], rot=[160.0, 0.0])
        nests = manager(tracks)
        nests.engine.t = 1200
        nests.manage()
        self.assertEqual([n.track_id for n in nests.items], [1])

    def test_mature_storm_outranks_a_new_cell_surging_to_the_same_updraft(self):
        tracks = Tracks()
        for t in range(0, 1801, 60):
            peaks = [(0, 0, 45)] + ([(30000, 0, 50)] if t >= 1200 else [])
            tracks.update(t, peaks, rot=[0.0] * len(peaks))
        nests = manager(tracks)
        nests.engine.t = 1800
        nests.manage()
        self.assertEqual([n.track_id for n in nests.items], [1])

    def test_rotation_brings_a_handoff_from_a_non_rotating_owner(self):
        tracks = Tracks()
        for t in range(0, 601, 60):
            tracks.update(t, [(0, 0, 55), (30000, 0, 25)], rot=[0.0, 0.0])
        nests = manager(tracks)
        nests.manage()
        self.assertEqual(nests.items[0].track_id, 1)
        for t in range(660, 2401, 60):
            # the same updraft, but storm 2 has become a supercell
            tracks.update(t, [(0, 0, 40), (30000, 0, 40)], rot=[0.0, 200.0])
            nests.engine.t = t
            nests.manage()
        self.assertEqual(nests.items[0].track_id, 2)

    def test_rotation_samples_follow_the_track_and_roll_off(self):
        tracks = Tracks()
        for t in range(0, 3601, 60):
            tracks.update(t, [(0, 0, 40)], rot=[100.0])
        tr = tracks.get(1)
        self.assertAlmostEqual(tr.rotation(), 100.0)
        self.assertGreaterEqual(tr.rot[0][0], 3600 - 2400)

    def test_tracks_without_rotation_samples_keep_the_plain_updraft_ranking(self):
        tracks = two_storms()
        self.assertEqual(tracks.get(1).rotation(), 0.0)
        self.assertGreater(tracks.get(1).focus(), tracks.get(2).focus())

    def test_deleted_nest_frees_its_slot_for_the_next_storm_and_never_returns(self):
        tracks = two_storms()
        nests = manager(tracks)
        nests.manage()
        first = nests.items[0]
        self.assertEqual(first.track_id, 1)
        with patch('arhtmodelviewer.nest.release_freed'):
            self.assertTrue(nests.remove(first.id))
        self.assertTrue(first.patch.freed)
        for t in range(660, 1801, 120):
            tracks.update(t, [(0, 0, 55), (30000, 0, 25)])
            nests.engine.t = t
            nests.manage()
        self.assertEqual([n.track_id for n in nests.items], [2])

    def test_deleting_an_outer_nest_takes_its_inner_nest_and_unknown_ids_do_nothing(self):
        tracks = two_storms()
        nests = manager(tracks)
        nests.manage()
        outer = nests.items[0]
        inner = manager(tracks, parent=nests)
        nests.inner = inner
        inner.place(inner._parent_rect_at(0, 0), outer.id)
        self.assertFalse(nests.remove(9999))
        with patch('arhtmodelviewer.nest.release_freed'):
            self.assertTrue(nests.remove(outer.id))
        self.assertEqual(nests.items, [])
        self.assertEqual(inner.items, [])

    def test_tornado_zoom_nests_are_kept_apart_from_storm_nests_and_deleting_one_removes_the_zoom(self):
        from arhtmodelviewer.engine import Engine
        tracks = two_storms()
        nests = manager(tracks)
        nests.pins['tornado'] = (30000.0, 0.0)
        nests.manage()
        pinned = [n for n in nests.items if n.pin is not None]
        self.assertEqual(len(pinned), 1)
        self.assertEqual([n.track_id for n in nests._auto()], [1])       # the zoom takes no storm nest's slot
        eng = Engine.__new__(Engine)
        eng.nests, cleared = nests, []
        eng.note = lambda *a: None
        eng.tornado_clear = lambda: cleared.append(True)
        self.assertTrue(eng.remove_nest(pinned[0].id))
        self.assertEqual(cleared, [True])
        self.assertIn(pinned[0], nests.items)                              # tornado_clear takes its nests
        self.assertEqual(nests.excluded, set())                            # and no storm is barred from a nest

    def test_deleted_inner_nest_is_not_placed_again_in_the_same_outer_nest(self):
        tracks = two_storms()
        nests = manager(tracks)
        nests.manage()
        outer = nests.items[0]
        inner = manager(tracks, parent=nests)
        nests.inner = inner
        n = inner.place(inner._parent_rect_at(0, 0), outer.id)
        with patch('arhtmodelviewer.nest.release_freed'):
            self.assertTrue(nests.remove(n.id))
        nests.engine.t = 2400
        with patch('arhtmodelviewer.nest.uh03_peak', return_value=(0, 0, 100)):
            inner.manage()
        self.assertEqual(inner.items, [])
        self.assertEqual(len(nests.items), 1)


if __name__ == '__main__':
    unittest.main()

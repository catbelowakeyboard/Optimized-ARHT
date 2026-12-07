from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from arhtmodelviewer import sim as runs
from arhtmodelviewer.efswath import EFSwath


def frame_simulation():
    sim = runs.Simulation.__new__(runs.Simulation)
    sim.engine = SimpleNamespace(t=6.0, patches=[], nests=None)
    sim.env = SimpleNamespace(grid=SimpleNamespace(dx=1000))
    sim.start_ms = 100000
    sim.tracks = SimpleNamespace(pack=lambda t, name, dx: (name + str(t)).encode())
    sim.radars, sim.settings = [], {}
    sim.frames = []
    sim.frame_bytes = 0
    sim.max_frame_bytes = 1000000
    sim.lock = threading.RLock()
    sim._frame_pool = ThreadPoolExecutor(max_workers=1)
    sim._frame_jobs = deque()
    sim.efswath = EFSwath()                 # no tornado yet: no EF swath product
    return sim


class FrameTests(unittest.TestCase):
    def test_worker_receives_host_snapshots_and_publishes_complete_frames_in_order(self):
        sim = frame_simulation()
        gate = threading.Event()
        sim._frame_pool.submit(gate.wait)
        try:
            sim._make_frame({})
            self.assertEqual(sim.frames, [], 'frame compression must leave the GPU thread')
            sim.engine.t = 12
            sim._make_frame({})
            self.assertEqual(len(sim._frame_jobs), 2)
            gate.set()
            sim._drain_frames(wait=True)
            self.assertEqual([f.t for f in sim.frames], [6.0, 12])
            self.assertEqual(zlib.decompress(sim.frames[0].products['uhtrack']), b'uhtrack6.0')
            self.assertEqual(zlib.decompress(sim.frames[1].products['windtrack']), b'windtrack12')
            self.assertEqual(sim.frame_bytes, sum(f.size for f in sim.frames))
            self.assertEqual(len(sim._frame_jobs), 0)
        finally:
            gate.set(); sim._frame_pool.shutdown(wait=True)

    def test_queue_is_bounded_before_capturing_another_snapshot(self):
        sim = frame_simulation()
        gate, draining = threading.Event(), threading.Event()
        sim._frame_pool.submit(gate.wait)
        producer = None
        try:
            sim._make_frame({}); sim.engine.t = 12; sim._make_frame({})
            drain = sim._drain_frames
            def record_drain(*args, **kw):
                draining.set(); return drain(*args, **kw)
            with patch.object(sim, '_drain_frames', side_effect=record_drain):
                producer = threading.Thread(target=lambda: sim._make_frame({}))
                producer.start()
                self.assertTrue(draining.wait(2), 'the third snapshot must wait for pending compression')
                self.assertLessEqual(len(sim._frame_jobs), 2)
                gate.set(); producer.join(2)
            self.assertFalse(producer.is_alive())
            sim._drain_frames(wait=True)
            self.assertEqual(len(sim.frames), 3)
        finally:
            gate.set()
            if producer: producer.join(2)
            sim._frame_pool.shutdown(wait=True)

    def test_compression_errors_propagate_without_publishing_partial_frames(self):
        sim = frame_simulation()
        try:
            with patch.object(runs.products, 'compress', side_effect=RuntimeError('test compression failure')):
                sim._make_frame({})
                with self.assertRaisesRegex(RuntimeError, 'test compression failure'):
                    sim._drain_frames(wait=True)
            self.assertEqual(sim.frames, [])
        finally:
            sim._frame_pool.shutdown(wait=True)

    def test_the_outputs_tab_choice_leaves_the_other_products_out_of_the_frames(self):
        sim = frame_simulation()
        sim.run_dir = Path('no such run folder')       # nothing saved
        sim._handle("outputs", {"off": ["wspd"], "products": ["cref", "windtrack", "nonsense"]})
        self.assertEqual(sim.settings["map_outputs"], ["cref", "windtrack"], "only products the run knows")
        self.assertEqual(sim._frame_only(), frozenset({"cref", "windtrack"}))
        try:
            sim._make_frame({})
            sim._drain_frames(wait=True)
            self.assertEqual(set(sim.frames[0].products), {"windtrack"}, "no uhtrack packed")
        finally:
            sim._frame_pool.shutdown(wait=True)
        sim._handle("outputs", {"off": [], "products": None})
        self.assertIsNone(sim._frame_only(), "None: every product, as before")


if __name__ == '__main__':
    unittest.main()

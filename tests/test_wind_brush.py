"""Run with runtime/venv/Scripts/python.exe -m unittest discover -s tests -p test_*.py."""
import unittest
from types import SimpleNamespace

import numpy as np

from arhtmodelviewer import boundaries as B


class WindBrushTest(unittest.TestCase):
    def test_far_segments_skipped_without_changing_the_weight(self):
        # a long wiggly stroke (as drawn by hand), queried over small regions near it and far away
        rng = np.random.default_rng(3)
        s = np.linspace(0, 6e6, 600)
        P = np.stack([s, 4e5 * np.sin(s / 7e5) + rng.normal(0, 3e3, s.size)], 1)
        env = SimpleNamespace(z_h=np.array([0.0, 500, 1000, 2000]), u_ground=np.array([5.0, 6, 7, 8]),
                              v_ground=np.zeros(4))
        b = B.WindBrush({"points": P.tolist(), "radius": 30000}, env)
        for k in range(30):
            c = P[rng.integers(len(P))] + rng.normal(0, 6e4, 2)
            if k == 0:
                c = P[0] - 2e4                                  # around the stroke's start
            X, Y = np.meshgrid(np.linspace(c[0] - 2e5, c[0] + 2e5, 40), np.linspace(c[1] - 3e4, c[1] + 3e4, 9))
            d, _, along = B.signed_distance(P, X, Y)            # every segment: the reference
            d = np.abs(d)
            d = np.where(along <= 0.0, np.hypot(X - P[0, 0], Y - P[0, 1]), d)
            d = np.where(along >= b.length, np.hypot(X - P[-1, 0], Y - P[-1, 1]), d)
            taper = min(2.0 * b.radius, b.length / 3.0)
            a = np.clip(along, 0.0, b.length)
            want = ((1.0 - B.smoothstep(0.4 * b.radius, b.radius, d))
                    * B.smoothstep(-0.25 * taper, taper, a) * B.smoothstep(-0.25 * taper, taper, b.length - a))
            np.testing.assert_array_equal(b.weight(X, Y), want)


if __name__ == '__main__':
    unittest.main()

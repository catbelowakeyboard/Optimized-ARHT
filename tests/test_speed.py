"""This computer's measured model speed (speed.py) for the page's estimates."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arhtmodelviewer import speed


class SpeedTests(unittest.TestCase):
    def test_fit_separates_fixed_and_per_cell_cost(self):
        a, b = speed.fit([[c, 0.03 + 60e-9 * c] for c in (2e5, 1.5e6, 4e6)])
        self.assertAlmostEqual(a, 0.03, places=6)
        self.assertAlmostEqual(b, 60e-9, places=12)

    def test_one_domain_size_scales_the_prior(self):
        a, b = speed.fit([[4e6, 2 * (speed.PRIOR[0] + speed.PRIOR[1] * 4e6)]])
        self.assertAlmostEqual(a, 2 * speed.PRIOR[0])
        self.assertAlmostEqual(b, 2 * speed.PRIOR[1])
        self.assertEqual(speed.fit([]), speed.PRIOR)

    def test_recorder_takes_medians_per_size_and_saves_per_backend(self):
        with tempfile.TemporaryDirectory() as d, patch.object(speed, "SPEED_FILE", Path(d) / "speed.json"):
            r = speed.Recorder("GPU A")
            for i in range(speed.WINDOW):
                r.step(1000, 0.1 + (5.0 if i == 3 else 0.0))       # a rollback's slow step does not count
            for _ in range(speed.WINDOW - 1):
                r.step(2000, 0.2)
            r.step(3000, 0.3)                                       # a new size before the window filled
            self.assertEqual(r.samples, [[1000, 0.1]])
            r.save()
            speed.Recorder("GPU B").save()                          # nothing measured: nothing written
            self.assertEqual(speed.estimate("GPU A")["samples"], 1)
            self.assertEqual(speed.estimate("GPU B")["samples"], 0)


if __name__ == "__main__":
    unittest.main()

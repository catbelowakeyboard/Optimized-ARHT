"""The CPU backend's cupy.random.RandomState stand-in (arhtmodelviewer/cpu/arrays.py)."""
import unittest

import numpy as np

from arhtmodelviewer.cpu import arrays


def host(a):
    return np.asarray(getattr(a, "_a", a))


class CpuRandomStateTests(unittest.TestCase):
    def test_float32_draws_come_from_pcg64_natively(self):
        rs = arrays.RandomState(1234)
        z = host(rs.standard_normal((64, 300), dtype=np.float32))
        u = host(rs.random_sample((64, 300), dtype=np.float32))
        ref = np.random.Generator(np.random.PCG64(1234))
        self.assertEqual(z.dtype, np.float32)
        self.assertEqual(u.dtype, np.float32)
        np.testing.assert_array_equal(z, ref.standard_normal((64, 300), dtype=np.float32))
        np.testing.assert_array_equal(u, ref.random((64, 300), dtype=np.float32))
        self.assertTrue(((u >= 0.0) & (u < 1.0)).all())

    def test_same_seed_same_numbers_and_default_float64(self):
        a = host(arrays.RandomState(7).standard_normal((5, 5)))
        b = host(arrays.RandomState(7).standard_normal((5, 5)))
        self.assertEqual(a.dtype, np.float64)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, host(arrays.RandomState(8).standard_normal((5, 5)))))


if __name__ == "__main__":
    unittest.main()

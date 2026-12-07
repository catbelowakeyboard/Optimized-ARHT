"""Run with runtime/venv/Scripts/python.exe -m unittest discover -s tests -p test_*.py.

Set ARHTMODELVIEWER_BACKEND=cpu to exercise the same tests on the CPU shim.
"""
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer  # selects the backend before CuPy
import cupy as cp
import numpy as np

from arhtmodelviewer import forcing

# Original full-domain boundary kernel, kept as a numerical reference.
REFERENCE = r'''
extern "C" __global__ void reference(float* f, const float* env, int nk, int fy, int fx,
    int xs, int ys, float width, float coef, int ow, int oe, int os, int on) {
    long long n = (long long)nk * fy * fx;
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    int i = id % fx, j = (id / fx) % fy, k = id / ((long long)fx * fy);
    float xi = i + (xs ? 0.0f : 0.5f), yj = j + (ys ? 0.0f : 0.5f);
    float nxc = xs ? (float)(fx - 1) : (float)fx;
    float nyc = ys ? (float)(fy - 1) : (float)fy;
    float d = 1.0e9f;
    if (ow) d = fminf(d, xi);
    if (oe) d = fminf(d, nxc - xi);
    if (os) d = fminf(d, yj);
    if (on) d = fminf(d, nyc - yj);
    if (d >= width) return;
    float a = 1.0f - d / width;
    float c = coef * a * a;
    float target = env ? env[k] : 0.0f;
    f[id] += c * (target - f[id]);
}
'''


def make_patch(ny=64, nx=96, nz=4):
    rng = np.random.default_rng(731)
    fields = {'u': (nz, ny, nx + 1), 'v': (nz, ny + 1, nx),
              'w': (nz + 1, ny, nx), 'thp': (nz, ny, nx),
              'qv': (nz, ny, nx), 'qc': (nz, ny, nx), 'qr': (nz, ny, nx)}
    st = SimpleNamespace(**{n: cp.asarray(rng.normal(size=sh).astype('f')) for n, sh in fields.items()})
    env = SimpleNamespace(z_h=np.arange(nz), u_env=np.linspace(-8, 20, nz),
                          v_env=np.linspace(5, -10, nz), qv_env_h=np.linspace(.01, .001, nz))
    return SimpleNamespace(state=st, env=env, rect=SimpleNamespace(nx=nx, ny=ny), am_maps=None)


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = cp.RawModule(code=REFERENCE, options=('--std=c++14',)).get_function('reference')

    def test_only_boundary_cells_are_launched(self):
        p = make_patch()
        launches = []
        with patch.object(forcing, '_kernel', return_value=lambda grid, block, args: launches.append(grid[0] * block[0])), \
             patch.object(forcing, 'hydrometeor_fields', return_value=('qc', 'qr')):
            forcing.apply_rim(p, 6, 6, 300)
        total = sum(getattr(p.state, n).size for n in ('u', 'v', 'w', 'thp', 'qv', 'qc', 'qr'))
        self.assertLess(sum(launches), total / 2, 'interior cells must not consume boundary-kernel threads')

    def test_boundary_updates_match_original_bit_for_bit(self):
        for ny, nx in ((7, 9), (64, 96)):
            for width in (0.0, .25, .5, 1.0, 1.1, 6.0, 6.5, 32.1, 100.0):
                for sides in itertools.product((False, True), repeat=4):
                    with self.subTest(shape=(ny, nx), width=width, sides=sides):
                        p = make_patch(ny, nx)
                        expected = {n: a.copy() for n, a in vars(p.state).items()}
                        th, qv = forcing.env_targets(p.env)
                        targets = {'thp': th, 'qv': qv,
                                   'u': cp.asarray(p.env.u_env, dtype=cp.float32),
                                   'v': cp.asarray(p.env.v_env, dtype=cp.float32)}
                        for name, a in expected.items():
                            nk, fy, fx = a.shape
                            self.reference(*forcing._grid(a.size), (a, targets.get(name, np.intp(0)),
                                np.int32(nk), np.int32(fy), np.int32(fx), np.int32(fx == nx + 1),
                                np.int32(fy == ny + 1), np.float32(width), np.float32(6 / 300),
                                *(np.int32(v) for v in sides)))
                        with patch.object(forcing, 'hydrometeor_fields', return_value=('qc', 'qr')):
                            forcing.apply_rim(p, 6, width, 300, open_sides=sides)
                        for name, want in expected.items():
                            np.testing.assert_array_equal(cp.asnumpy(getattr(p.state, name)), cp.asnumpy(want))


if __name__ == '__main__':
    unittest.main()

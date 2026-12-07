import math, types, unittest
import numpy as np


class DebrisFadeTests(unittest.TestCase):
    # 2.2.1's check script, run as a test (on the real backend: no CPU shim on the path, which other tests would then import)
    def test_script(self):
        from arhtmodelviewer import radar as rd
        strong = (rd.DEBRIS_STRONG - rd.DEBRIS_V0) / (rd.DEBRIS_V1 - rd.DEBRIS_V0)
        # the visibility band is a smooth step: 1 from the strong threshold up, 0 under DEBRIS_VIS_LO of it
        assert rd.debris_vis(strong, strong) == 1.0 and rd.debris_vis(strong * 0.4, strong) == 0.0
        v = [rd.debris_vis(strong * (0.4 + 0.02 * i), strong) for i in range(40)]
        assert all(b >= a for a, b in zip(v, v[1:]))
        def db(x): return 10.0 * math.log10(max(x, 1e-9))
        def scenario(cadence, weakening=True):
            """A tornado found for 20 min, weakening through EF2 for 10 min, then lost: the ball's echo (dB) at each refresh."""
            tr = rd.TornadoTracker(); out = []
            t = 0.0
            while t < 5400.0:
                s = 0.9 if t < 1200 else max(0.9 - (t - 1200) / 600.0 * 0.8, 0.1) if (weakening and t < 1800) else (0.1 if weakening and t < 2000 else 0.9)
                found = [] if t >= 2000 else [dict(x=1000.0 + 15 * t, y=2000.0, s=s, ve=60.0, vrot=30.0, wmax=None)]
                items = tr.update(t, found)
                # what add_debris draws: the build-up eased by the strength band
                best = -90.0
                for c in items:
                    if c.g > 0 and c.a > 0.004:
                        best = max(best, db(rd.debris_built(c.g * rd.debris_vis(max(c.s, c.a), strong)) * (0.15 + 0.85 * c.a)))
                out.append((t, best))
                t += cadence
            return out
        for cadence in (60.0, 240.0):
            seq = scenario(cadence)
            peak = max(b for _, b in seq)
            steps = [abs(b - a) for (ta, a), (_, b) in zip(seq, seq[1:]) if ta >= 1500 and a > -45 and b > -45]       # fading, while it can be seen
            print(f'cadence {cadence:.0f}s: peak {peak:.1f} dB, biggest step {max(steps):.1f} dB, gone after', next((t for t, b in seq if t > 2000 and b < -60), None))
            assert max(steps) <= (9.0 if cadence == 60.0 else 20.0), 'the ball dropped or jumped abruptly'
            assert next((t for t, b in seq if t > 2000 and b < -60), 1e9) > 2000 + 600, 'it fell out in under ten minutes'
        print('ok')

        # the real add_debris on a synthetic 1 km patch: the ball's peak reflectivity as its tornado weakens through the old cutoff
        import types, numpy as np
        import cupy as cp
        nx = ny = 40; nz = 16
        z_h = np.linspace(250.0, 14500.0, nz).astype(np.float32)
        def peak(a, s, g, lost=False):
            f = types.SimpleNamespace(dx=1000.0, x0=0.0, y0=0.0, nx=nx, ny=ny, nz=nz, z_h=z_h, tornadoes=None, tornado_winds=None,
                                      zh=cp.full((nz, ny, nx), 1.0e3, dtype=cp.float32), zv=cp.full((nz, ny, nx), 1.0e3, dtype=cp.float32),
                                      rz=cp.full((nz, ny, nx), 9.0e2, dtype=cp.float32), wc=cp.zeros((nz, ny, nx), dtype=cp.float32), vrot=None)
            c = rd.Tornado(20000.0, 20000.0, s=s, ve=60.0, a=a, g=g, aw=0.0, found=not lost)
            f.clouds = [c]
            env = types.SimpleNamespace(z_h=z_h)
            rd.add_debris(f, env, 1)
            return float(10.0 * np.log10(float(f.zh[0].max()) / 1.0e3 + 1e-9))
        strong = (rd.DEBRIS_STRONG - rd.DEBRIS_V0) / (rd.DEBRIS_V1 - rd.DEBRIS_V0)
        series = [peak(a, a, 1.0) for a in (0.9, 0.6, 0.45, 0.38, 0.34, 0.31, 0.27, 0.22, 0.17, 0.12)]
        print('ball above the rain (dB) as the tornado weakens:', [round(v, 1) for v in series])
        d = [abs(b - a) for a, b in zip(series, series[1:])]
        assert max(d) < 12.0, 'the ball must not drop in one step'
        assert series[-1] < series[0] - 10
        print('add_debris ok')



if __name__ == '__main__':
    unittest.main()

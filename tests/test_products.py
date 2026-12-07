import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer
import cupy as cp
import numpy as np
from arhtmodelviewer import backend, geo, products


def reference_encode(val, name, mask=None):
    scale, offset, _, _ = products.CODECS[name]
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return cp.asnumpy(code.astype(cp.uint8))


def product_patch():
    rng = np.random.default_rng(981)
    nz, ny, nx = 8, 12, 16
    st = SimpleNamespace(u=cp.asarray(rng.normal(size=(nz, ny, nx+1)).astype('f')),
                         v=cp.asarray(rng.normal(size=(nz, ny+1, nx)).astype('f')),
                         w=cp.asarray(rng.normal(size=(nz+1, ny, nx)).astype('f')),
                         thp=cp.asarray(rng.normal(size=(nz, ny, nx)).astype('f')),
                         _scratch={'mp_rainnc': cp.asarray(rng.uniform(0, 8, (ny, nx)).astype('f'))})
    env = SimpleNamespace(z_h=np.linspace(100, 7000, nz), z_w=np.linspace(0, 7500, nz+1),
                          motion=(6.3, -2.4), storm_motion=(9.1, 4.2), grid=SimpleNamespace(dx=1000))
    p = SimpleNamespace(state=st, env=env, id=7, rect=SimpleNamespace(nx=nx, ny=ny),
                        world_x0=lambda: -8000., world_y0=lambda: -6000.)
    dbz = cp.asarray(rng.uniform(-99, 80, (nz, ny, nx)).astype('f'))
    f = SimpleNamespace(dbz=dbz, map_dbz=dbz, patch_id=7, nx=nx, tornadoes=None, tornado_winds=None)
    return p, f


class ProductTests(unittest.TestCase):
    def test_fused_encoding_keeps_rounding_clipping_masks_and_nonfinite_codes(self):
        rng = np.random.default_rng(81)
        for dtype in (np.float32, np.float64):
            for name, (scale, offset, _, _) in products.CODECS.items():
                ties = (np.arange(-3, 260) + .5 - offset) / scale
                values = np.r_[rng.uniform(-2000, 2000, 2000), ties,
                               np.nextafter(ties.astype(dtype), dtype(-np.inf)),
                               np.nextafter(ties.astype(dtype), dtype(np.inf)),
                               np.nan, np.inf, -np.inf].astype(dtype)
                vals = cp.asarray(values)[::2]  # also exercise noncontiguous inputs
                for mask in (None, cp.asarray(np.arange(vals.size) % 3 != 0)):
                    with self.subTest(dtype=dtype, product=name, masked=mask is not None):
                        np.testing.assert_array_equal(products._encode(vals, name, mask), reference_encode(vals, name, mask))

    def test_fused_encoding_keeps_half_integer_rounding_with_gpuwm_compiler_hook(self):
        # gpuwm's hook (installed in every run) makes CuPy drop --fmad=false: the kernel must not contract
        import gpuwm.cuda_subnormals
        gpuwm.cuda_subnormals.install()
        rng = np.random.default_rng(3)
        for name in ('vort', 'uh25', 'uhtrack', 'cref'):
            scale, offset, _, _ = products.CODECS[name]
            for dtype in (np.float32, np.float64):
                k = rng.integers(1, 254, 50000).astype(np.float64)
                v = ((k + 0.5 - offset) / scale).astype(dtype)
                v = np.nextafter(v, np.where(rng.random(v.size) < .5, np.inf, -np.inf).astype(dtype)).astype(dtype)
                val = cp.asarray(v)
                np.testing.assert_array_equal(products._encode(val, name), reference_encode(val, name),
                                              err_msg=f'{name} {dtype.__name__}')

    def test_patch_products_match_original_and_use_one_gpu_transfer(self):
        p, f = product_patch()
        st, env, dbz = p.state, p.env, f.dbz
        k = int(np.clip(np.searchsorted(env.z_h, 1000)-1, 0, len(env.z_h)-2))
        t = float((1000-env.z_h[k])/(env.z_h[k+1]-env.z_h[k]))
        d1 = dbz[k]*(1-t) + dbz[k+1]*t
        wspd, u0, v0 = products.low_wind(p)
        u1 = (.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1-t)
              + .5 * (st.u[k+1, :, 1:] + st.u[k+1, :, :-1]) * t + env.motion[0])
        vals = {'cref': (dbz.max(axis=0), dbz.max(axis=0)>-30), 'ref1km': (d1, d1>-30),
                'reflow': (dbz[0], dbz[0]>-30),
                'etops': (lambda th: (th[0] / 1000.0, th[1]))(products.echo_tops(dbz, env.z_h)),
                'thp': (st.thp[0], None),
                'wmax': (cp.maximum(st.w.max(axis=0), 0), None),
                'uh25': (products.updraft_helicity(p), None), 'wspd': (wspd, None),
                'wspd1km': (cp.sqrt((.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1-t)
                                    + .5 * (st.u[k+1, :, 1:] + st.u[k+1, :, :-1]) * t + env.motion[0]) ** 2
                                   + (.5 * (st.v[k, 1:, :] + st.v[k, :-1, :]) * (1-t)
                                      + .5 * (st.v[k+1, 1:, :] + st.v[k+1, :-1, :]) * t + env.motion[1]) ** 2), None),
                'vort': (cp.gradient(v0, 1000, axis=1)-cp.gradient(u0, 1000, axis=0), None)}
        want = {n: reference_encode(v, n, m) for n, (v, m) in vals.items()}
        with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            got = products.patch_products(p, f)
        self.assertEqual(list(got), list(want))
        for name in want:
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
        if not backend.is_cpu():
            self.assertEqual(transfer.call_count, 1, 'all same-shaped products share one host transfer')

    def test_hurricane_products_join_the_single_transfer(self):
        from arhtmodelviewer import hurricane
        p, f = product_patch()
        ny, nx = p.state.thp.shape[1:]
        rng = np.random.default_rng(5)
        fields = {'ir': cp.asarray(rng.uniform(-90, 40, (ny, nx))),
                  'sst': cp.asarray(rng.uniform(296, 305, (ny, nx)).astype('f')),
                  'slp': cp.asarray(rng.uniform(90000, 102000, (ny, nx))),
                  'wind10': cp.asarray(rng.uniform(0, 70, (ny, nx)).astype('f'))}
        water = cp.asarray(rng.random((ny, nx)) < .7)
        p.env.clock = 0.0
        p.env.ocean = SimpleNamespace(maps=lambda patch_, t: (fields['sst'], water))
        want = {'ir': reference_encode(fields['ir'], 'ir'),
                'sst': reference_encode(fields['sst'] - 273.15, 'sst', water),
                'slp': reference_encode(fields['slp'] / 100.0, 'slp'),
                'wind10': reference_encode(fields['wind10'], 'wind10')}
        with patch.object(hurricane, 'ir_brightness', lambda patch_: fields['ir']), \
             patch.object(hurricane, 'surface_pressure', lambda env, st: fields['slp']), \
             patch.object(hurricane, 'ten_metre_wind', lambda env, st: fields['wind10']), \
             patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            got = products.patch_products(p, f)
        for name in want:
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
        if not backend.is_cpu():
            self.assertEqual(transfer.call_count, 1, 'hurricane products share the single host transfer')

    def test_one_km_winds_interpolate_nonuniform_levels_and_destagger_without_mutation(self):
        p, _ = product_patch()
        p.env.z_h = np.array([100., 400., 1600., 2500., 3500., 4500., 5500., 7000.])
        p.env.motion = (7., -4.)
        p.state.u[:] = cp.asarray(p.env.z_h / 100)[:, None, None] + cp.arange(17)[None, None, :]
        p.state.v[:] = cp.asarray(-p.env.z_h / 200)[:, None, None] + cp.arange(13)[None, :, None]
        before = (cp.asnumpy(p.state.u).copy(), cp.asnumpy(p.state.v).copy())
        u, v = products.wind_at_height(p, 1000.)
        np.testing.assert_allclose(cp.asnumpy(u), np.broadcast_to(17.5 + np.arange(16), (12, 16)))
        np.testing.assert_allclose(cp.asnumpy(v), np.broadcast_to((-8.5 + np.arange(12))[:, None], (12, 16)))
        np.testing.assert_array_equal(cp.asnumpy(p.state.u), before[0])
        np.testing.assert_array_equal(cp.asnumpy(p.state.v), before[1])

    def test_radial_velocity_cardinal_directions_and_radar_origin(self):
        p, _ = product_patch()
        p.rect = SimpleNamespace(nx=3, ny=3)
        p.world_x0 = p.world_y0 = lambda: -1500.
        proj = geo.Lambert(35., -97.)
        radar = SimpleNamespace(icao='KONE', lat=35., lon=-97., x=0., y=0.)
        radial, valid = products.horizontal_radial_velocity(p, cp.full((3, 3), 10.), cp.full((3, 3), 20.), radar, proj)
        got = cp.asnumpy(radial)
        np.testing.assert_allclose(got[1, [0, 2]], [-10., 10.], atol=.01)
        np.testing.assert_allclose(got[[0, 2], 1], [-20., 20.], atol=.01)
        self.assertFalse(cp.asnumpy(valid)[1, 1], 'direction is undefined directly over the radar')

    def test_one_km_velocity_has_each_selected_radar_and_one_transfer(self):
        p, f = product_patch()
        p.state.u.fill(10.); p.state.v.fill(0.); p.env.motion = (0., 0.)
        p.world_x0 = lambda: 0.; p.world_y0 = lambda: -500.
        proj = geo.Lambert(35., -97.)
        lat, lon = proj.inv(25000., 0.)
        radars = [SimpleNamespace(icao='KWEST', lat=35., lon=-97., x=0., y=0.),
                  SimpleNamespace(icao='KEAST', lat=float(lat), lon=float(lon), x=25000., y=0.)]
        with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            got = products.patch_products(p, f, radars=radars, proj=proj)
        self.assertIn('wspd1km', got)
        self.assertTrue((got['vel1km@KWEST'][0] > 128).all())
        self.assertTrue((got['vel1km@KEAST'][0] < 128).all())
        self.assertNotIn('vel1km', got)
        if not backend.is_cpu():
            self.assertEqual(transfer.call_count, 1)
        no_radar = products.patch_products(p, f)
        self.assertIn('wspd1km', no_radar)
        self.assertFalse(any(name.startswith('vel1km') for name in no_radar))

    def test_radial_velocity_uses_moving_grid_world_offset(self):
        p, f = product_patch()
        p.state.u.fill(10.); p.state.v.fill(0.); p.env.motion = (0., 0.)
        p.env.offset = (-20000., 0.)
        p.world_x0 = lambda: p.env.offset[0]
        p.world_y0 = lambda: -.5 * p.env.grid.dx + p.env.offset[1]
        radar = SimpleNamespace(icao='KTEST', lat=35., lon=-97., x=0., y=0.)
        proj = geo.Lambert(35., -97.)
        before = products.patch_products(p, f, radars=[radar], proj=proj)['vel1km@KTEST']
        p.env.offset = (10000., 0.)
        after = products.patch_products(p, f, radars=[radar], proj=proj)['vel1km@KTEST']
        self.assertTrue((before[0] < 128).all())
        self.assertTrue((after[0] > 128).all())


if __name__ == '__main__':
    unittest.main()

    def test_cheap_mode_keeps_only_its_products_with_the_same_values(self):
        from arhtmodelviewer import hurricane, radar
        p, f = product_patch()
        ny, nx = p.state.thp.shape[1:]
        field = cp.ones((ny, nx), 'f')
        p.env.clock = 0.0
        p.env.ocean = SimpleNamespace(maps=lambda patch_, t: (field + 300, field > 0))
        with patch.object(hurricane, 'ir_brightness', lambda patch_: field * -40), \
             patch.object(hurricane, 'surface_pressure', lambda env, st: field * 1e5), \
             patch.object(hurricane, 'ten_metre_wind', lambda env, st: field * 30):
            full = products.patch_products(p, f)
            with patch.object(radar, 'model_reflectivity', lambda patch_: f.dbz) as refl, \
                 patch.object(radar, 'PatchRadarFields', side_effect=AssertionError('radar fields built')):
                cheap = products.patch_products(p, None, only=products.CHEAP_PRODUCTS)
        self.assertEqual(set(cheap), products.CHEAP_PRODUCTS)
        for name in cheap:
            np.testing.assert_array_equal(cheap[name], full[name], err_msg=name)

"""Map products of the ArWen patches, packed as 8-bit codes for the browser.

Every product is a (ny, nx) uint8 array per patch; ``CODECS`` gives the
value of a code (value = (code - offset) / scale, code 0 = no data), the
same convention the Level II moments use.
"""
from __future__ import annotations

import logging
import zlib

import numpy as np

from . import backend
log = logging.getLogger(__name__)

# name: (scale, offset, units, label)
CODECS = {
    "cref": (2.0, 66.0, "dBZ", "Composite reflectivity"),
    "ref1km": (2.0, 66.0, "dBZ", "1 km AGL reflectivity"),
    "reflow": (2.0, 66.0, "dBZ", "Lowest-level reflectivity"),
    "etops": (10.0, 1.0, "km", "Echo tops (18 dBZ)"),                    # 0 .. 25.4 km in 100 m steps
    "thp": (8.0, 128.0, "K", "Surface theta' (cold pools)"),
    "wmax": (2.0, 1.0, "m/s", "Max updraft"),
    "uh25": (0.1, 1.0, "m2/s2", "2-5 km updraft helicity"),
    "wspd": (2.0, 1.0, "m/s", "Lowest-level wind speed"),
    "wspd1km": (2.0, 1.0, "m/s", "1 km AGL wind speed"),
    "vel1km": (2.0, 128.0, "m/s", "1 km AGL horizontal radial velocity"),
    "vort": (500.0, 128.0, "1/s", "Lowest-level vertical vorticity"),    # +-0.254: tornado-like vortices fit
    "uhtrack": (0.1, 1.0, "m2/s2", "Run-max 2-5 km UH (storm tracks)"),
    "windtrack": (2.0, 1.0, "m/s", "Run-max lowest-level wind (wind swaths)"),
    # the radar network's mosaic, as MRMS samples it (mrms.py): no radar needs adding to the run
    "mrmsref": (2.0, 66.0, "dBZ", "MRMS composite reflectivity"),
    "mrmsbase": (2.0, 66.0, "dBZ", "MRMS base reflectivity (lowest beam)"),
    "mrmsvel": (2.0, 128.0, "m/s", "MRMS velocity (+ moving left / west)"),
    "efswath": (2.0, 1.0, "m/s", "EF swath: the tornadoes' run-max wind (grids of 200 m or finer)"),
    # hurricane runs (hurricane.py)
    "ir": (1.5, 166.0, "C", "Simulated IR satellite (10.3 um)"),
    "sst": (7.0, 1.0, "C", "Sea-surface temperature"),
    "slp": (1.6, -1407.0, "hPa", "Sea-level pressure"),
    "wind10": (2.0, 1.0, "m/s", "10 m wind (1-min sustained)"),
}

# hurricane cheap mode (Tropics tab): the map products a frame keeps -- IR, the SST, surface theta' (cold pools), the
# winds, composite and 1 km reflectivity
CHEAP_PRODUCTS = frozenset({"ir", "sst", "thp", "wind10", "wspd", "wspd1km", "cref", "ref1km"})

TRACK_TILE = 64


class TrackStore:
    """Run-max swaths on world-anchored tiles (they outlive the patches)."""

    def __init__(self):
        self.tiles = {}   # (name, ti, tj) -> uint8 (T, T)

    def update(self, name: str, rect, codes: np.ndarray) -> None:
        T = TRACK_TILE
        i0, j0, ny, nx = rect.i0, rect.j0, codes.shape[0], codes.shape[1]
        for tj in range(j0 // T, (j0 + ny - 1) // T + 1):
            for ti in range(i0 // T, (i0 + nx - 1) // T + 1):
                a0, a1 = max(ti * T, i0), min((ti + 1) * T, i0 + nx)
                b0, b1 = max(tj * T, j0), min((tj + 1) * T, j0 + ny)
                sub = codes[b0 - j0:b1 - j0, a0 - i0:a1 - i0]
                if not sub.any():
                    continue
                key = (name, ti, tj)
                tile = self.tiles.get(key)
                if tile is None:
                    tile = self.tiles[key] = np.zeros((T, T), np.uint8)
                view = tile[b0 - tj * T:b1 - tj * T, a0 - ti * T:a1 - ti * T]
                np.maximum(view, sub, out=view)

    def pack(self, t: float, name: str, dx: float) -> bytes | None:
        T = TRACK_TILE
        items = [((ti, tj), a) for (n, ti, tj), a in self.tiles.items() if n == name]
        if not items:
            return None
        lst = [({"x0": ti * T * dx, "y0": tj * T * dx, "x1": (ti + 1) * T * dx, "y1": (tj + 1) * T * dx,
                 "nx": T, "ny": T}, a.copy()) for (ti, tj), a in items]
        return pack_frame_product(t, name, lst)


_ENCODE_KERNEL = None


def _encode_device(val, name, mask=None):
    import cupy as cp
    scale, offset, _, _ = CODECS[name]
    if not backend.is_cpu() and val.dtype in (np.dtype('float32'), np.dtype('float64')):
        global _ENCODE_KERNEL
        if _ENCODE_KERNEL is None:
            # Match the original separate multiply/add, round-to-even, clip and cast.
            # Contracting the multiply/add changes codes at half-integer boundaries, so the
            # product and sum are the never-contracted __*_rn intrinsics: an --fmad=false option
            # is dropped by CuPy once gpuwm's compiler hook is installed, as it is in a run.
            _ENCODE_KERNEL = cp.ElementwiseKernel(
                'T val, T scale, T offset, bool valid', 'uint8 code',
                '''T c = rint(oarht_mul_add(val, scale, offset));
                   if (c < 1) c = 1;
                   if (c > 255) c = 255;
                   code = valid ? (unsigned char)c : 0;''',
                'oarht_product_codes_rn', preamble='''
                __device__ float oarht_mul_add(float v, float s, float o) { return __fadd_rn(__fmul_rn(v, s), o); }
                __device__ double oarht_mul_add(double v, double s, double o) { return __dadd_rn(__dmul_rn(v, s), o); }''')
        return _ENCODE_KERNEL(val, val.dtype.type(scale), val.dtype.type(offset),
                              True if mask is None else mask)
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return code.astype(cp.uint8)


def _encode(val, name, mask=None):
    import cupy as cp
    return cp.asnumpy(_encode_device(val, name, mask))


def _host_products(codes):
    """One contiguous transfer for equally shaped map products; no GPU work on CPU."""
    import cupy as cp
    if backend.is_cpu():
        return {name: cp.asnumpy(a) for name, a in codes.items()}
    packed = cp.asnumpy(cp.stack(tuple(codes.values())))
    return {name: packed[i] for i, name in enumerate(codes)}


def updraft_helicity(patch):
    """2-5 km updraft helicity (m2/s2, WRF's definition: the integral of w * zeta, >= 0), (ny, nx)."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh, dx = env.z_h, env.grid.dx
    k2 = int(np.searchsorted(zh, 2000.0))
    k5 = int(np.searchsorted(zh, 5000.0))
    dz = cp.asarray(np.diff(env.z_w)[k2:k5], dtype=cp.float32)[:, None, None]
    u = st.u[k2:k5]
    v = st.v[k2:k5]
    # vorticity at cell centres from the C-grid winds
    um = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vm = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(vm, dx, axis=2) - cp.gradient(um, dx, axis=1))   # cyclonic +
    wm = 0.5 * (st.w[k2:k5] + st.w[k2 + 1:k5 + 1])
    return cp.maximum((wm * zeta * dz).sum(axis=0), 0.0)


def updraft_helicity_03(patch):
    """0-3 km updraft helicity (m2/s2): the sum of w x vertical vorticity x dz over updrafts, (ny, nx) -- the
    low-level mesocyclone (nest.uh03_peak, the tornado track generator's UH points)."""
    import cupy as cp
    st, env = patch.state, patch.env
    dx = env.grid.dx
    k3 = max(int(np.searchsorted(env.z_h, 3000.0)), 2)
    u = 0.5 * (st.u[:k3, :, 1:] + st.u[:k3, :, :-1])
    v = 0.5 * (st.v[:k3, 1:, :] + st.v[:k3, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1))   # cyclonic +
    w = cp.maximum(0.5 * (st.w[:k3] + st.w[1:k3 + 1]), 0.0)
    dz = cp.asarray(np.diff(np.asarray(env.z_w))[:k3], dtype=cp.float32)[:, None, None]
    return (w * zeta * dz).sum(axis=0)


UH_POINT_MIN = 25.0        # m2/s2 of 2-5 km UH: a storm's UH maximum worth a point on its UH track
UH_POINT_R = 10000.0       # m: one point per storm within this; its 0-3 km UH and wind are the maxima within it
UH_POINT_MAX = 24          # points per patch and sample at most (the strongest)
UH_POINT_EDGE = 8          # cells from a patch edge with no points (edge-relaxation noise)


def uh_points(patch, uh, wind):
    """The patch's storms on their UH tracks now: [(x, y, 2-5 km UH, 0-3 km UH, lowest-level wind m/s)] at each
    local maximum of the 2-5 km UH ``uh`` of UH_POINT_MIN or more (ground m), strongest first."""
    import cupy as cp
    from cupyx.scipy.ndimage import maximum_filter
    dx = patch.env.grid.dx
    n = max(1, int(round(UH_POINT_R / dx)))
    size = 2 * n + 1
    peak = (uh >= UH_POINT_MIN) & (uh == maximum_filter(uh, size=size, mode="constant"))
    e = UH_POINT_EDGE
    peak[:e], peak[-e:], peak[:, :e], peak[:, -e:] = False, False, False, False
    jj, ii = cp.nonzero(peak)
    if not len(jj):
        return []
    order = cp.argsort(-uh[jj, ii])[:UH_POINT_MAX]
    jj, ii = jj[order], ii[order]
    uh03 = maximum_filter(updraft_helicity_03(patch), size=size, mode="constant")
    wmax = maximum_filter(wind, size=size, mode="constant")
    got = cp.asnumpy(cp.stack([ii.astype(cp.float32), jj.astype(cp.float32), uh[jj, ii], uh03[jj, ii],
                               wmax[jj, ii]]))
    x0, y0 = patch.world_x0(), patch.world_y0()
    return [(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dx, float(a), float(b), float(c)) for i, j, a, b, c in got.T]


def low_wind(patch):
    """Lowest-level ground-relative wind speed (m/s) and the cell-centre grid-relative winds."""
    import cupy as cp
    st = patch.state
    u0 = 0.5 * (st.u[0, :, 1:] + st.u[0, :, :-1])
    v0 = 0.5 * (st.v[0, 1:, :] + st.v[0, :-1, :])
    mx, my = patch.env.motion
    return cp.sqrt((u0 + mx) ** 2 + (v0 + my) ** 2), u0, v0


def wind_at_height(patch, height=1000.0):
    """Cell-centred, ground-relative horizontal winds, interpolated on mass heights."""
    env, st = patch.env, patch.state
    zh = env.z_h
    k = int(np.clip(np.searchsorted(zh, height) - 1, 0, len(zh) - 2))
    weight = float(np.clip((height - zh[k]) / (zh[k + 1] - zh[k]), 0.0, 1.0))
    u = (0.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1 - weight)
         + 0.5 * (st.u[k + 1, :, 1:] + st.u[k + 1, :, :-1]) * weight)
    v = (0.5 * (st.v[k, 1:, :] + st.v[k, :-1, :]) * (1 - weight)
         + 0.5 * (st.v[k + 1, 1:, :] + st.v[k + 1, :-1, :]) * weight)
    return u + env.motion[0], v + env.motion[1]


def horizontal_radial_velocity(patch, u, v, radar, proj):
    """Horizontal wind away from a radar, with the sweep sampler's bearing convention.

    The great-circle direction at each cell is rotated into Lambert grid axes.
    No beam elevation, fall speed, reflectivity threshold, or velocity folding is applied.
    """
    import cupy as cp
    from .geo import R_EARTH

    dx = patch.env.grid.dx
    x = patch.world_x0() + (cp.arange(patch.rect.nx, dtype=cp.float64) + .5) * dx
    y = patch.world_y0() + (cp.arange(patch.rect.ny, dtype=cp.float64)[:, None] + .5) * dx
    sign = 1.0 if proj.n > 0 else -1.0
    rho = sign * cp.hypot(x, proj.rho0 - y)
    th = cp.arctan2(sign * x, sign * (proj.rho0 - y))
    lat = 2 * cp.arctan((R_EARTH * proj.F / rho) ** (1.0 / proj.n)) - np.pi / 2
    lon = np.radians(proj.lon0) + th / proj.n
    lat0, lon0 = np.radians(radar.lat), np.radians(radar.lon)
    dlon = lon0 - lon
    bearing = cp.arctan2(cp.sin(dlon) * np.cos(lat0),
                        cp.cos(lat) * np.sin(lat0) - cp.sin(lat) * np.cos(lat0) * cp.cos(dlon)) + np.pi
    azg = bearing - th
    valid = cp.hypot(x - radar.x, y - radar.y) > 1.e-6
    return u * cp.sin(azg) + v * cp.cos(azg), valid


def swath_codes(patch):
    """One patch's part of the run-max swaths now: ({"uhtrack": codes, "windtrack": codes}, the
    2-5 km UH itself and the lowest-level wind, on the GPU)."""
    uh = updraft_helicity(patch)
    wind = low_wind(patch)[0]
    return _host_products({"uhtrack": _encode_device(uh, "uhtrack"),
                           "windtrack": _encode_device(wind, "windtrack")}), uh, wind


ECHO_TOP_DBZ = 18.0           # the NEXRAD echo-tops threshold (18.3 dBZ there)


def echo_tops(dbz, zh, thresh: float = ECHO_TOP_DBZ):
    """Echo tops: the height (m, the model levels' own) of the highest ``thresh`` dBZ in each column of
    ``dbz`` (nz, ny, nx) on the levels ``zh`` (nz), read between the top level that has it and the one
    above; and where a column has any: (top (ny, nx), has (ny, nx))."""
    import cupy as cp
    nz = dbz.shape[0]
    z = cp.asarray(np.asarray(zh, np.float32))
    echo = dbz >= thresh
    has = echo.any(axis=0)
    k = (nz - 1 - cp.argmax(echo[::-1], axis=0))[None]             # the highest level with echo
    ka = cp.minimum(k + 1, nz - 1)
    d0 = cp.take_along_axis(dbz, k, axis=0)[0]
    d1 = cp.maximum(cp.take_along_axis(dbz, ka, axis=0)[0], -30.0)  # no echo above: as -30, not the scheme's floor
    z0, z1 = z[k[0]], z[ka[0]]
    f = cp.clip((d0 - thresh) / cp.maximum(d0 - d1, 1e-3), 0.0, 1.0)
    return cp.where(has, z0 + f * (z1 - z0), 0.0), has


def patch_products(patch, fields=None, *, radars=(), proj=None, only=None) -> dict:
    """{name: uint8 (ny, nx)} for one patch.  ``fields`` (radar.PatchRadarFields)
    supplies the ArWen reflectivity if it is already computed.  Radial velocity
    uses ``vel1km@ICAO`` keys for each supplied radar; ``proj`` is its Lambert map.
    ``only``: just these products (hurricane cheap mode, CHEAP_PRODUCTS), the others not computed; without
    ``fields`` their reflectivity is the scheme's own (radar.model_reflectivity), not the radars' fields.
    """
    import cupy as cp
    from .radar import PatchRadarFields, model_reflectivity

    env, st = patch.env, patch.state
    want = (lambda name: True) if only is None else only.__contains__
    out = {}
    mrms = proj is not None and any(want(n) for n in ("mrmsref", "mrmsbase", "mrmsvel"))
    if want("cref") or want("ref1km") or want("reflow") or want("etops") or mrms:
        if fields is not None and fields.patch_id == patch.id and fields.nx == patch.rect.nx:
            dbz = fields.dbz
        else:
            dbz = PatchRadarFields(patch).dbz if only is None else model_reflectivity(patch)
        if want("cref"):
            composite = dbz.max(axis=0)
            out["cref"] = _encode_device(composite, "cref", composite > -30)
        zh = env.z_h
        k1 = int(np.clip(np.searchsorted(zh, 1000.0) - 1, 0, len(zh) - 2))
        t1 = float((1000.0 - zh[k1]) / (zh[k1 + 1] - zh[k1]))
        if want("ref1km"):
            d1 = dbz[k1] * (1 - t1) + dbz[k1 + 1] * t1
            out["ref1km"] = _encode_device(d1, "ref1km", d1 > -30)
        if want("reflow"):
            out["reflow"] = _encode_device(dbz[0], "reflow", dbz[0] > -30)
        if want("etops"):
            top, has = echo_tops(dbz, zh)
            out["etops"] = _encode_device(top / 1000.0, "etops", has)
    if mrms:
        from . import mrms as M
        for name, (val, mask) in M.fields(patch, dbz, proj, {n for n in M.NAMES if want(n)}).items():
            out[name] = _encode_device(val, name, mask)
    if want("thp"):
        out["thp"] = _encode_device(st.thp[0], "thp")
    if want("wmax"):
        out["wmax"] = _encode_device(cp.maximum(st.w.max(axis=0), 0.0), "wmax")
    if want("uh25"):
        out["uh25"] = _encode_device(updraft_helicity(patch), "uh25")
    dx = env.grid.dx
    if want("wspd") or want("vort"):
        wspd, u0, v0 = low_wind(patch)
        if want("wspd"):
            out["wspd"] = _encode_device(wspd, "wspd")
    if want("wspd1km") or (radars and want("vel1km")):
        u1, v1 = wind_at_height(patch)
        if want("wspd1km"):
            out["wspd1km"] = _encode_device(cp.sqrt(u1 ** 2 + v1 ** 2), "wspd1km")
        for radar in (radars if want("vel1km") else ()):
            radial, valid = horizontal_radial_velocity(patch, u1, v1, radar, proj)
            out[f"vel1km@{radar.icao.upper()}"] = _encode_device(radial, "vel1km", valid)
    if want("vort"):
        z0 = cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0)
        out["vort"] = _encode_device(z0, "vort")
    from . import hurricane
    # the simulated IR satellite in every run (its anvils, overshooting tops and cold rings), not only hurricanes
    if want("ir"):
        try:
            out["ir"] = _encode_device(hurricane.ir_brightness(patch), "ir")
        except Exception:                                # a state without what it needs: no IR, never no frame
            log.debug("no IR for patch %s", patch.id, exc_info=True)
    ocean = getattr(env, "ocean", None)
    if ocean is not None:
        if want("sst"):
            sst, water = ocean.maps(patch, env.clock)
            out["sst"] = _encode_device(sst - 273.15, "sst", water)
        if want("slp"):
            out["slp"] = _encode_device(hurricane.surface_pressure(env, st) / 100.0, "slp")
        if want("wind10"):
            out["wind10"] = _encode_device(hurricane.ten_metre_wind(env, st), "wind10")
    return _host_products(out)


def pack_frame_product(t: float, name: str, patches: list, codec=None) -> bytes:
    """Binary payload: u32 header length, JSON header, then each patch's codes.
    ``patches``: list of (rect_json, uint8 array); ``codec``: (scale, offset, units), else CODECS[name]'s."""
    import json
    header = {"t": t, "product": name, "codec": codec or CODECS[name][:3], "patches": []}
    blobs = []
    off = 0
    for meta, arr in patches:
        m = dict(meta)
        m["offset"] = off
        header["patches"].append(m)
        b = np.ascontiguousarray(arr).tobytes()
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode()
    pad = (-(4 + len(hj))) % 4
    return len(hj + b" " * pad).to_bytes(4, "little") + hj + b" " * pad + b"".join(blobs)


def compress(b: bytes) -> bytes:
    return zlib.compress(b, 1)

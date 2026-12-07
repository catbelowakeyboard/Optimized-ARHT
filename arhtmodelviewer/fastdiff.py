"""Fast diffusion (EngineOptions.fast_diffusion, the Setup tab's "Fast diffusion", settings engine.fast_diffusion):
WRF's horizontal Smagorinsky stress divergence for w in two passes, about 10x faster than gpuwm's wrf_smag_hd_w
(6.0 -> 0.6 ms on the 850 km hurricane domain, ~9 % of a step).  Ported from the Hurricane Sandbox fork (gpuwm
2.9.11); gpuwm 2.9.2's wrf_smag_hd_w is the same source, and 2.9.2 routes w through it in every mode.

gpuwm's kernel evaluates, at every w point, wrf_tau13 / wrf_tau23 at 20 faces -- the two horizontal differences and
the four-point averages above and below -- each recomputing densities, K and the deformation from the winds, mostly
the faces its neighbours evaluate too.  Pass 1 (hdw_tau_faces) writes every tau13 / tau23 face once; pass 2
(hdw_from_faces) is gpuwm's own expression reading them, its sums in the same order, compiled from gpuwm's smag2d
source with its diffusion options.

NOT bit-identical, and cannot be: gpuwm compiles its diffusion with FMA contraction on (gpuwm.numerics
effective_options drops --fmad=false), so the compiler rounds the same formula differently in different code.  Every
stored face equals gpuwm's to the bit; the tendency differs in the last bits (median 3 ulp).  Against the model's own
noise floor, 600 steps after a 1e-6 nudge of theta' the cyclone moved 2.7 kt from the unnudged run, the two-pass
run 0.3 kt (fork measurement; OARHT's storm-run comparison is in docs/speed-pass.md).  Hence its own switch.

u and v (same switch, 2026-11-08): gpuwm's wrf_smag_hd_u / wrf_smag_hd_v evaluate, at every u or v point, the
density x K factor of tau11 / tau22 at up to 10 mass points and the four-point corner averages of tau12 at up to 10
corners (40 densities, each a division).  Pass 1 (fd_factors) writes (-rho)*K at every mass point and
(-rhoavg)*kavg at every corner once, for u and v both; pass 2 is gpuwm's own kernel text (taken from its smag2d
source at load, only the stress helpers renamed to read the factors).  1.10 -> 0.52 ms (u), 1.04 -> 0.46 ms (v)
on the default 160 x 160 x 50 patch.  The factors equal gpuwm's to the bit; the tendencies differ in the last bit
the same way (a computed product and a loaded one contract differently).  Only with gpuwm's default diffusion build
(GPUWM_WRF_EXACT_C_DIFFUSION, which those helpers' plain products belong to); otherwise, or if gpuwm's source no
longer has the expected shape, u and v stay on gpuwm's kernels.

CPU backend (on since 2026-12-07): its kernels are compiled without FMA contraction, so there the two passes give
gpuwm's numbers to the bit (a 150 km run, 20 steps: all 72 state fields identical with the switch on and off).
"""
import re

import numpy as np

_SRC = r"""
#define HDW_T13(k, j, i) t13[((SmagIndex)(k) * ny + (j)) * (nx + 1) + (i)]
#define HDW_T23(k, j, i) t23[((SmagIndex)(k) * (ny + 1) + (j)) * nx + (i)]

extern "C" __global__
void hdw_tau_faces(WRF_SMAG_GRID_ARGS, const real* km, real* t13, real* t23,
                   int nz, int ny, int nx, int phb3d,
                   int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (k > nz) return;
    WRF_SMAG_MAKE_GRID;
    if (j < ny && i <= nx) HDW_T13(k, j, i) = wrf_tau13(q, km, k, j, i);
    if (j <= ny && i < nx) HDW_T23(k, j, i) = wrf_tau23(q, km, k, j, i);
}

extern "C" __global__
void hdw_from_faces(WRF_SMAG_GRID_ARGS, const real* t13, const real* t23, real* tend,
                    int nz, int ny, int nx, int phb3d,
                    int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1 || kw == 0 || kw == nz) return;
    WRF_SMAG_MAKE_GRID;
    int ii = wrf_ix(q, i), jj = wrf_iy(q, j);
    real map = msft[(SmagIndex)jj * nx + ii];
    real zx_w = 0.5f * (wrf_zx(q, kw, j, i) + wrf_zx(q, kw, j, i + 1));
    real zy_w = 0.5f * (wrf_zy(q, kw, j, i) + wrf_zy(q, kw, j + 1, i));
    real rz = wrf_rdz(q, kw, j, i);
    real divh = map * rdx * (HDW_T13(kw, j, i + 1)
                              - HDW_T13(kw, j, i))
              + map * rdy * (HDW_T23(kw, j + 1, i)
                              - HDW_T23(kw, j, i));
#ifdef GPUWM_WRF_EXACT_C_DIFFUSION
    real m13 = 0.25f*(HDW_T13(kw+1,j,i+1)+HDW_T13(kw+1,j,i)+HDW_T13(kw,j,i+1)+HDW_T13(kw,j,i));
    real m13m = 0.25f*(HDW_T13(kw,j,i+1)+HDW_T13(kw,j,i)+HDW_T13(kw-1,j,i+1)+HDW_T13(kw-1,j,i));
    real m23 = 0.25f*(HDW_T23(kw+1,j+1,i)+HDW_T23(kw+1,j,i)+HDW_T23(kw,j+1,i)+HDW_T23(kw,j,i));
    real m23m = 0.25f*(HDW_T23(kw,j+1,i)+HDW_T23(kw,j,i)+HDW_T23(kw-1,j+1,i)+HDW_T23(kw-1,j,i));
#else
    real m13 = 0.25f * (HDW_T13(kw, j, i) + HDW_T13(kw, j, i + 1) + HDW_T13(kw + 1, j, i) + HDW_T13(kw + 1, j, i + 1));
    real m13m = 0.25f * (HDW_T13(kw - 1, j, i) + HDW_T13(kw - 1, j, i + 1) + HDW_T13(kw, j, i) + HDW_T13(kw, j, i + 1));
    real m23 = 0.25f * (HDW_T23(kw, j, i) + HDW_T23(kw, j + 1, i) + HDW_T23(kw + 1, j, i) + HDW_T23(kw + 1, j + 1, i));
    real m23m = 0.25f * (HDW_T23(kw - 1, j, i) + HDW_T23(kw - 1, j + 1, i) + HDW_T23(kw, j, i) + HDW_T23(kw, j + 1, i));
#endif
    real divz = map * rz * (zx_w * (m13
                                     - m13m)
                           + zy_w * (m23
                                     - m23m));
    tend[I3(kw, j, i, ny, nx)] += G / (dn[kw] * rz) * (divh - divz);
}
"""

# u and v: pass 1, and the helpers gpuwm's renamed kernel text calls.  f: (-rho)*K on the mass points (nz, ny, nx),
# then (-rhoavg)*kavg on the raw corners (nz, ny+1, nx+1) -- gpuwm's wrf_tau11 / wrf_tau12 products, the same text.
_UV_SRC = r"""
#define FD_N ((SmagIndex)q.nz * q.ny * q.nx)
#define FD_C(k, j, i) (FD_N + ((SmagIndex)(k) * (q.ny + 1) + (j)) * (q.nx + 1) + (i))

extern "C" __global__
void fd_factors(WRF_SMAG_GRID_ARGS, const real* km, real* f,
                int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i > nx || j > ny || k >= nz) return;
    WRF_SMAG_MAKE_GRID;
    if (j < ny && i < nx) f[I3(k, j, i, ny, nx)] = -wrf_rho(q, k, j, i) * wrf_k(q, km, k, j, i);
    real rhoavg = 0.25f * (wrf_rho(q, k, j, i)
                            + wrf_rho(q, k, j, i - 1)
                            + wrf_rho(q, k, j - 1, i - 1)
                            + wrf_rho(q, k, j - 1, i));
    real kavg = 0.25f * (wrf_k(q, km, k, j, i)
                          + wrf_k(q, km, k, j, i - 1)
                          + wrf_k(q, km, k, j - 1, i - 1)
                          + wrf_k(q, km, k, j - 1, i));
    f[FD_C(k, j, i)] = -rhoavg * kavg;
}

__device__ __forceinline__
real fd_tau11(const WrfSmagGrid& q, const real* f, const real* d, int k, int j, int i)
{
    return f[I3(k, wrf_iy(q, j), wrf_ix(q, i), q.ny, q.nx)] * wrf_d(q, d, k, j, i);
}

__device__ __forceinline__
real fd_tau22(const WrfSmagGrid& q, const real* f, const real* d, int k, int j, int i)
{
    return f[I3(k, wrf_iy(q, j), wrf_ix(q, i), q.ny, q.nx)] * wrf_d(q, d, k, j, i);
}

__device__ __forceinline__
real fd_tau12(const WrfSmagGrid& q, const real* f, const real* d, int k, int j, int i)
{
    return f[FD_C(k, j, i)] * wrf_d(q, d, k, j, i);
}
"""
# gpuwm's functions taken for pass 2 (their text, renamed) and the renames
_UV_TAKE = (r"real wrf_tau11_uavg\(", r"real wrf_tau12_uavg\(", r"real wrf_tau12_vavg\(", r"real wrf_tau22_vavg\(",
            r"void wrf_smag_hd_u\(", r"void wrf_smag_hd_v\(")
_UV_RENAME = (("wrf_tau11_uavg", "fd_tau11_uavg"), ("wrf_tau12_uavg", "fd_tau12_uavg"),
              ("wrf_tau12_vavg", "fd_tau12_vavg"), ("wrf_tau22_vavg", "fd_tau22_vavg"),
              ("wrf_tau11(", "fd_tau11("), ("wrf_tau12(", "fd_tau12("), ("wrf_tau22(", "fd_tau22("),
              ("wrf_smag_hd_u(", "fd_smag_hd_u("), ("wrf_smag_hd_v(", "fd_smag_hd_v("))


def _function_text(src: str, pattern: str) -> str:
    """One function of ``src``: from the blank line before its signature through its closing brace."""
    m = re.search(pattern, src)
    if m is None:
        raise ValueError(f"gpuwm's smag2d source has no {pattern}")
    start = src.rfind("\n\n", 0, m.start()) + 2
    depth, i = 0, src.index("{", m.end())
    while True:
        depth += (src[i] == "{") - (src[i] == "}")
        i += 1
        if depth == 0:
            return src[start:i] + "\n"


def uv_source(src: str) -> str:
    """Pass 1 and pass 2 for u and v from gpuwm's smag2d source text (ValueError if it lacks the functions)."""
    out = "".join(_function_text(src, p) for p in _UV_TAKE)
    for a, b in _UV_RENAME:
        out = out.replace(a, b)
    return _UV_SRC + out


_MODULE = None
_UV = False            # the module has the u / v kernels


def _module():
    global _MODULE, _UV
    if _MODULE is None:
        from gpuwm.core import kernels as K
        from gpuwm.wrf_exact import ENABLED, DIFFUSION_ENABLED, effective_options
        options = K.DIFFUSION_OPTIONS
        if not DIFFUSION_ENABLED:
            options = tuple(o for o in options if "DGPUWM_WRF_EXACT_C_DIFFUSION" not in o)
        if ENABLED:
            options = effective_options(options)
        src = K.module_source("smag2d")
        cut = src.rindex("#undef WRF_SMAG_MAKE_GRID")         # the source drops its macros at its end
        extra = ""
        # the renamed helpers are the EXACT_C_DIFFUSION branch's plain products (the other branches fuse factor and
        # deformation in one call and would read the factors as K)
        if any(o.startswith("-DGPUWM_WRF_EXACT_C_DIFFUSION") for o in options) and not ENABLED:
            try:
                extra = uv_source(src)
            except ValueError:
                extra = ""
        _MODULE = K.compile_diffusion_source(src[:cut] + _SRC + extra + src[cut:],
                                             f"{K.MODULE_KEY_ROOT}:smag2d+hdw_two_pass" + ("+uv" if extra else ""),
                                             options)
        _UV = bool(extra)
    return _MODULE


_ORIGINAL = None


def enable(on: bool) -> None:
    """Route gpuwm's launch_wrf_smag2d_hd w case through the two passes (on) or back to gpuwm's kernel (off).  For the
    whole process: Engine sets it from its options when it is built."""
    global _ORIGINAL
    from gpuwm.core import dycore as D
    if _ORIGINAL is None:
        _ORIGINAL = D.launch_wrf_smag2d_hd
    D.launch_wrf_smag2d_hd = _launch if on else _ORIGINAL


def enabled() -> bool:
    from gpuwm.core import dycore as D
    return D.launch_wrf_smag2d_hd is _launch


def _launch_uv(state, cfg, f, xk, tend, *, stagger, time_t, deformation):
    """u ("x") or v ("y"): the factors (pass 1), then gpuwm's renamed kernel reading them.  gpuwm launches u then v
    with the same K before anything changes the density or K (dycore._compute_wrf_smag_tendencies), so v takes u's
    factors when its K buffer, time level and model time are u's; otherwise it makes its own."""
    import cupy as cp
    from gpuwm.core import dycore as D
    m = _module()
    nz, ny, nx = xk.shape
    n = nz * ny * nx + nz * (ny + 1) * (nx + 1)
    fac = getattr(state, "_hduv_factors", None)
    if fac is None or fac.size != n:
        fac = state._hduv_factors = cp.empty(n, cp.float32)      # ~8 B a cell, kept with the state
        state._hduv_for = None
    common = D._wrf_smag_grid_args(state, cfg, time_t=time_t)
    tail = [np.int32(nz), np.int32(ny), np.int32(nx), np.int32(state.phb.ndim == 3),
            np.int32(D._boundary_x(cfg)), np.int32(D._boundary_y(cfg))]
    tpb = D._TPB
    made_for = (xk.data.ptr, xk.shape, bool(time_t), float(getattr(state, "elapsed_seconds", 0.0) or 0.0))
    if stagger == "x" or getattr(state, "_hduv_for", None) != made_for:
        m.get_function("fd_factors")(((nx + 1 + tpb - 1) // tpb, ny + 1, nz), (tpb, 1, 1),
                                     tuple(common + [xk, fac] + tail))
    state._hduv_for = made_for if stagger == "x" else None      # v uses them once, right after u
    d11, d22, d12 = deformation
    nlev, nys, nxs = f.shape
    m.get_function("fd_smag_hd_u" if stagger == "x" else "fd_smag_hd_v")(
        ((nxs + tpb - 1) // tpb, nys, nlev), (tpb, 1, 1),
        tuple(common + [fac, d11 if stagger == "x" else d22, d12, tend] + tail))


def _launch(state, cfg, f, xk, tend, *, stagger, time_t, full_theta=False, deformation=None):
    if stagger in ("x", "y") and deformation is not None:
        _module()
        if _UV:
            return _launch_uv(state, cfg, f, xk, tend, stagger=stagger, time_t=time_t, deformation=deformation)
    if stagger != "z":
        return _ORIGINAL(state, cfg, f, xk, tend, stagger=stagger, time_t=time_t, full_theta=full_theta,
                         deformation=deformation)
    import cupy as cp
    from gpuwm.core import dycore as D
    nz, ny, nx = xk.shape
    bufs = getattr(state, "_hdw_faces", None)
    if bufs is None or bufs[0].shape != (nz + 1, ny, nx + 1):
        # the two face volumes (~8 B a cell), kept with the state and sized again when it changes shape
        bufs = (cp.empty((nz + 1, ny, nx + 1), cp.float32), cp.empty((nz + 1, ny + 1, nx), cp.float32))
        state._hdw_faces = bufs
    t13, t23 = bufs
    common = D._wrf_smag_grid_args(state, cfg, time_t=time_t)
    tail = [np.int32(nz), np.int32(ny), np.int32(nx), np.int32(state.phb.ndim == 3),
            np.int32(D._boundary_x(cfg)), np.int32(D._boundary_y(cfg))]
    m = _module()
    tpb = D._TPB
    m.get_function("hdw_tau_faces")(((nx + 1 + tpb - 1) // tpb, ny + 1, nz + 1), (tpb, 1, 1),
                                    tuple(common + [xk, t13, t23] + tail))
    nlev, nys, nxs = f.shape
    m.get_function("hdw_from_faces")(((nxs + tpb - 1) // tpb, nys, nlev), (tpb, 1, 1),
                                     tuple(common + [t13, t23, tend] + tail))

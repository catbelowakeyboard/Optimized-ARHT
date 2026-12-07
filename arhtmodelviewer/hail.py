"""Hail size, up to giant hail (the user, 2026-11-18: "Now what about making giant hail storms").

The warnings read a storm's hail from its 0-3 km peak reflectivity (warnings_auto.HAIL), which stops at baseball
(2.75 in) at 70 dBZ.  Giant hail (4 in and up) comes from a strong, wide updraft through the hail growth zone
(about -10 to -30 C) that holds stones up long enough to grow (Kumjian and Lombardo 2020; Lin and Kumjian 2022).
Three measures, each what something real would show:

* MESH, the radar's maximum expected size of hail (Witt et al. 1998, the WSR-88D hail algorithm): reflectivity
  above the freezing level, weighted toward the -20 C level, integrated into the severe hail index SHI;
  MESH = 2.54 SHI^0.5 mm.  The model's rimed ice reads hot aloft (Thompson's graupel 66-69 dBZ in most storms), so
  MESH alone would make every storm a giant hail storm; it is only believed as far as ...
* ... the updraft can hold the stones up: the largest stone whose fall speed (a hard sphere, rho 900, C_d 0.6 in the
  air of the hail growth zone) is the strongest updraft there, x W_RES (a 1 km grid's peak updrafts are ~20 % weak:
  Bryan et al. 2003).  Golf ball needs ~40 m/s, baseball ~50, softball ~61 (effective, in the air at ~7 km).
* A scheme with its own hail category (Milbrandt-Yau, NSSL: qh, nh): the largest stone at the ground, from the
  exponential spectrum its mass and number give -- the size where fewer than N_MIN stones per m3 are bigger
  (Milbrandt and Yau 2006's maximum hail size).  Also believed only as far as the updraft holds it.

storm_size takes the largest of the old 0-3 km reading, MESH (capped by the updraft) and the scheme's hail (capped
the same way), snapped down to the NWS's sizes.
"""
from __future__ import annotations

import math

import numpy as np

T_HGZ = (243.15, 263.15)      # K: the hail growth zone, -30 .. -10 C
RHO_ICE = 900.0               # kg/m3: hail
CD = 0.6                      # a hailstone's drag coefficient
G = 9.81
W_RES = 1.2                   # x the model's peak updraft (1 km grids under-resolve it)
N_MIN = 1.0e-4                # per m3: the scheme's largest stone is where fewer are bigger
GROUND_Z = 1000.0             # m: the scheme's hail is read below this
MM_IN = 25.4
# NWS hail sizes (in) and names, smallest first
SIZES = ((0.50, "half inch"), (0.75, "penny size"), (1.00, "quarter size"), (1.25, "half dollar size"),
         (1.50, "ping pong ball size"), (1.75, "golf ball size"), (2.00, "hen egg size"), (2.50, "tennis ball size"),
         (2.75, "baseball size"), (3.00, "tea cup size"), (4.00, "softball size"), (4.50, "grapefruit size"),
         (5.00, "five inch"), (6.00, "six inch"), (7.00, "seven inch"), (8.00, "eight inch"))
NAMES = dict(SIZES)


def snap(inch: float) -> float:
    """The NWS size at or below ``inch`` (0 under half an inch)."""
    return max((s for s, _ in SIZES if inch + 1e-9 >= s), default=0.0)


def name(inch: float) -> str:
    return NAMES.get(inch, f"{inch:.2f} inch")


def updraft_size(w: float, rho_air: float) -> float:
    """in: the largest hailstone an updraft of w m/s (the model's, x W_RES) holds up in air of rho_air kg/m3."""
    v = max(float(w), 0.0) * W_RES
    d = v * v * 3.0 * CD * rho_air / (4.0 * G * RHO_ICE)          # m: v_t = sqrt(4 g D rho_i / (3 C_d rho_a))
    return d * 1000.0 / MM_IN


def levels(T_prof, z_h):
    """From a temperature profile (K) on heights z_h (m): the 0 C and -20 C heights (m) and the hail growth zone's
    level mask (-10 .. -30 C)."""
    T = np.asarray(T_prof, dtype=np.float64)
    z = np.asarray(z_h, dtype=np.float64)

    def height(tk):
        k = np.nonzero(T <= tk)[0]
        if len(k) == 0:
            return float(z[-1])
        k = int(k[0])
        if k == 0:
            return float(z[0])
        f = (T[k - 1] - tk) / max(T[k - 1] - T[k], 1e-6)
        return float(z[k - 1] + f * (z[k] - z[k - 1]))

    hgz = (T >= T_HGZ[0]) & (T <= T_HGZ[1])
    return height(273.15), height(253.15), hgz


def mesh_mm(dbz, z_h, h0: float, h20: float, xp=np):
    """MESH (mm) of each column of ``dbz`` (nz, ...) on heights z_h (m), the 0 C and -20 C heights h0, h20 (Witt et
    al. 1998)."""
    z = np.asarray(z_h, dtype=np.float64)
    zw = np.concatenate(([z[0] - 0.5 * (z[1] - z[0])], 0.5 * (z[1:] + z[:-1]), [z[-1] + 0.5 * (z[-1] - z[-2])]))
    dz = np.diff(zw)
    wt = np.clip((z - h0) / max(h20 - h0, 1.0), 0.0, 1.0)
    keep = wt > 0.0
    if not keep.any():
        return xp.zeros(dbz.shape[1:], dtype=xp.float32)
    k = np.nonzero(keep)[0]
    Z = dbz[k[0]:k[-1] + 1].astype(xp.float32)
    wz = xp.clip((Z - 40.0) / 10.0, 0.0, 1.0)
    E = 5.0e-6 * 10.0 ** (0.084 * xp.minimum(Z, 75.0)) * wz
    col = xp.asarray((wt * dz)[k[0]:k[-1] + 1], dtype=xp.float32).reshape((-1,) + (1,) * (Z.ndim - 1))
    shi = 0.1 * (E * col).sum(axis=0)
    return 2.54 * xp.sqrt(xp.maximum(shi, 0.0))


def scheme_dmax(qh, nh, rho, z_h, xp=np):
    """m: the largest hailstone at the ground (below GROUND_Z) of each column, from a scheme's hail mass qh (kg/kg)
    and number nh (/kg) as an exponential spectrum: D where fewer than N_MIN per m3 are bigger."""
    k1 = max(int(np.searchsorted(np.asarray(z_h), GROUND_Z)), 1)
    q = xp.maximum(qh[:k1], 0.0)
    n = xp.maximum(nh[:k1], 0.0)
    Nt = rho[:k1] * n                                              # per m3
    lam = xp.cbrt(math.pi * RHO_ICE * n / xp.maximum(q, 1.0e-12))   # 1/m
    d = xp.where((q > 1.0e-6) & (Nt > N_MIN), xp.log(xp.maximum(Nt, N_MIN) / N_MIN) / xp.maximum(lam, 1.0e-3), 0.0)
    return d.max(axis=0).astype(xp.float32)


def storm_size(old_in: float, mesh: float | None, w_hgz: float | None, rho_hgz: float,
               scheme_m: float | None = None) -> float:
    """in, snapped to an NWS size: the largest of the old 0-3 km reading (``old_in``), MESH (mm) and the scheme's
    hail at the ground (m), each of the last two no bigger than the updraft in the hail growth zone holds up."""
    best = float(old_in)
    if w_hgz is not None and w_hgz > 0.0:
        cap = updraft_size(w_hgz, rho_hgz)
        if mesh is not None:
            best = max(best, min(float(mesh) / MM_IN, cap))
        if scheme_m is not None:
            best = max(best, min(float(scheme_m) * 1000.0 / MM_IN, cap))
    return snap(best) if best >= 0.5 else 0.0

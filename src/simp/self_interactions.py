"""Self-interaction transfer cross sections for a Yukawa potential."""

from __future__ import annotations

from math import pi, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn, spherical_yn

from simp.parameters import ModelParams


def _radial_rhs(x: float, y: np.ndarray, ell: int, alpha_over_v: float, r_over_v: float) -> list[float]:
    centrifugal = ell * (ell + 1.0) / x**2
    potential = alpha_over_v * np.exp(-r_over_v * x) / x
    return [y[1], -(1.0 + potential - centrifugal) * y[0]]


def phase_shift_yukawa(
    params: ModelParams,
    v: float,
    ell: int,
    *,
    x_min: float = 1.0e-4,
    x_max: float | None = None,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
    method: str = "DOP853",
) -> float:
    """Return the partial-wave phase shift for the attractive Yukawa potential.

    The integration variable is ``x = k r_phys`` with the project convention
    ``k = p = M v``.  This is the same momentum convention used by the
    Sommerfeld solver, where ``v`` is the single-particle velocity and
    ``v_rel = 2 v``.
    """
    if v <= 0.0:
        raise ValueError("v must be positive")
    if ell < 0:
        raise ValueError("ell must be non-negative")
    if x_min <= 0.0:
        raise ValueError("x_min must be positive")
    if params.M <= 0.0 or params.mphi < 0.0:
        raise ValueError("masses must be physical")

    r_over_v = params.r / v
    alpha_over_v = params.alpha / v
    if x_max is None:
        x_max = max(80.0, 30.0 * v / max(params.r, 1.0e-12), 4.0 * (ell + 1.0))
    if x_max <= x_min:
        raise ValueError("x_max must exceed x_min")

    u0 = x_min ** (ell + 1)
    up0 = (ell + 1) * x_min**ell
    sol = solve_ivp(
        lambda x, y: _radial_rhs(x, y, ell, alpha_over_v, r_over_v),
        (x_min, x_max),
        [u0, up0],
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"phase-shift integration failed: {sol.message}")

    x = float(sol.t[-1])
    u = float(sol.y[0, -1])
    up = float(sol.y[1, -1])

    j = spherical_jn(ell, x)
    jp = spherical_jn(ell, x, derivative=True)
    y = spherical_yn(ell, x)
    yp = spherical_yn(ell, x, derivative=True)

    F = x * j
    Fp = j + x * jp
    G = -x * y
    Gp = -(y + x * yp)

    # Match u = A [F cos(delta) + G sin(delta)].
    num = u * Fp - up * F
    den = up * G - u * Gp
    return float(np.arctan2(num, den))


def sigma_transfer_yukawa(
    params: ModelParams,
    v: float,
    *,
    lmax: int | None = None,
    tolerance: float = 1.0e-4,
    max_lmax: int = 80,
    **phase_kwargs: object,
) -> float:
    """Return the distinguishable-particle transfer cross section in GeV^-2."""
    if v <= 0.0:
        raise ValueError("v must be positive")
    if params.alpha == 0.0:
        return 0.0
    k = params.M * v
    if k <= 0.0:
        raise ValueError("k must be positive")

    if lmax is None:
        lmax = int(max(4, min(max_lmax, np.ceil(6.0 + 2.0 * params.alpha / v + 2.0 * v / max(params.r, 1.0e-12)))))
    if lmax < 1:
        raise ValueError("lmax must be at least 1")
    if lmax > max_lmax:
        lmax = max_lmax

    deltas = [phase_shift_yukawa(params, v, ell, **phase_kwargs) for ell in range(lmax + 1)]
    total = 0.0
    for ell in range(lmax):
        term = (ell + 1.0) * np.sin(deltas[ell + 1] - deltas[ell]) ** 2
        total += float(term)
        if ell > 4 and lmax is None and term < tolerance * max(total, 1.0e-300):
            break
    return float(4.0 * pi * total / k**2)


def sigma_transfer_yukawa_born(params: ModelParams, v: float) -> float:
    """Born-limit transfer cross section in GeV^-2, using v_rel=2v."""
    if v <= 0.0:
        raise ValueError("v must be positive")
    vrel = 2.0 * v
    beta = params.M**2 * vrel**2 / params.mphi**2
    bracket = np.log1p(beta) - beta / (1.0 + beta)
    return float(8.0 * pi * params.alpha**2 / (params.M**2 * vrel**4) * bracket)

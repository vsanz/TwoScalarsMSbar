"""Numerical Sommerfeld factors for a Yukawa potential."""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi

import numpy as np
from scipy.integrate import solve_ivp

from simp.parameters import ModelParams

EULER_GAMMA = 0.5772156649015329


@dataclass(frozen=True)
class SommerfeldSolution:
    """Diagnostic output from the Yukawa shooting solve."""

    S: float
    initial_slope: complex
    h0: complex
    x_min: float
    x_max: float


@dataclass(frozen=True)
class FullEnhancement:
    """Standard and contact-resummed Sommerfeld enhancement factors."""

    S_standard: float
    denominator: float
    S_full: float

    def __iter__(self):
        yield self.S_standard
        yield self.denominator
        yield self.S_full


def _default_x_max(params: ModelParams, v: float) -> float:
    """Notebook-compatible default dimensionless matching radius."""
    return 10.0


def _yukawa_rhs(
    x: float, y: np.ndarray, alpha_over_v: float, r_over_v: float
) -> list[complex]:
    potential_term = alpha_over_v * np.exp(-r_over_v * x) / x
    return [y[1], -(1.0 + potential_term) * y[0]]


def solve_sommerfeld_yukawa(
    params: ModelParams,
    v: float,
    *,
    x_min: float = 1.0e-8,
    x_max: float | None = None,
    rtol: float = 1.0e-8,
    atol: float = 1.0e-10,
    method: str = "DOP853",
) -> SommerfeldSolution:
    """Solve the s-wave Yukawa problem by shooting from the origin.

    The integration variable is ``x = p r`` with ``p = M v``.  For the
    attractive Yukawa potential ``V(r) = -alpha exp(-mphi r) / r``, the
    dimensionless equation is

        g_xx + [1 + alpha exp(-(mphi / p) x) / (v x)] g = 0.

    We impose ``g(x_min)=1`` and determine ``g_x(x_min)`` by shooting onto the
    outgoing-wave condition ``g_x(x_max)=i g(x_max)``.  The returned Sommerfeld
    factor is ``S = Im[g_r'(0)] / p = Im[g_x'(0)]``.
    """
    if params.M <= 0.0:
        raise ValueError("M must be positive")
    if params.mphi < 0.0:
        raise ValueError("mphi must be non-negative")
    if v <= 0.0:
        raise ValueError("v must be positive")
    if x_min <= 0.0:
        raise ValueError("x_min must be positive")

    if x_max is None:
        x_max = _default_x_max(params, v)
    if x_max <= x_min:
        raise ValueError("x_max must be larger than x_min")

    r_over_v = params.r / v
    alpha_over_v = params.alpha / v

    def rhs(x: float, y: np.ndarray) -> list[complex]:
        return _yukawa_rhs(x, y, alpha_over_v, r_over_v)

    sol_value = solve_ivp(
        rhs,
        (x_min, x_max),
        np.array([1.0 + 0.0j, 0.0 + 0.0j]),
        method=method,
        rtol=rtol,
        atol=atol,
    )
    sol_slope = solve_ivp(
        rhs,
        (x_min, x_max),
        np.array([0.0 + 0.0j, 1.0 + 0.0j]),
        method=method,
        rtol=rtol,
        atol=atol,
    )

    if not sol_value.success:
        raise RuntimeError(f"value-basis integration failed: {sol_value.message}")
    if not sol_slope.success:
        raise RuntimeError(f"slope-basis integration failed: {sol_slope.message}")

    value_boundary = sol_value.y[1, -1] - 1.0j * sol_value.y[0, -1]
    slope_boundary = sol_slope.y[1, -1] - 1.0j * sol_slope.y[0, -1]
    initial_slope = -value_boundary / slope_boundary
    h0 = v * initial_slope + params.alpha * (log(x_min / v) + 1.0)

    return SommerfeldSolution(
        S=float(initial_slope.imag),
        initial_slope=complex(initial_slope),
        h0=complex(h0),
        x_min=x_min,
        x_max=x_max,
    )


def sommerfeld_factor_yukawa(params: ModelParams, v: float, **kwargs: object) -> float:
    """Return the s-wave Yukawa Sommerfeld factor S(v)."""
    return solve_sommerfeld_yukawa(params, v, **kwargs).S


def contact_coupling_u_msbar(params: ModelParams) -> complex:
    """Short-distance contact coupling u(mu) used in the MSbar resummation."""
    r = params.r
    m_squared = params.M**2
    amplitude = (
        params.lambda_m
        + 2.0 * params.kappa**2 / (m_squared * (r**2 - 2.0))
        - 3.0 * params.kappa * params.lambda_3 / (m_squared * (r**2 - 4.0))
    )
    re_u = 0.5 * (
        6.0 * params.lambda_h / m_squared
        + (params.kappa**2 / params.M**4) / (4.0 - r**2)
    )
    im_u = -0.5 * np.sqrt(1.0 - r**2) * amplitude**2 / (4.0 * pi * m_squared)
    return complex(re_u, im_u)


def G_MSbar_zero_E(
    params: ModelParams,
    v: float,
    *,
    solution: SommerfeldSolution | None = None,
    **kwargs: object,
) -> complex:
    """Return G_MSbar(0; E) for E = M v^2.

    This follows the notebook decomposition
    ``G_MSbar = M^2/(4 pi) * (h0 + l(mu))`` with
    ``l(mu) = alpha/2 * (-1 + 2 gamma_E + 2 log(mu/M))``.
    """
    if params.mu <= 0.0:
        raise ValueError("mu must be positive")

    if solution is None:
        solution = solve_sommerfeld_yukawa(params, v, **kwargs)

    subtraction = 0.5 * params.alpha * (
        -1.0 + 2.0 * EULER_GAMMA + 2.0 * log(params.mu / params.M)
    )
    return params.M**2 * (solution.h0 + subtraction) / (4.0 * pi)


def full_enhancement(
    params: ModelParams,
    v: float,
    *,
    u_override: complex | None = None,
    **kwargs: object,
) -> FullEnhancement:
    """Return standard and contact-resummed Sommerfeld factors."""
    solution = solve_sommerfeld_yukawa(params, v, **kwargs)
    G_msbar = G_MSbar_zero_E(params, v, solution=solution)
    u_msbar = contact_coupling_u_msbar(params) if u_override is None else u_override
    denominator = abs(1.0 + u_msbar * G_msbar) ** 2
    return FullEnhancement(
        S_standard=solution.S,
        denominator=float(denominator),
        S_full=solution.S / denominator,
    )

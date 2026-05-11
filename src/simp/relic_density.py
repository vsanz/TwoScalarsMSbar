"""Relic-density estimates for scalar dark matter.

All masses are in GeV and annihilation rates are in GeV^-2.  The Boltzmann
solver evolves the yield ``Y = n / s`` as a function of ``x = M / T``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt

from scipy.integrate import solve_ivp
from scipy.special import kn

from simp.parameters import ModelParams
from simp.thermal_average import thermal_average_sigma_v
from simp.tree_level import sigma_ann_v_tree

PLANCK_MASS_GEV = 1.2209e19
ENTROPY_TODAY_CM3 = 2891.2
RHO_CRIT_OVER_H2_GEV_CM3 = 1.05375e-5


@dataclass(frozen=True)
class RelicDensityResult:
    """Diagnostic output from the relic-density calculation."""

    omega_h2: float
    y_infinity: float
    x_initial: float
    x_final: float
    mode: str


def entropy_density(params: ModelParams, x: float, g_star_s: float = 106.75) -> float:
    """Entropy density ``s(T)`` in GeV^3."""
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    temperature = params.M / x
    return (2.0 * pi**2 / 45.0) * g_star_s * temperature**3


def hubble_rate(params: ModelParams, x: float, g_star: float = 106.75) -> float:
    """Radiation-dominated Hubble rate ``H(T)`` in GeV."""
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    temperature = params.M / x
    return 1.66 * sqrt(g_star) * temperature**2 / PLANCK_MASS_GEV


def equilibrium_yield(params: ModelParams, x: float, g_dm: float = 1.0, g_star_s: float = 106.75) -> float:
    """Equilibrium yield for one real scalar degree of freedom by default."""
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    return 45.0 * g_dm * x**2 * kn(2, x) / (4.0 * pi**4 * g_star_s)


def omega_h2_from_yield(params: ModelParams, y_infinity: float) -> float:
    """Convert an asymptotic yield to ``Omega h^2``."""
    if y_infinity < 0.0:
        raise ValueError("y_infinity must be non-negative")
    return params.M * ENTROPY_TODAY_CM3 * y_infinity / RHO_CRIT_OVER_H2_GEV_CM3


def relic_density_freezeout_approx(
    params: ModelParams,
    mode: str = "tree",
    *,
    x_f: float = 25.0,
    g_star: float = 106.75,
    **thermal_kwargs: object,
) -> float:
    """Approximate freeze-out estimate using ``<sigma v>(x_f)``.

    The default ``x_f=25`` is intentionally fixed for this first approximation.
    """
    if x_f <= 0.0:
        raise ValueError("x_f must be positive")
    sigma_v = thermal_average_sigma_v(params, x_f, mode=mode, **thermal_kwargs)
    if sigma_v <= 0.0:
        raise ValueError("<sigma v> must be positive")
    return 1.07e9 * x_f / (sqrt(g_star) * PLANCK_MASS_GEV * sigma_v)


def solve_boltzmann_yield(
    params: ModelParams,
    mode: str = "tree",
    *,
    x_initial: float = 1.0,
    x_final: float = 1000.0,
    g_dm: float = 1.0,
    g_star: float = 106.75,
    g_star_s: float = 106.75,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-14,
    method: str = "Radau",
    **thermal_kwargs: object,
) -> RelicDensityResult:
    """Integrate ``dY/dx = -s <sigma v> /(H x) (Y^2 - Yeq^2)``."""
    if x_initial <= 0.0:
        raise ValueError("x_initial must be positive")
    if x_final <= x_initial:
        raise ValueError("x_final must be larger than x_initial")

    if mode == "tree":
        sigma_v_tree = sigma_ann_v_tree(params)

        def averaged_sigma(x: float) -> float:
            return sigma_v_tree

    else:
        sigma_cache: dict[float, float] = {}

        def averaged_sigma(x: float) -> float:
            key = round(float(x), 8)
            if key not in sigma_cache:
                sigma_cache[key] = thermal_average_sigma_v(
                    params,
                    float(x),
                    mode=mode,
                    **thermal_kwargs,
                )
            return sigma_cache[key]

    def rhs(x: float, y: list[float]) -> list[float]:
        y_eq = equilibrium_yield(params, x, g_dm=g_dm, g_star_s=g_star_s)
        prefactor = entropy_density(params, x, g_star_s=g_star_s) * averaged_sigma(x)
        prefactor /= hubble_rate(params, x, g_star=g_star) * x
        return [-prefactor * (y[0] ** 2 - y_eq**2)]

    y0 = [equilibrium_yield(params, x_initial, g_dm=g_dm, g_star_s=g_star_s)]
    solution = solve_ivp(
        rhs,
        (x_initial, x_final),
        y0,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Boltzmann integration failed: {solution.message}")

    y_infinity = max(float(solution.y[0, -1]), 0.0)
    return RelicDensityResult(
        omega_h2=omega_h2_from_yield(params, y_infinity),
        y_infinity=y_infinity,
        x_initial=x_initial,
        x_final=x_final,
        mode=mode,
    )


def relic_density_boltzmann(params: ModelParams, mode: str = "tree", **kwargs: object) -> float:
    """Return ``Omega h^2`` from the full Boltzmann integration."""
    return solve_boltzmann_yield(params, mode=mode, **kwargs).omega_h2

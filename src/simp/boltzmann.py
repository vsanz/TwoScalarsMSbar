"""Boltzmann relic density solver for scalar dark matter.

This module solves the Boltzmann equation for the comoving number
yield and computes the present-day relic density, using the model
conventions in the ``simp`` package.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.special import kn

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa
from simp.tree_level import sigma_ann_v_tree

MPL = 1.2209e19  # GeV
S0 = 2891.2  # cm^-3
RHO_CRIT_OVER_H2 = 1.05375e-5  # GeV cm^-3
GCHI = 1.0


def sigma_v_mode(params: ModelParams, v: float, mode: str) -> float:
    """Return sigma_ann * v_rel for the requested annihilation mode."""
    if v <= 0.0:
        raise ValueError("v must be positive")

    tree_rate = sigma_ann_v_tree(params)
    if mode == "tree":
        return tree_rate
    if mode == "standard":
        return tree_rate * sommerfeld_factor_yukawa(params, v)
    if mode == "full":
        return tree_rate * full_enhancement(params, v).S_full

    raise ValueError("mode must be one of 'tree', 'standard', or 'full'")


def thermal_average_sigma_v(
    params: ModelParams,
    x: float,
    mode: str = "tree",
    *,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-5,
    limit: int = 100,
) -> float:
    """Thermally average sigma_ann * v_rel at x = M / T.

    The integration variable is changed to ``y = sqrt(x) v`` to improve
    numerical stability over the freeze-out range.
    """
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    if y_max <= 0.0:
        raise ValueError("y_max must be positive")
    if mode not in {"tree", "standard", "full"}:
        raise ValueError("mode must be one of 'tree', 'standard', or 'full'")
    if limit < 1:
        raise ValueError("limit must be positive")

    inv_sqrt_x = 1.0 / sqrt(x)
    tree_rate = sigma_ann_v_tree(params)

    def rate(v: float) -> float:
        if mode == "tree":
            return tree_rate
        if mode == "standard":
            return tree_rate * sommerfeld_factor_yukawa(params, v)
        return tree_rate * full_enhancement(params, v).S_full

    def integrand(y: float) -> float:
        if y == 0.0:
            return 0.0
        v = y * inv_sqrt_x
        return y**2 * exp(-y**2) * rate(v)

    integral, _ = quad(
        integrand,
        0.0,
        float(y_max),
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )
    return 4.0 * integral / sqrt(pi)


def _thermal_average_grid_point(
    args: tuple[ModelParams, float, str, float, float, float, int],
) -> float:
    params, x, mode, y_max, epsabs, epsrel, limit = args
    return thermal_average_sigma_v(
        params,
        x,
        mode,
        y_max=y_max,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )


def precompute_thermal_average_grid(
    params: ModelParams,
    mode: str,
    x_grid: np.ndarray,
    *,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-5,
    limit: int = 100,
    n_workers: int | None = None,
) -> np.ndarray:
    """Compute <sigma v_rel>(x) on a fixed x grid."""
    if mode == "tree":
        return np.full_like(x_grid, sigma_ann_v_tree(params), dtype=float)

    tasks = [
        (params, float(x), mode, y_max, epsabs, epsrel, limit)
        for x in x_grid
    ]
    if n_workers is not None and n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return np.array(list(pool.map(_thermal_average_grid_point, tasks)), dtype=float)

    return np.array(
        [
            _thermal_average_grid_point(task)
            for task in tasks
        ],
        dtype=float,
    )


def _s_of_T(T: float, gstar_s: float) -> float:
    # Constant gstar_s is a first pass; replace with temperature-dependent
    # tables here when those inputs are available.
    return 2.0 * pi**2 / 45.0 * gstar_s * T**3


def _H_of_T(T: float, gstar: float) -> float:
    # Constant gstar is a first pass; replace with temperature-dependent
    # tables here when those inputs are available.
    return sqrt(4.0 * pi**3 * gstar / 45.0) * T**2 / MPL


def _Yeq(x: float, gstar_s: float) -> float:
    return 45.0 / (4.0 * pi**4) * (GCHI / gstar_s) * x**2 * kn(2, x)


def solve_boltzmann_relic(
    params: ModelParams,
    mode: str = "tree",
    x_initial: float = 1.0,
    x_final: float = 1e5,
    n_x_average: int = 160,
    gstar: float = 90.0,
    gstar_s: float = 90.0,
    rtol: float = 1e-6,
    atol: float = 1e-12,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-4,
    limit: int = 100,
    n_workers: int | None = None,
) -> dict[str, np.ndarray | float | str]:
    """Solve the Boltzmann equation for Y(x) and return relic quantities.

    The ODE is evolved in ``log(x)`` for numerical conditioning. This is
    equivalent to the requested equation, with ``dY/dlog(x) = x dY/dx``.
    """
    if x_initial <= 0.0:
        raise ValueError("x_initial must be positive")
    if x_final <= x_initial:
        raise ValueError("x_final must be larger than x_initial")
    if n_x_average < 2:
        raise ValueError("n_x_average must be at least 2")
    if mode not in {"tree", "standard", "full"}:
        raise ValueError("mode must be one of 'tree', 'standard', or 'full'")

    x_grid = np.logspace(np.log10(x_initial), np.log10(x_final), n_x_average)
    sigma_v_grid = precompute_thermal_average_grid(
        params,
        mode,
        x_grid,
        y_max=y_max,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
        n_workers=n_workers,
    )

    if np.any(sigma_v_grid <= 0.0) or not np.all(np.isfinite(sigma_v_grid)):
        raise RuntimeError("Thermal average produced invalid sigma_v values")

    log_x_grid = np.log(x_grid)
    log_sigma_interp = PchipInterpolator(
        log_x_grid,
        np.log(sigma_v_grid),
        extrapolate=True,
    )

    def interpolated_sigma_v(log_x: float) -> float:
        return float(np.exp(log_sigma_interp(log_x)))

    def rhs(log_x: float, Y: np.ndarray) -> list[float]:
        """RHS for dY/dlog(x)."""
        x = float(np.exp(log_x))
        sigma_v = interpolated_sigma_v(log_x)
        T = params.M / x
        s = _s_of_T(T, gstar_s)
        H = _H_of_T(T, gstar)
        Yeq_val = _Yeq(x, gstar_s)

        dY_dlogx = -s * sigma_v / H * (Y[0] ** 2 - Yeq_val**2)
        return [dY_dlogx]

    Y0 = _Yeq(x_initial, gstar_s)
    solution = solve_ivp(
        rhs,
        (log_x_grid[0], log_x_grid[-1]),
        [Y0],
        method="Radau",
        t_eval=log_x_grid,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    if not solution.success:
        raise RuntimeError(f"Boltzmann solver failed: {solution.message}")

    Y = solution.y[0]
    x_vals = np.exp(solution.t)
    Yeq_grid = np.array([_Yeq(x, gstar_s) for x in x_vals], dtype=float)

    sigma_v_out = np.array([interpolated_sigma_v(np.log(x)) for x in x_vals], dtype=float)

    Y_infinity = max(float(Y[-1]), 0.0)
    omega_h2 = float(params.M * S0 * Y_infinity / RHO_CRIT_OVER_H2)

    return {
        "x": x_vals,
        "Y": Y,
        "Yeq": Yeq_grid,
        "sigma_v_thermal": sigma_v_out,
        "Y_infinity": Y_infinity,
        "omega_h2": omega_h2,
    }

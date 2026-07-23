"""Boltzmann relic density solver for scalar dark matter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import exp, pi, sqrt
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.special import kn

from simp.gstar import SqrtGStarTable, load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa
from simp.tree_level import sigma_ann_v_tree

MPL = 1.2209e19  # GeV
S0 = 2891.2  # cm^-3
RHO_CRIT_OVER_H2 = 1.05375e-5  # GeV cm^-3
GCHI = 1.0


def _tree_rate(params: ModelParams, sigma_v_tree_input: float | None) -> float:
    tree_rate = sigma_ann_v_tree(params) if sigma_v_tree_input is None else sigma_v_tree_input
    if tree_rate <= 0.0:
        raise ValueError("sigma_v_tree_input must be positive")
    return float(tree_rate)


def sigma_v_mode(
    params: ModelParams,
    v: float,
    mode: str,
    *,
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
) -> float:
    """Return ``sigma_ann * v_rel`` for the requested annihilation mode."""
    if v <= 0.0:
        raise ValueError("v must be positive")

    tree_rate = _tree_rate(params, sigma_v_tree_input)
    if mode == "tree":
        return tree_rate
    if mode == "standard":
        return tree_rate * sommerfeld_factor_yukawa(params, v)
    if mode == "full":
        return tree_rate * full_enhancement(params, v, u_override=u_override).S_full

    raise ValueError("mode must be one of 'tree', 'standard', or 'full'")


def thermal_average_sigma_v(
    params: ModelParams,
    x: float,
    mode: str = "tree",
    *,
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-5,
    limit: int = 100,
) -> float:
    """Thermally average ``sigma_ann * v_rel`` at ``x = M / T``."""
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    if y_max <= 0.0:
        raise ValueError("y_max must be positive")
    if mode not in {"tree", "standard", "full"}:
        raise ValueError("mode must be one of 'tree', 'standard', or 'full'")
    if limit < 1:
        raise ValueError("limit must be positive")

    inv_sqrt_x = 1.0 / sqrt(x)
    tree_rate = _tree_rate(params, sigma_v_tree_input)

    def rate(v: float) -> float:
        if mode == "tree":
            return tree_rate
        if mode == "standard":
            return tree_rate * sommerfeld_factor_yukawa(params, v)
        return tree_rate * full_enhancement(params, v, u_override=u_override).S_full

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
    args: tuple[
        ModelParams,
        float,
        str,
        float | None,
        complex | None,
        float,
        float,
        float,
        int,
    ],
) -> float:
    params, x, mode, sigma_v_tree_input, u_override, y_max, epsabs, epsrel, limit = args
    return thermal_average_sigma_v(
        params,
        x,
        mode,
        sigma_v_tree_input=sigma_v_tree_input,
        u_override=u_override,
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
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-5,
    limit: int = 100,
    n_workers: int | None = None,
) -> np.ndarray:
    """Compute ``<sigma v_rel>(x)`` on a fixed ``x`` grid."""
    if mode == "tree":
        return np.full_like(x_grid, _tree_rate(params, sigma_v_tree_input), dtype=float)

    tasks = [
        (params, float(x), mode, sigma_v_tree_input, u_override, y_max, epsabs, epsrel, limit)
        for x in x_grid
    ]
    if n_workers is not None and n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            return np.array(list(pool.map(_thermal_average_grid_point, tasks)), dtype=float)

    return np.array([_thermal_average_grid_point(task) for task in tasks], dtype=float)


def _Yeq(x: float, gstar_s: float) -> float:
    return 45.0 / (4.0 * pi**4) * (GCHI / gstar_s) * x**2 * kn(2, x)


def _constant_sqrt_gstar(gstar: float, gstar_s: float) -> float:
    if gstar <= 0.0:
        raise ValueError("gstar must be positive")
    if gstar_s <= 0.0:
        raise ValueError("gstar_s must be positive")
    return gstar_s / sqrt(gstar)


def _gstar_functions(
    *,
    gstar_mode: str,
    gstar: float,
    gstar_s: float,
    sqrt_gstar_table: str | Path | None,
    use_table_heff_for_yeq: bool,
) -> tuple[
    Callable[[float], float],
    Callable[[float], float],
    SqrtGStarTable | None,
]:
    if gstar_mode == "constant":
        constant = _constant_sqrt_gstar(gstar, gstar_s)

        def sqrt_gstar_of_T(_: float) -> float:
            return constant

        def gstar_s_of_T(_: float) -> float:
            return gstar_s

        return sqrt_gstar_of_T, gstar_s_of_T, None

    if gstar_mode == "table":
        if sqrt_gstar_table is None:
            raise ValueError("sqrt_gstar_table is required when gstar_mode='table'")
        table = load_sqrt_gstar_table(sqrt_gstar_table)

        def sqrt_gstar_of_T(temperature: float) -> float:
            return float(table.sqrt_gstar_at(temperature))

        if use_table_heff_for_yeq:
            if table.heff is None:
                raise ValueError(
                    f"{table.path} does not provide a heff column for Yeq evaluation"
                )

            def gstar_s_of_T(temperature: float) -> float:
                return float(table.heff_at(temperature))

        else:

            def gstar_s_of_T(_: float) -> float:
                return gstar_s

        return sqrt_gstar_of_T, gstar_s_of_T, table

    raise ValueError("gstar_mode must be either 'constant' or 'table'")


def solve_boltzmann_from_sigma_grid(
    params: ModelParams,
    x_grid: np.ndarray,
    sigma_v_grid: np.ndarray,
    gstar: float = 90.0,
    gstar_s: float = 90.0,
    gstar_mode: str = "constant",
    sqrt_gstar_table: str | Path | None = None,
    use_table_heff_for_yeq: bool = False,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-12,
) -> dict[str, np.ndarray | float | str]:
    """Solve the Boltzmann equation from a precomputed thermal-average grid."""
    x_grid = np.asarray(x_grid, dtype=float)
    sigma_v_grid = np.asarray(sigma_v_grid, dtype=float)
    if x_grid.ndim != 1 or sigma_v_grid.ndim != 1:
        raise ValueError("x_grid and sigma_v_grid must be one-dimensional arrays")
    if x_grid.size != sigma_v_grid.size:
        raise ValueError("x_grid and sigma_v_grid must have the same length")
    if x_grid.size < 2:
        raise ValueError("x_grid must contain at least two points")
    if np.any(x_grid <= 0.0):
        raise ValueError("x_grid must be strictly positive")
    if not np.all(np.diff(x_grid) > 0.0):
        raise ValueError("x_grid must be strictly increasing")
    if np.any(sigma_v_grid <= 0.0) or not np.all(np.isfinite(sigma_v_grid)):
        raise RuntimeError("Thermal average produced invalid sigma_v values")

    sqrt_gstar_of_T, gstar_s_of_T, table = _gstar_functions(
        gstar_mode=gstar_mode,
        gstar=gstar,
        gstar_s=gstar_s,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
    )

    log_x_grid = np.log(x_grid)
    log_sigma_interp = PchipInterpolator(
        log_x_grid,
        np.log(sigma_v_grid),
        extrapolate=True,
    )

    prefactor_constant = sqrt(pi / 45.0) * MPL * params.M

    def interpolated_sigma_v(log_x: float) -> float:
        return float(np.exp(log_sigma_interp(log_x)))

    def rhs(log_x: float, logY: np.ndarray) -> list[float]:
        x = float(np.exp(log_x))
        T = params.M / x
        sigma_v = interpolated_sigma_v(log_x)
        sqrt_gstar = sqrt_gstar_of_T(T)
        gstar_s_local = gstar_s_of_T(T)
        Yeq_val = _Yeq(x, gstar_s_local)
        Y_value = float(np.exp(logY[0]))
        dlogY_dlogx = -prefactor_constant * sqrt_gstar * sigma_v / x
        dlogY_dlogx *= Y_value - (Yeq_val**2 / max(Y_value, 1.0e-300))
        return [dlogY_dlogx]

    x_initial = float(x_grid[0])
    Y0 = _Yeq(x_initial, gstar_s_of_T(params.M / x_initial))
    logY0 = np.log(max(Y0, 1.0e-300))
    solution = None
    selected_method = ""
    selected_rtol = rtol
    selected_atol = atol
    last_message = ""
    for method_name, rtol_value, atol_value in (
        ("Radau", rtol, atol),
        ("BDF", rtol, atol),
        ("LSODA", rtol, atol),
        ("RK45", max(rtol, 5.0e-5), max(atol, 1.0e-10)),
        ("BDF", max(rtol, 5.0e-5), max(atol, 1.0e-10)),
    ):
        candidate = solve_ivp(
            rhs,
            (log_x_grid[0], log_x_grid[-1]),
            [logY0],
            method=method_name,
            t_eval=log_x_grid,
            rtol=rtol_value,
            atol=atol_value,
            dense_output=False,
        )
        if candidate.success:
            solution = candidate
            selected_method = method_name
            selected_rtol = rtol_value
            selected_atol = atol_value
            break
        last_message = candidate.message
    if solution is None:
        raise RuntimeError(f"Boltzmann solver failed: {last_message}")

    Y = np.exp(solution.y[0])
    x_vals = np.exp(solution.t)
    temperatures = params.M / x_vals
    gstar_s_vals = np.array([gstar_s_of_T(float(T)) for T in temperatures], dtype=float)
    Yeq_grid = np.array([_Yeq(float(x), float(gs)) for x, gs in zip(x_vals, gstar_s_vals)], dtype=float)
    sigma_v_out = np.array([interpolated_sigma_v(np.log(float(x))) for x in x_vals], dtype=float)
    sqrt_gstar_vals = np.array([sqrt_gstar_of_T(float(T)) for T in temperatures], dtype=float)
    coefficient = prefactor_constant * sqrt_gstar_vals * sigma_v_out / x_vals
    safe_Y = np.maximum(Y, 1.0e-300)
    dlogY_dlogx = -coefficient * (Y - (Yeq_grid**2 / safe_Y))
    gamma_ann_over_H = coefficient * Y

    Y_infinity = max(float(Y[-1]), 0.0)
    omega_h2 = float(params.M * S0 * Y_infinity / RHO_CRIT_OVER_H2)

    return {
        "x": x_vals,
        "temperature": temperatures,
        "Y": Y,
        "Yeq": Yeq_grid,
        "sigma_v_thermal": sigma_v_out,
        "sqrt_gstar": sqrt_gstar_vals,
        "gstar_s_yeq": gstar_s_vals,
        "dlogY_dlogx": dlogY_dlogx,
        "gamma_ann_over_H": gamma_ann_over_H,
        "Y_infinity": Y_infinity,
        "omega_h2": omega_h2,
        "gstar_mode": gstar_mode,
        "sqrt_gstar_table": "" if table is None else str(table.path),
        "ode_method": selected_method,
        "ode_rtol": float(selected_rtol),
        "ode_atol": float(selected_atol),
    }


def solve_boltzmann_relic(
    params: ModelParams,
    mode: str = "tree",
    x_initial: float = 1.0,
    x_final: float = 1e5,
    n_x_average: int = 160,
    gstar: float = 90.0,
    gstar_s: float = 90.0,
    gstar_mode: str = "constant",
    sqrt_gstar_table: str | Path | None = None,
    use_table_heff_for_yeq: bool = False,
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-12,
    y_max: float = 8.0,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-4,
    limit: int = 100,
    n_workers: int | None = None,
) -> dict[str, np.ndarray | float | str]:
    """Solve the Boltzmann equation for ``Y(x)`` and return relic quantities.

    The evolution variable is ``log(x)``. For ``gstar_mode='table'``, the
    Boltzmann prefactor uses the tabulated ``sqrt(gstar)(T)`` directly while
    the default equilibrium-yield treatment keeps ``gstar_s`` fixed unless
    ``use_table_heff_for_yeq=True`` is requested explicitly.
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
        sigma_v_tree_input=sigma_v_tree_input,
        u_override=u_override,
        y_max=y_max,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
        n_workers=n_workers,
    )
    return solve_boltzmann_from_sigma_grid(
        params,
        x_grid,
        sigma_v_grid,
        gstar=gstar,
        gstar_s=gstar_s,
        gstar_mode=gstar_mode,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        rtol=rtol,
        atol=atol,
    )

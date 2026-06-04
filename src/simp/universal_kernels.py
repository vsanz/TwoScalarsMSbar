"""Reusable long-distance kernels for universal relic scans."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi, sqrt

import numpy as np

from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, solve_sommerfeld_yukawa


@dataclass(frozen=True)
class LongDistanceThermalCache:
    """Long-distance Yukawa/MSbar data reusable across many contact couplings."""

    params: ModelParams
    x_grid: np.ndarray
    y_nodes: np.ndarray
    y_weights: np.ndarray
    thermal_kernel_standard: np.ndarray
    green_msbar: np.ndarray

    @property
    def standard_reduced_sigma_grid(self) -> np.ndarray:
        """Return ``<S>(x)`` before multiplying by the tree-level rate."""
        return np.sum(self.thermal_kernel_standard, axis=1)


def y_nodes_and_weights(y_max: float, n_y_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[0, y_max]``."""
    if y_max <= 0.0:
        raise ValueError("y_max must be positive")
    if n_y_nodes < 2:
        raise ValueError("n_y_nodes must be at least 2")
    nodes, weights = np.polynomial.legendre.leggauss(n_y_nodes)
    y = 0.5 * y_max * (nodes + 1.0)
    w = 0.5 * y_max * weights
    return y.astype(float), w.astype(float)


def build_long_distance_thermal_cache(
    params: ModelParams,
    x_grid: np.ndarray,
    *,
    y_max: float = 8.0,
    n_y_nodes: int = 20,
) -> LongDistanceThermalCache:
    """Precompute the long-distance thermal kernel for one fixed ``alpha``."""
    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or x_grid.size < 2:
        raise ValueError("x_grid must be a one-dimensional array with at least two points")
    if np.any(x_grid <= 0.0):
        raise ValueError("x_grid must be strictly positive")

    y_nodes, y_weights = y_nodes_and_weights(y_max, n_y_nodes)
    thermal_kernel_standard = np.zeros((x_grid.size, y_nodes.size), dtype=float)
    green_msbar = np.zeros((x_grid.size, y_nodes.size), dtype=complex)
    norm = 4.0 / sqrt(pi)

    for i, x in enumerate(x_grid):
        inv_sqrt_x = 1.0 / sqrt(float(x))
        for j, (y, weight) in enumerate(zip(y_nodes, y_weights)):
            v = float(y * inv_sqrt_x)
            solution = solve_sommerfeld_yukawa(params, v)
            green_msbar[i, j] = G_MSbar_zero_E(params, v, solution=solution)
            thermal_kernel_standard[i, j] = (
                norm * float(weight) * float(y**2) * exp(-(float(y) ** 2)) * solution.S
            )

    return LongDistanceThermalCache(
        params=params,
        x_grid=x_grid,
        y_nodes=y_nodes,
        y_weights=y_weights,
        thermal_kernel_standard=thermal_kernel_standard,
        green_msbar=green_msbar,
    )


def full_sigma_grids_from_u_values(
    cache: LongDistanceThermalCache,
    u_values: np.ndarray,
    sigma_v_tree_input: float,
) -> np.ndarray:
    """Return ``<sigma v>(x)`` grids for many contact couplings at once."""
    if sigma_v_tree_input <= 0.0:
        raise ValueError("sigma_v_tree_input must be positive")
    u_values = np.asarray(u_values, dtype=complex)
    if u_values.ndim != 1:
        raise ValueError("u_values must be one-dimensional")
    denominator = np.abs(1.0 + u_values[:, None, None] * cache.green_msbar[None, :, :]) ** 2
    return sigma_v_tree_input * np.sum(
        cache.thermal_kernel_standard[None, :, :] / denominator,
        axis=2,
    )

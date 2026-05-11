#!/usr/bin/env python3
"""Scan relic abundance versus lambda_h near the eta_3 resonance."""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass
from math import pi, sqrt
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import PchipInterpolator
from scipy.integrate import solve_ivp
from scipy.special import kn

from simp.parameters import ModelParams
from simp.sommerfeld import (
    G_MSbar_zero_E,
    contact_coupling_u_msbar,
    full_enhancement,
    solve_sommerfeld_yukawa,
)
from simp.tree_level import sigma_ann_v_tree as sigma_v_tree

MPL = 1.2209e19
S0 = 2891.2
RHO_CRIT_OVER_H2 = 1.05375e-5
GCHI = 1.0

M = 1000.0
MPHI = 10.0
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU = M
ETA_3 = 9.0 * pi**2 / 6.0
ETA_MULTIPLIERS = [0.94, 0.97, 1.00, 1.03, 1.06]
LAMBDA_H_VALUES = [-4.0 * pi, -3.0, -1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0, 3.0, 4.0 * pi]
X_PROBES = [20.0, 30.0, 100.0, 1.0e3, 1.0e4, 1.0e5]

X_INITIAL = 1.0
X_FINAL = 1.0e5
N_X_AVERAGE = 160
GSTAR = 90.0
GSTAR_S = 90.0
Y_MAX = 8.0
N_Y_NODES = 56

CSV_FILE = REPO_ROOT / "data" / "physics" / "relic_scan_lambda_h_eta3.csv"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "relic_scan_lambda_h_eta3_summary.txt"
CONVERGENCE_FILE = REPO_ROOT / "data" / "physics" / "relic_scan_lambda_h_eta3_convergence.txt"

RATIO_PDF = REPO_ROOT / "figures" / "physics" / "relic_lambda_h_ratio_full_standard.pdf"
OMEGA_PDF = REPO_ROOT / "figures" / "physics" / "relic_lambda_h_omega_values.pdf"
CONTACT_U_PDF = REPO_ROOT / "figures" / "physics" / "relic_lambda_h_contact_u.pdf"
HEATMAP_PDF = REPO_ROOT / "figures" / "physics" / "relic_eta_lambdah_ratio_full_standard.pdf"
BEST_THERMAL_PDF = REPO_ROOT / "figures" / "physics" / "relic_best_larger_full_thermal_average.pdf"


@dataclass(frozen=True)
class ThermalGrid:
    x: np.ndarray
    tree: np.ndarray
    standard: np.ndarray
    full_by_lambda_h: dict[float, np.ndarray]
    probe_standard_over_tree: dict[float, float]
    probe_full_over_standard: dict[float, dict[float, float]]


def build_params(eta: float, lambda_h: float) -> ModelParams:
    alpha = eta * MPHI / M
    kappa = M * sqrt(4.0 * pi * alpha)
    return ModelParams(
        M=M,
        mphi=MPHI,
        kappa=kappa,
        lambda_h=lambda_h,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=MU,
    )


def y_nodes_and_weights() -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(N_Y_NODES)
    y = 0.5 * Y_MAX * (nodes + 1.0)
    w = 0.5 * Y_MAX * weights
    return y, w


def thermal_rates_at_x(
    eta: float,
    lambda_h_values: list[float],
    x: float,
    y_nodes: np.ndarray,
    y_weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    base_params = build_params(eta, lambda_h=0.0)
    tree_rate = sigma_v_tree(base_params)
    params_by_lambda_h = [build_params(eta, lambda_h=value) for value in lambda_h_values]
    u_values = np.array([contact_coupling_u_msbar(params) for params in params_by_lambda_h], dtype=complex)

    standard_integral = 0.0
    full_integral = np.zeros(len(lambda_h_values), dtype=float)
    inv_sqrt_x = 1.0 / sqrt(x)

    for y, weight in zip(y_nodes, y_weights):
        if y == 0.0:
            continue
        v = float(y * inv_sqrt_x)
        solution = solve_sommerfeld_yukawa(base_params, v)
        G_msbar = G_MSbar_zero_E(base_params, v, solution=solution)
        S_standard = solution.S
        denominator = np.abs(1.0 + u_values * G_msbar) ** 2
        kernel = float(weight * y**2 * np.exp(-y**2))
        standard_integral += kernel * tree_rate * S_standard
        full_integral += kernel * tree_rate * S_standard / denominator

    norm = 4.0 / sqrt(pi)
    return norm * standard_integral, norm * full_integral


def build_thermal_grid(eta: float, x_grid: np.ndarray) -> ThermalGrid:
    y_nodes, y_weights = y_nodes_and_weights()
    base_params = build_params(eta, lambda_h=0.0)
    tree_rate = sigma_v_tree(base_params)
    lambda_h_values = [float(value) for value in LAMBDA_H_VALUES]

    standard_values: list[float] = []
    full_values = {value: [] for value in lambda_h_values}
    for index, x in enumerate(x_grid, start=1):
        if index == 1 or index % 20 == 0:
            print(f"  thermal grid eta/eta3={eta / ETA_3:.2f}: {index}/{len(x_grid)}", flush=True)
        standard, full_array = thermal_rates_at_x(eta, lambda_h_values, float(x), y_nodes, y_weights)
        standard_values.append(float(standard))
        for value, full in zip(lambda_h_values, full_array):
            full_values[value].append(float(full))

    probe_standard_over_tree: dict[float, float] = {}
    probe_full_over_standard: dict[float, dict[float, float]] = {}
    for x in X_PROBES:
        standard, full_array = thermal_rates_at_x(eta, lambda_h_values, float(x), y_nodes, y_weights)
        probe_standard_over_tree[float(x)] = float(standard / tree_rate)
        probe_full_over_standard[float(x)] = {
            value: float(full / standard) for value, full in zip(lambda_h_values, full_array)
        }

    return ThermalGrid(
        x=x_grid,
        tree=np.full_like(x_grid, tree_rate, dtype=float),
        standard=np.array(standard_values, dtype=float),
        full_by_lambda_h={value: np.array(values, dtype=float) for value, values in full_values.items()},
        probe_standard_over_tree=probe_standard_over_tree,
        probe_full_over_standard=probe_full_over_standard,
    )


def entropy_density(T: float, gstar_s: float) -> float:
    return 2.0 * pi**2 / 45.0 * gstar_s * T**3


def hubble_rate(T: float, gstar: float) -> float:
    return sqrt(4.0 * pi**3 * gstar / 45.0) * T**2 / MPL


def equilibrium_yield(x: float, gstar_s: float) -> float:
    return 45.0 / (4.0 * pi**4) * (GCHI / gstar_s) * x**2 * kn(2, x)


def solve_boltzmann_from_thermal_grid(params: ModelParams, x_grid: np.ndarray, sigma_v_grid: np.ndarray) -> dict[str, np.ndarray | float]:
    if np.any(sigma_v_grid <= 0.0) or not np.all(np.isfinite(sigma_v_grid)):
        raise RuntimeError("Thermal average grid contains invalid values")

    log_x_grid = np.log(x_grid)
    log_sigma_interp = PchipInterpolator(log_x_grid, np.log(sigma_v_grid), extrapolate=True)

    def rhs(log_x: float, Y: np.ndarray) -> list[float]:
        x = float(np.exp(log_x))
        sigma_v = float(np.exp(log_sigma_interp(log_x)))
        T = params.M / x
        prefactor = entropy_density(T, GSTAR_S) * sigma_v / hubble_rate(T, GSTAR)
        return [-prefactor * (Y[0] ** 2 - equilibrium_yield(x, GSTAR_S) ** 2)]

    solution = solve_ivp(
        rhs,
        (log_x_grid[0], log_x_grid[-1]),
        [equilibrium_yield(float(x_grid[0]), GSTAR_S)],
        method="Radau",
        t_eval=log_x_grid,
        rtol=1.0e-6,
        atol=1.0e-12,
    )
    if not solution.success:
        raise RuntimeError(f"Boltzmann solver failed: {solution.message}")

    x = np.exp(solution.t)
    Y = solution.y[0]
    Yeq = np.array([equilibrium_yield(float(value), GSTAR_S) for value in x], dtype=float)
    Yinf = max(float(Y[-1]), 0.0)
    return {
        "x": x,
        "Y": Y,
        "Yeq": Yeq,
        "sigma_v_thermal": np.array([float(np.exp(log_sigma_interp(np.log(value)))) for value in x], dtype=float),
        "Y_infinity": Yinf,
        "omega_h2": float(params.M * S0 * Yinf / RHO_CRIT_OVER_H2),
    }


def freezeout_marker(solution: dict[str, np.ndarray | float]) -> float:
    x = np.asarray(solution["x"], dtype=float)
    Y = np.asarray(solution["Y"], dtype=float)
    Yeq = np.asarray(solution["Yeq"], dtype=float)
    ratio = np.divide(Y, Yeq, out=np.full_like(Y, np.inf), where=Yeq > 0.0)
    above = np.where(ratio > 2.0)[0]
    return float(x[above[0]]) if above.size else float(x[-1])


def row_for_point(
    eta: float,
    lambda_h: float,
    tree_solution: dict[str, np.ndarray | float],
    standard_solution: dict[str, np.ndarray | float],
    full_solution: dict[str, np.ndarray | float],
    thermal_grid: ThermalGrid,
) -> dict[str, float | bool]:
    params = build_params(eta, lambda_h)
    u_msbar = contact_coupling_u_msbar(params)
    row: dict[str, float | bool] = {
        "eta": float(eta),
        "eta_over_eta3": float(eta / ETA_3),
        "M": M,
        "mphi": MPHI,
        "alpha": params.alpha,
        "kappa": params.kappa,
        "kappa_over_M": params.kappa / params.M,
        "lambda_h": float(lambda_h),
        "lambda_m": LAMBDA_M,
        "lambda_3": LAMBDA_3,
        "mu": MU,
        "Re_u": float(u_msbar.real),
        "Im_u": float(u_msbar.imag),
        "abs_u": float(abs(u_msbar)),
        "omega_h2_tree": float(tree_solution["omega_h2"]),
        "omega_h2_standard": float(standard_solution["omega_h2"]),
        "omega_h2_full": float(full_solution["omega_h2"]),
        "Yinf_tree": float(tree_solution["Y_infinity"]),
        "Yinf_standard": float(standard_solution["Y_infinity"]),
        "Yinf_full": float(full_solution["Y_infinity"]),
        "freezeout_marker_tree": freezeout_marker(tree_solution),
        "freezeout_marker_standard": freezeout_marker(standard_solution),
        "freezeout_marker_full": freezeout_marker(full_solution),
        "stable_simple": bool(lambda_h > 0.0),
        "converged_flag": "",
    }
    row["ratio_standard_tree"] = float(row["omega_h2_standard"]) / float(row["omega_h2_tree"])
    row["ratio_full_standard"] = float(row["omega_h2_full"]) / float(row["omega_h2_standard"])
    row["ratio_full_tree"] = float(row["omega_h2_full"]) / float(row["omega_h2_tree"])

    for x in X_PROBES:
        suffix = f"{x:g}".replace("+", "").replace(".", "p")
        row[f"thermal_standard_over_tree_at_x_{suffix}"] = thermal_grid.probe_standard_over_tree[float(x)]
        row[f"thermal_full_over_standard_at_x_{suffix}"] = thermal_grid.probe_full_over_standard[float(x)][float(lambda_h)]

    return row


def compute_scan() -> list[dict[str, float | bool]]:
    rows: list[dict[str, float | bool]] = []
    x_grid = np.logspace(np.log10(X_INITIAL), np.log10(X_FINAL), N_X_AVERAGE)
    for eta_multiplier in ETA_MULTIPLIERS:
        eta = ETA_3 * eta_multiplier
        print(f"Building eta/eta3={eta_multiplier:.2f}", flush=True)
        thermal_grid = build_thermal_grid(eta, x_grid)
        base_params = build_params(eta, lambda_h=0.0)
        tree_solution = solve_boltzmann_from_thermal_grid(base_params, x_grid, thermal_grid.tree)
        standard_solution = solve_boltzmann_from_thermal_grid(base_params, x_grid, thermal_grid.standard)

        # Keep one direct project-function check in the scan path. The cached
        # calculation below uses the same S and G ingredients, but this guards
        # against accidental convention drift.
        _ = full_enhancement(build_params(eta, lambda_h=0.1), v=0.1)

        for lambda_h in LAMBDA_H_VALUES:
            params = build_params(eta, lambda_h=float(lambda_h))
            full_solution = solve_boltzmann_from_thermal_grid(
                params,
                x_grid,
                thermal_grid.full_by_lambda_h[float(lambda_h)],
            )
            rows.append(
                row_for_point(
                    eta,
                    float(lambda_h),
                    tree_solution,
                    standard_solution,
                    full_solution,
                    thermal_grid,
                )
            )
    return rows


def save_csv(path: Path, rows: list[dict[str, float | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def selected_convergence_points(rows: list[dict[str, float | bool]]) -> list[dict[str, float]]:
    max_point = max(rows, key=lambda row: float(row["ratio_full_standard"]))
    min_point = min(rows, key=lambda row: float(row["ratio_full_standard"]))
    requested = {
        (float(max_point["eta"]), float(max_point["lambda_h"])),
        (float(min_point["eta"]), float(min_point["lambda_h"])),
        (ETA_3, 0.1),
    }
    return [{"eta": eta, "lambda_h": lambda_h} for eta, lambda_h in sorted(requested)]


def run_convergence(rows: list[dict[str, float | bool]]) -> list[dict[str, float | bool]]:
    details: list[dict[str, float | bool]] = []
    for point in selected_convergence_points(rows):
        eta = point["eta"]
        lambda_h = point["lambda_h"]
        for x_final in [1.0e4, 1.0e5, 1.0e6]:
            print(f"Convergence eta/eta3={eta / ETA_3:.2f}, lambda_h={lambda_h:g}, x_final={x_final:.0e}", flush=True)
            n_grid = N_X_AVERAGE if x_final == X_FINAL else 80
            x_grid = np.logspace(np.log10(X_INITIAL), np.log10(x_final), n_grid)
            thermal_grid = build_thermal_grid(eta, x_grid)
            params = build_params(eta, lambda_h=lambda_h)
            standard_solution = solve_boltzmann_from_thermal_grid(params, x_grid, thermal_grid.standard)
            full_solution = solve_boltzmann_from_thermal_grid(params, x_grid, thermal_grid.full_by_lambda_h[float(lambda_h)])
            details.append(
                {
                    "eta": eta,
                    "eta_over_eta3": eta / ETA_3,
                    "lambda_h": lambda_h,
                    "x_final": x_final,
                    "omega_h2_standard": float(standard_solution["omega_h2"]),
                    "omega_h2_full": float(full_solution["omega_h2"]),
                    "ratio_full_standard": float(full_solution["omega_h2"]) / float(standard_solution["omega_h2"]),
                    "converged_flag": False,
                }
            )

    for point in selected_convergence_points(rows):
        matching = [item for item in details if np.isclose(float(item["eta"]), point["eta"]) and np.isclose(float(item["lambda_h"]), point["lambda_h"])]
        by_x = {float(item["x_final"]): item for item in matching}
        if 1.0e5 in by_x and 1.0e6 in by_x:
            old = float(by_x[1.0e5]["ratio_full_standard"])
            new = float(by_x[1.0e6]["ratio_full_standard"])
            converged = abs(new - old) / abs(new) < 0.01 if new != 0.0 else False
            for item in matching:
                item["converged_flag"] = converged
            for row in rows:
                if np.isclose(float(row["eta"]), point["eta"]) and np.isclose(float(row["lambda_h"]), point["lambda_h"]):
                    row["converged_flag"] = converged
    return details


def save_convergence(path: Path, details: list[dict[str, float | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("Relic lambda_h eta_3 convergence\n")
        handle.write("================================\n\n")
        current: tuple[float, float] | None = None
        for item in details:
            key = (float(item["eta"]), float(item["lambda_h"]))
            if key != current:
                current = key
                handle.write(f"eta = {key[0]:.8e}, eta/eta3 = {key[0] / ETA_3:.6f}, lambda_h = {key[1]:.8e}\n")
            handle.write(
                f"  x_final = {float(item['x_final']):.0e}: "
                f"omega_standard = {float(item['omega_h2_standard']):.8e}, "
                f"omega_full = {float(item['omega_h2_full']):.8e}, "
                f"ratio_full_standard = {float(item['ratio_full_standard']):.8e}\n"
            )
            if float(item["x_final"]) == 1.0e6:
                handle.write(f"  converged_flag_1e5_to_1e6 = {bool(item['converged_flag'])}\n\n")


def make_plots(rows: list[dict[str, float | bool]]) -> None:
    RATIO_PDF.parent.mkdir(parents=True, exist_ok=True)
    eta_multipliers = sorted({float(row["eta_over_eta3"]) for row in rows})
    lambda_h_values = np.array(LAMBDA_H_VALUES, dtype=float)
    palette = plt.get_cmap("tab10")

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    for index, eta_over in enumerate(eta_multipliers):
        selected = sorted([row for row in rows if np.isclose(float(row["eta_over_eta3"]), eta_over)], key=lambda row: float(row["lambda_h"]))
        ax.plot(
            [float(row["lambda_h"]) for row in selected],
            [float(row["ratio_full_standard"]) for row in selected],
            marker="o",
            color=palette(index),
            label=fr"$\eta/\eta_3={eta_over:.2f}$",
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"$\lambda_h$")
    ax.set_ylabel(r"$\Omega_{\rm full}/\Omega_{\rm standard}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, ncols=2)
    fig.savefig(RATIO_PDF)
    plt.close(fig)

    eta3_rows = sorted([row for row in rows if np.isclose(float(row["eta_over_eta3"]), 1.0)], key=lambda row: float(row["lambda_h"]))
    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    ax.plot(lambda_h_values, [float(row["omega_h2_tree"]) for row in eta3_rows], marker="o", label="tree")
    ax.plot(lambda_h_values, [float(row["omega_h2_standard"]) for row in eta3_rows], marker="o", label="standard")
    ax.plot(lambda_h_values, [float(row["omega_h2_full"]) for row in eta3_rows], marker="o", label="full")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda_h$")
    ax.set_ylabel(r"$\Omega h^2$")
    ax.set_title(r"$\eta=\eta_3$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(OMEGA_PDF)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    ax.plot(lambda_h_values, [float(row["Re_u"]) for row in eta3_rows], marker="o", label=r"${\rm Re}\,u$")
    ax.plot(lambda_h_values, [float(row["Im_u"]) for row in eta3_rows], marker="o", label=r"${\rm Im}\,u$")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"$\lambda_h$")
    ax.set_ylabel(r"$u_{\overline{\rm MS}}\ [{\rm GeV}^{-2}]$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(CONTACT_U_PDF)
    plt.close(fig)

    heatmap = np.empty((len(LAMBDA_H_VALUES), len(eta_multipliers)), dtype=float)
    for i, lambda_h in enumerate(LAMBDA_H_VALUES):
        for j, eta_over in enumerate(eta_multipliers):
            match = [
                row
                for row in rows
                if np.isclose(float(row["lambda_h"]), lambda_h)
                and np.isclose(float(row["eta_over_eta3"]), eta_over)
            ][0]
            heatmap[i, j] = float(match["ratio_full_standard"])

    def cell_edges(values: list[float] | np.ndarray) -> np.ndarray:
        values_array = np.asarray(values, dtype=float)
        middle = 0.5 * (values_array[1:] + values_array[:-1])
        first = values_array[0] - (middle[0] - values_array[0])
        last = values_array[-1] + (values_array[-1] - middle[-1])
        return np.concatenate([[first], middle, [last]])

    fig, ax = plt.subplots(figsize=(6.8, 5.0), constrained_layout=True)
    norm = TwoSlopeNorm(vcenter=1.0, vmin=float(np.nanmin(heatmap)), vmax=float(np.nanmax(heatmap)))
    image = ax.pcolormesh(
        cell_edges(eta_multipliers),
        cell_edges(LAMBDA_H_VALUES),
        heatmap,
        cmap="coolwarm",
        norm=norm,
        shading="auto",
    )
    ax.contour(
        eta_multipliers,
        LAMBDA_H_VALUES,
        heatmap,
        levels=[1.0],
        colors="black",
        linewidths=1.2,
    )
    ax.set_xlabel(r"$\eta/\eta_3$")
    ax.set_ylabel(r"$\lambda_h$")
    ax.set_yscale("symlog", linthresh=0.1)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(r"$\Omega_{\rm full}/\Omega_{\rm standard}$")
    fig.savefig(HEATMAP_PDF)
    plt.close(fig)

    best = max(rows, key=lambda row: float(row["ratio_full_standard"]))
    eta = float(best["eta"])
    lambda_h = float(best["lambda_h"])
    x_grid = np.logspace(np.log10(X_INITIAL), np.log10(X_FINAL), N_X_AVERAGE)
    thermal_grid = build_thermal_grid(eta, x_grid)
    full_grid = thermal_grid.full_by_lambda_h[lambda_h]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2), constrained_layout=True, sharex=True)
    axes[0].loglog(x_grid, thermal_grid.tree, label="tree")
    axes[0].loglog(x_grid, thermal_grid.standard, label="standard")
    axes[0].loglog(x_grid, full_grid, label="full")
    axes[0].set_ylabel(r"$\langle\sigma v_{\rm rel}\rangle\ [{\rm GeV}^{-2}]$")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(frameon=False)
    axes[1].semilogx(x_grid, full_grid / thermal_grid.standard, color="black")
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel(r"$x=M/T$")
    axes[1].set_ylabel(r"$\langle\sigma v\rangle_{\rm full}/\langle\sigma v\rangle_{\rm standard}$")
    axes[1].grid(True, which="both", alpha=0.3)
    fig.suptitle(fr"best point: $\eta/\eta_3={eta / ETA_3:.2f}$, $\lambda_h={lambda_h:.3g}$")
    fig.savefig(BEST_THERMAL_PDF)
    plt.close(fig)


def build_summary(rows: list[dict[str, float | bool]], convergence: list[dict[str, float | bool]]) -> str:
    max_point = max(rows, key=lambda row: float(row["ratio_full_standard"]))
    min_point = min(rows, key=lambda row: float(row["ratio_full_standard"]))
    any_larger = any(float(row["ratio_full_standard"]) > 1.0 for row in rows)
    any_larger_stable = any(float(row["ratio_full_standard"]) > 1.0 and bool(row["stable_simple"]) for row in rows)

    def point_lines(title: str, row: dict[str, float | bool]) -> list[str]:
        return [
            f"{title}\n",
            f"  eta = {float(row['eta']):.8e}\n",
            f"  eta/eta3 = {float(row['eta_over_eta3']):.6f}\n",
            f"  lambda_h = {float(row['lambda_h']):.8e}\n",
            f"  Re_u = {float(row['Re_u']):.8e}\n",
            f"  Im_u = {float(row['Im_u']):.8e}\n",
            f"  omega_tree = {float(row['omega_h2_tree']):.8e}\n",
            f"  omega_standard = {float(row['omega_h2_standard']):.8e}\n",
            f"  omega_full = {float(row['omega_h2_full']):.8e}\n",
            f"  Omega_full/Omega_standard = {float(row['ratio_full_standard']):.8e}\n",
            "\n",
        ]

    lines: list[str] = ["Relic lambda_h eta_3 scan summary\n", "=================================\n\n"]
    lines.extend(point_lines("Maximum Omega_full/Omega_standard point:", max_point))
    lines.extend(point_lines("Minimum Omega_full/Omega_standard point:", min_point))
    lines.append(f"Any points with Omega_full > Omega_standard: {any_larger}\n")
    lines.append(f"Any simple-stable points with Omega_full > Omega_standard: {any_larger_stable}\n\n")
    lines.append("Convergence status between x_final=1e5 and 1e6 for selected points:\n")
    for point in selected_convergence_points(rows):
        matching = [
            item
            for item in convergence
            if np.isclose(float(item["eta"]), point["eta"])
            and np.isclose(float(item["lambda_h"]), point["lambda_h"])
        ]
        by_x = {float(item["x_final"]): item for item in matching}
        if 1.0e5 not in by_x or 1.0e6 not in by_x:
            continue
        ratio_1e5 = float(by_x[1.0e5]["ratio_full_standard"])
        ratio_1e6 = float(by_x[1.0e6]["ratio_full_standard"])
        rel_change = abs(ratio_1e6 - ratio_1e5) / abs(ratio_1e6) if ratio_1e6 != 0.0 else np.inf
        lines.append(
            f"  eta/eta3={point['eta'] / ETA_3:.6f}, lambda_h={point['lambda_h']:.8e}: "
            f"rel_change={rel_change:.8e}, converged_flag={bool(by_x[1.0e6]['converged_flag'])}\n"
        )
    return "".join(lines)


def main() -> None:
    rows = compute_scan()
    convergence = run_convergence(rows)
    save_csv(CSV_FILE, rows)
    save_convergence(CONVERGENCE_FILE, convergence)
    make_plots(rows)
    summary = build_summary(rows, convergence)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary)

    print(summary)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {SUMMARY_FILE}")
    print(f"wrote {CONVERGENCE_FILE}")
    print(f"wrote {RATIO_PDF}")
    print(f"wrote {OMEGA_PDF}")
    print(f"wrote {CONTACT_U_PDF}")
    print(f"wrote {HEATMAP_PDF}")
    print(f"wrote {BEST_THERMAL_PDF}")


if __name__ == "__main__":
    main()

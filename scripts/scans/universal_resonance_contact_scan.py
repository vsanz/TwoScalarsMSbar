#!/usr/bin/env python3
"""Universal local contact scan near the third Yukawa resonance.

This workflow keeps the long-distance Yukawa background universal, scans the
short-distance contact interaction in terms of

    uhat_re = M^2 Re_u,   uhat_im = M^2 (-Im_u),

and uses the corrected MSbar matching convention together with the updated
Boltzmann solver and the Borsanyi sqrt(gstar) table.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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
from matplotlib.lines import Line2D
from tqdm import tqdm

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.universal import model_params_from_alpha, sigma_canonical_geV2
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"

VELOCITY_CSV = DATA_DIR / "universal_resonance_velocity.csv"
RELIC_CSV = DATA_DIR / "universal_resonance_relic.csv"
OVERLAY_CSV = DATA_DIR / "universal_resonance_scalar_overlay.csv"
SUMMARY_TXT = DATA_DIR / "universal_resonance_summary.txt"

VELOCITY_PDF = PAPER_DIR / "universal_resonance_contact_velocity.pdf"
VELOCITY_PNG = PAPER_DIR / "universal_resonance_contact_velocity.png"
IMU_PDF = PAPER_DIR / "universal_resonance_contact_imu.pdf"
RELIC_PDF = PAPER_DIR / "universal_resonance_relic.pdf"
RELIC_PNG = PAPER_DIR / "universal_resonance_relic.png"

PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
ETA3 = 9.0 * math.pi**2 / 6.0
TARGET_RHO = 1.0e-2
VELOCITIES = (0.2, 1.0e-2, 1.0e-3, 1.0e-4)
COMPANION_UHAT_IM_VALUES = (1.0e-3, 1.0e-2, 1.0e-1)
OVERLAY_GK_VALUES = (0.2, 0.5, 1.0)
OVERLAY_RHO_COUNT = 100
FIXED_UHAT_IM = 1.0e-2


@dataclass(frozen=True)
class RelicStage:
    name: str
    delta_count: int
    uhat_re_count: int
    n_x_average: int
    n_y_nodes: int
    y_max: float
    rtol: float
    atol: float


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--pilot-only", action="store_true", help="Run the low-resolution relic pilot and stop.")
    parser.add_argument("--production-only", action="store_true", help="Skip the pilot gate and run production directly.")
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument(
        "--use-table-heff-for-yeq",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the optional heff(T) column for Yeq when available. Defaults to auto.",
    )
    parser.add_argument("--M", type=float, default=1000.0)
    parser.add_argument("--rho", type=float, default=TARGET_RHO)
    parser.add_argument("--mu", type=float, default=1000.0)
    parser.add_argument("--sigma-v-tree-input", type=float, default=sigma_canonical_geV2())
    parser.add_argument("--gstar-s-fallback", type=float, default=90.0)
    parser.add_argument("--x-initial", type=float, default=1.0)
    parser.add_argument("--x-final", type=float, default=1.0e5)
    parser.add_argument("--lambda-h-overlay", type=float, default=1.0)
    parser.add_argument("--lambda-m-overlay", type=float, default=1.0)
    parser.add_argument("--lambda-3-overlay", type=float, default=0.0)
    return parser.parse_args()


def pilot_stage() -> RelicStage:
    return RelicStage(
        name="pilot",
        delta_count=21,
        uhat_re_count=25,
        n_x_average=60,
        n_y_nodes=8,
        y_max=8.0,
        rtol=5.0e-5,
        atol=1.0e-10,
    )


def production_stage() -> RelicStage:
    return RelicStage(
        name="production",
        delta_count=61,
        uhat_re_count=81,
        n_x_average=120,
        n_y_nodes=12,
        y_max=8.0,
        rtol=5.0e-5,
        atol=1.0e-10,
    )


def auto_use_table_heff(args: argparse.Namespace) -> bool:
    table = load_sqrt_gstar_table(args.sqrt_gstar_table)
    if args.use_table_heff_for_yeq is None:
        return table.heff is not None
    return bool(args.use_table_heff_for_yeq)


def delta_grid(count: int) -> np.ndarray:
    return np.linspace(-0.08, 0.08, count)


def velocity_delta_grid() -> np.ndarray:
    return np.linspace(-0.08, 0.08, 121)


def velocity_uhat_re_grid() -> np.ndarray:
    return np.linspace(-20.0, 20.0, 161)


def relic_uhat_re_grid(count: int) -> np.ndarray:
    return np.linspace(-20.0, 20.0, count)


def alpha_from_delta(rho: float, delta: float) -> float:
    return rho * ETA3 * (1.0 + float(delta))


def eta_from_delta(delta: float) -> float:
    return ETA3 * (1.0 + float(delta))


def u_from_hats(M: float, uhat_re: np.ndarray | float, uhat_im: float) -> np.ndarray | complex:
    return np.asarray(uhat_re, dtype=float) / (M**2) - 1.0j * (uhat_im / (M**2))


def choose_two_slope_norm(values: np.ndarray) -> TwoSlopeNorm:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite))), 1.0e-12)
    return TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)


def contour_if_present(ax: plt.Axes, x: np.ndarray, y: np.ndarray, z: np.ndarray, *, levels: list[float], **kwargs):
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return None
    if np.nanmin(finite) > min(levels) or np.nanmax(finite) < max(levels):
        return None
    try:
        return ax.contour(x, y, z, levels=levels, **kwargs)
    except Exception:
        return None


def find_level_roots(x: np.ndarray, y: np.ndarray, level: float) -> list[float]:
    roots: list[float] = []
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float) - float(level)
    finite = np.isfinite(y)
    for i in range(len(x) - 1):
        if not (finite[i] and finite[i + 1]):
            continue
        y0 = float(y[i])
        y1 = float(y[i + 1])
        if y0 == 0.0:
            roots.append(float(x[i]))
        if y0 == 0.0 and y1 == 0.0:
            continue
        if y0 * y1 < 0.0:
            t = abs(y0) / (abs(y0) + abs(y1))
            roots.append(float(x[i] + t * (x[i + 1] - x[i])))
    if finite[-1] and float(y[-1]) == 0.0:
        roots.append(float(x[-1]))
    return roots


def overlay_marker_indices(values: np.ndarray) -> list[int]:
    targets = np.array([1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2], dtype=float)
    indices: list[int] = []
    for target in targets:
        index = int(np.argmin(np.abs(np.log10(values) - math.log10(float(target)))))
        if index not in indices:
            indices.append(index)
    return sorted(indices)


def build_scalar_overlay(args: argparse.Namespace) -> list[dict[str, float | bool]]:
    rows: list[dict[str, float | bool]] = []
    rho_values = np.logspace(-4.0, math.log10(5.0e-2), OVERLAY_RHO_COUNT)
    for gk in OVERLAY_GK_VALUES:
        for rho in rho_values:
            params = ModelParams(
                M=float(args.M),
                mphi=float(rho * args.M),
                kappa=float(gk * args.M),
                lambda_h=float(args.lambda_h_overlay),
                lambda_m=float(args.lambda_m_overlay),
                lambda_3=float(args.lambda_3_overlay),
                mu=float(args.mu),
            )
            u_value = contact_coupling_u_msbar(params)
            alpha = float(params.alpha)
            eta = alpha / float(rho)
            delta = eta / ETA3 - 1.0
            uhat_re = float((args.M**2) * u_value.real)
            uhat_im = float((args.M**2) * (-u_value.imag))
            in_window = bool(-0.08 <= delta <= 0.08 and -20.0 <= uhat_re <= 20.0)
            rows.append(
                {
                    "gk": float(gk),
                    "rho": float(rho),
                    "M": float(args.M),
                    "mphi": float(rho * args.M),
                    "alpha": alpha,
                    "eta": eta,
                    "delta": delta,
                    "uhat_re": uhat_re,
                    "uhat_im": uhat_im,
                    "Re_u": float(u_value.real),
                    "minus_Im_u": float(-u_value.imag),
                    "lambda_h": float(args.lambda_h_overlay),
                    "lambda_m": float(args.lambda_m_overlay),
                    "lambda_3": float(args.lambda_3_overlay),
                    "mu": float(args.mu),
                    "in_window": in_window,
                }
            )
    return rows


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_velocity_maps(args: argparse.Namespace, overlay_rows: list[dict[str, float | bool]]) -> dict[str, object]:
    delta_values = velocity_delta_grid()
    uhat_re_values = velocity_uhat_re_grid()
    uhat_im = FIXED_UHAT_IM
    rows: list[dict[str, object]] = []
    ratio_grids: dict[float, np.ndarray] = {
        velocity: np.full((uhat_re_values.size, delta_values.size), np.nan, dtype=float)
        for velocity in VELOCITIES
    }
    for delta_index, delta in enumerate(tqdm(delta_values, desc="Part A", unit="delta")):
        alpha = alpha_from_delta(float(args.rho), float(delta))
        eta = eta_from_delta(float(delta))
        params = model_params_from_alpha(float(args.M), float(args.rho * args.M), alpha, mu=float(args.mu))
        u_values = u_from_hats(float(args.M), uhat_re_values, uhat_im)
        for velocity in VELOCITIES:
            solution = solve_sommerfeld_yukawa(params, float(velocity))
            G_value = G_MSbar_zero_E(params, float(velocity), solution=solution)
            denominator = np.abs(1.0 + u_values * G_value) ** 2
            ratio = 1.0 / denominator
            s_full = solution.S * ratio
            ratio_grids[velocity][:, delta_index] = ratio
            for uhat_re, den_value, s_full_value, ratio_value in zip(uhat_re_values, denominator, s_full, ratio):
                rows.append(
                    {
                        "scan_kind": "velocity_map",
                        "velocity": float(velocity),
                        "delta": float(delta),
                        "eta": float(eta),
                        "alpha": float(alpha),
                        "uhat_re": float(uhat_re),
                        "uhat_im": float(uhat_im),
                        "Re_u": float(uhat_re / (args.M**2)),
                        "minus_Im_u": float(uhat_im / (args.M**2)),
                        "G_re": float(np.real(G_value)),
                        "G_im": float(np.imag(G_value)),
                        "S_standard": float(solution.S),
                        "denominator": float(den_value),
                        "S_full": float(s_full_value),
                        "Sfull_over_Sstandard": float(ratio_value),
                        "log10_Sfull_over_Sstandard": float(math.log10(ratio_value)),
                    }
                )
    return {
        "delta_values": delta_values,
        "uhat_re_values": uhat_re_values,
        "uhat_im": uhat_im,
        "ratio_grids": ratio_grids,
        "rows": rows,
        "overlay_rows": overlay_rows,
    }


def compute_imu_companion(args: argparse.Namespace) -> dict[str, object]:
    delta_values = velocity_delta_grid()
    uhat_re_values = velocity_uhat_re_grid()
    rows: list[dict[str, object]] = []
    ratio_grids: dict[float, np.ndarray] = {
        uhat_im: np.full((uhat_re_values.size, delta_values.size), np.nan, dtype=float)
        for uhat_im in COMPANION_UHAT_IM_VALUES
    }
    velocity = 1.0e-3
    for delta_index, delta in enumerate(tqdm(delta_values, desc="Part B", unit="delta")):
        alpha = alpha_from_delta(float(args.rho), float(delta))
        eta = eta_from_delta(float(delta))
        params = model_params_from_alpha(float(args.M), float(args.rho * args.M), alpha, mu=float(args.mu))
        solution = solve_sommerfeld_yukawa(params, velocity)
        G_value = G_MSbar_zero_E(params, velocity, solution=solution)
        for uhat_im in COMPANION_UHAT_IM_VALUES:
            u_values = u_from_hats(float(args.M), uhat_re_values, float(uhat_im))
            denominator = np.abs(1.0 + u_values * G_value) ** 2
            ratio = 1.0 / denominator
            s_full = solution.S * ratio
            ratio_grids[uhat_im][:, delta_index] = ratio
            for uhat_re, den_value, s_full_value, ratio_value in zip(uhat_re_values, denominator, s_full, ratio):
                rows.append(
                    {
                        "scan_kind": "imu_companion",
                        "velocity": float(velocity),
                        "delta": float(delta),
                        "eta": float(eta),
                        "alpha": float(alpha),
                        "uhat_re": float(uhat_re),
                        "uhat_im": float(uhat_im),
                        "Re_u": float(uhat_re / (args.M**2)),
                        "minus_Im_u": float(uhat_im / (args.M**2)),
                        "G_re": float(np.real(G_value)),
                        "G_im": float(np.imag(G_value)),
                        "S_standard": float(solution.S),
                        "denominator": float(den_value),
                        "S_full": float(s_full_value),
                        "Sfull_over_Sstandard": float(ratio_value),
                        "log10_Sfull_over_Sstandard": float(math.log10(ratio_value)),
                    }
                )
    return {
        "delta_values": delta_values,
        "uhat_re_values": uhat_re_values,
        "ratio_grids": ratio_grids,
        "rows": rows,
    }


def _relic_delta_payload(task: dict[str, object]) -> dict[str, object]:
    delta = float(task["delta"])
    M = float(task["M"])
    rho = float(task["rho"])
    mu = float(task["mu"])
    alpha = alpha_from_delta(rho, delta)
    eta = eta_from_delta(delta)
    params = model_params_from_alpha(M, rho * M, alpha, mu=mu)
    x_grid = np.logspace(np.log10(float(task["x_initial"])), np.log10(float(task["x_final"])), int(task["n_x_average"]))
    cache = build_long_distance_thermal_cache(
        params,
        x_grid,
        y_max=float(task["y_max"]),
        n_y_nodes=int(task["n_y_nodes"]),
    )
    sigma_standard = float(task["sigma_v_tree_input"]) * cache.standard_reduced_sigma_grid
    standard_result = solve_boltzmann_from_sigma_grid(
        params,
        x_grid,
        sigma_standard,
        gstar_mode="table",
        sqrt_gstar_table=str(task["sqrt_gstar_table"]),
        gstar_s=float(task["gstar_s_fallback"]),
        use_table_heff_for_yeq=bool(task["use_table_heff_for_yeq"]),
        rtol=float(task["rtol"]),
        atol=float(task["atol"]),
    )
    uhat_re_values = np.asarray(task["uhat_re_values"], dtype=float)
    u_values = u_from_hats(M, uhat_re_values, float(task["uhat_im"]))
    sigma_full = full_sigma_grids_from_u_values(cache, u_values, float(task["sigma_v_tree_input"]))
    omega_full = np.full(uhat_re_values.shape, np.nan, dtype=float)
    failures = 0
    for i, sigma_grid in enumerate(sigma_full):
        try:
            result = solve_boltzmann_from_sigma_grid(
                params,
                x_grid,
                sigma_grid,
                gstar_mode="table",
                sqrt_gstar_table=str(task["sqrt_gstar_table"]),
                gstar_s=float(task["gstar_s_fallback"]),
                use_table_heff_for_yeq=bool(task["use_table_heff_for_yeq"]),
                rtol=float(task["rtol"]),
                atol=float(task["atol"]),
            )
            omega_full[i] = float(result["omega_h2"])
        except Exception:
            failures += 1
    return {
        "delta": delta,
        "eta": eta,
        "alpha": alpha,
        "omega_standard": float(standard_result["omega_h2"]),
        "omega_full": omega_full,
        "failures": failures,
    }


def run_relic_stage(stage: RelicStage, args: argparse.Namespace, use_table_heff: bool) -> dict[str, object]:
    delta_values = delta_grid(stage.delta_count)
    uhat_re_values = relic_uhat_re_grid(stage.uhat_re_count)
    tasks = [
        {
            "delta": float(delta),
            "M": float(args.M),
            "rho": float(args.rho),
            "mu": float(args.mu),
            "uhat_re_values": uhat_re_values,
            "uhat_im": float(FIXED_UHAT_IM),
            "sigma_v_tree_input": float(args.sigma_v_tree_input),
            "sqrt_gstar_table": str(args.sqrt_gstar_table),
            "use_table_heff_for_yeq": bool(use_table_heff),
            "gstar_s_fallback": float(args.gstar_s_fallback),
            "x_initial": float(args.x_initial),
            "x_final": float(args.x_final),
            "n_x_average": int(stage.n_x_average),
            "n_y_nodes": int(stage.n_y_nodes),
            "y_max": float(stage.y_max),
            "rtol": float(stage.rtol),
            "atol": float(stage.atol),
        }
        for delta in delta_values
    ]

    payloads: list[dict[str, object]] = []
    start = time.perf_counter()
    if args.workers <= 1:
        for task in tqdm(tasks, desc=f"{stage.name} relic", unit="delta"):
            payloads.append(_relic_delta_payload(task))
    else:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for payload in tqdm(pool.map(_relic_delta_payload, tasks), total=len(tasks), desc=f"{stage.name} relic", unit="delta"):
                    payloads.append(payload)
        except (PermissionError, OSError):
            payloads = []
            for task in tqdm(tasks, desc=f"{stage.name} relic", unit="delta"):
                payloads.append(_relic_delta_payload(task))
    elapsed = time.perf_counter() - start

    payloads_by_delta = {float(payload["delta"]): payload for payload in payloads}
    omega_standard = np.full(delta_values.shape, np.nan, dtype=float)
    omega_full_grid = np.full((uhat_re_values.size, delta_values.size), np.nan, dtype=float)
    rows: list[dict[str, object]] = []
    failures = 0
    for delta_index, delta in enumerate(delta_values):
        payload = payloads_by_delta[float(delta)]
        omega_standard[delta_index] = float(payload["omega_standard"])
        omega_full_grid[:, delta_index] = np.asarray(payload["omega_full"], dtype=float)
        failures += int(payload["failures"])
        alpha = float(payload["alpha"])
        eta = float(payload["eta"])
        for uhat_index, uhat_re in enumerate(uhat_re_values):
            omega_full = float(omega_full_grid[uhat_index, delta_index])
            omega_std = float(omega_standard[delta_index])
            ratio = omega_full / omega_std if omega_std > 0.0 and math.isfinite(omega_full) else math.nan
            rows.append(
                {
                    "stage": stage.name,
                    "delta": float(delta),
                    "eta": eta,
                    "alpha": alpha,
                    "uhat_re": float(uhat_re),
                    "uhat_im": float(FIXED_UHAT_IM),
                    "Re_u": float(uhat_re / (args.M**2)),
                    "minus_Im_u": float(FIXED_UHAT_IM / (args.M**2)),
                    "omega_standard": omega_std,
                    "omega_full": omega_full,
                    "Omegafull_over_Omegastandard": ratio,
                    "log10_Omegafull_over_Omegastandard": math.log10(ratio) if ratio > 0.0 and math.isfinite(ratio) else math.nan,
                }
            )

    solver_calls = int(stage.delta_count * (1 + stage.uhat_re_count))
    seconds_per_point = elapsed / max(solver_calls, 1)
    finite_ratio = omega_full_grid / omega_standard[None, :]
    finite = np.isfinite(finite_ratio) & (finite_ratio > 0.0)
    finite_values = finite_ratio[finite]
    ratio_span = float(np.nanmax(finite_values) - np.nanmin(finite_values)) if finite_values.size else math.nan
    standard_roots = find_level_roots(delta_values, omega_standard, 0.12)
    full_roots: list[float] = []
    for row in omega_full_grid:
        full_roots.extend(find_level_roots(delta_values, row, 0.12))
    pilot_useful = bool(finite_values.size > 0 and np.mean(finite) > 0.8 and (ratio_span > 0.05 or standard_roots or full_roots))

    return {
        "stage": stage,
        "delta_values": delta_values,
        "uhat_re_values": uhat_re_values,
        "omega_standard": omega_standard,
        "omega_full_grid": omega_full_grid,
        "rows": rows,
        "failures": failures,
        "elapsed_seconds": elapsed,
        "seconds_per_point": seconds_per_point,
        "solver_calls": solver_calls,
        "pilot_useful": pilot_useful,
    }


def overlay_curves(rows: list[dict[str, float | bool]]) -> dict[float, list[dict[str, float | bool]]]:
    curves: dict[float, list[dict[str, float | bool]]] = {}
    for gk in OVERLAY_GK_VALUES:
        subset = [row for row in rows if math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)]
        subset = sorted(subset, key=lambda row: float(row["rho"]))
        curves[float(gk)] = [row for row in subset if bool(row["in_window"])]
    return curves


def overlay_legend_handles() -> list[Line2D]:
    colors = {0.2: "#E07A5F", 0.5: "#3D405B", 1.0: "#2A9D8F"}
    handles: list[Line2D] = []
    for gk in OVERLAY_GK_VALUES:
        handles.append(
            Line2D(
                [0],
                [0],
                color=colors[gk],
                linewidth=2.2,
                marker="o",
                markersize=4.3,
                markerfacecolor="white",
                markeredgewidth=0.8,
                label=rf"$g_\kappa={gk:g}$",
            )
        )
    return handles


def draw_overlay(ax: plt.Axes, curves: dict[float, list[dict[str, float | bool]]]) -> None:
    colors = {0.2: "#E07A5F", 0.5: "#3D405B", 1.0: "#2A9D8F"}
    for gk, curve in curves.items():
        if not curve:
            continue
        delta_vals = np.array([float(row["delta"]) for row in curve], dtype=float)
        uhat_vals = np.array([float(row["uhat_re"]) for row in curve], dtype=float)
        rho_vals = np.array([float(row["rho"]) for row in curve], dtype=float)
        markevery = overlay_marker_indices(rho_vals)
        ax.plot(delta_vals, uhat_vals, color="black", linewidth=3.6, alpha=0.95, zorder=5)
        ax.plot(
            delta_vals,
            uhat_vals,
            color=colors[gk],
            linewidth=2.2,
            marker="o",
            markersize=4.3,
            markerfacecolor="white",
            markeredgewidth=0.8,
            markevery=markevery,
            zorder=6,
        )


def plot_velocity_maps(result: dict[str, object], args: argparse.Namespace) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(result["uhat_re_values"], dtype=float)
    curves = overlay_curves(result["overlay_rows"])
    all_log = np.concatenate(
        [
            np.log10(np.asarray(result["ratio_grids"][velocity], dtype=float))
            for velocity in VELOCITIES
        ]
    )
    norm = choose_two_slope_norm(all_log)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.4), constrained_layout=True)
    mesh = None
    for panel_index, (ax, velocity) in enumerate(zip(axes.flat, VELOCITIES)):
        log_ratio = np.log10(np.asarray(result["ratio_grids"][velocity], dtype=float))
        mesh = ax.pcolormesh(
            delta_values,
            uhat_re_values,
            log_ratio,
            shading="auto",
            cmap="coolwarm",
            norm=norm,
        )
        contour_if_present(ax, delta_values, uhat_re_values, log_ratio, levels=[0.0], colors="black", linewidths=0.9, alpha=0.75)
        ax.axhline(0.0, color="white", linewidth=1.0, alpha=0.9)
        ax.axvline(0.0, color="white", linewidth=1.0, alpha=0.9)
        draw_overlay(ax, curves)
        ax.set_title(rf"({PANEL_LETTERS[panel_index]}) $v={velocity:g}$")
        ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
        ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    axes[0, 0].legend(handles=overlay_legend_handles(), loc="lower left", frameon=True, framealpha=0.93, edgecolor="0.82")
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label=r"$\log_{10}(S_{\rm full}/S_{\rm standard})$")
    fig.savefig(VELOCITY_PDF, bbox_inches="tight")
    fig.savefig(VELOCITY_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_imu_companion(result: dict[str, object]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(result["uhat_re_values"], dtype=float)
    all_log = np.concatenate(
        [
            np.log10(np.asarray(result["ratio_grids"][uhat_im], dtype=float))
            for uhat_im in COMPANION_UHAT_IM_VALUES
        ]
    )
    norm = choose_two_slope_norm(all_log)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    mesh = None
    for panel_index, (ax, uhat_im) in enumerate(zip(axes.flat, COMPANION_UHAT_IM_VALUES)):
        log_ratio = np.log10(np.asarray(result["ratio_grids"][uhat_im], dtype=float))
        mesh = ax.pcolormesh(
            delta_values,
            uhat_re_values,
            log_ratio,
            shading="auto",
            cmap="coolwarm",
            norm=norm,
        )
        contour_if_present(ax, delta_values, uhat_re_values, log_ratio, levels=[0.0], colors="black", linewidths=0.9, alpha=0.75)
        ax.axhline(0.0, color="white", linewidth=1.0, alpha=0.9)
        ax.axvline(0.0, color="white", linewidth=1.0, alpha=0.9)
        ax.set_title(rf"({PANEL_LETTERS[panel_index]}) $\hat u_{{\rm im}}={uhat_im:g}$, $v=10^{{-3}}$")
        ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
        ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    fig.colorbar(mesh, ax=axes.ravel().tolist(), label=r"$\log_{10}(S_{\rm full}/S_{\rm standard})$")
    fig.savefig(IMU_PDF, bbox_inches="tight")
    plt.close(fig)


def plot_relic_map(result: dict[str, object], overlay_rows: list[dict[str, float | bool]]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(result["uhat_re_values"], dtype=float)
    omega_standard = np.asarray(result["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(result["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    log_ratio = np.log10(ratio_grid)
    norm = choose_two_slope_norm(log_ratio)
    curves = overlay_curves(overlay_rows)

    fig, ax = plt.subplots(figsize=(7.8, 5.8), constrained_layout=True)
    mesh = ax.pcolormesh(
        delta_values,
        uhat_re_values,
        log_ratio,
        shading="auto",
        cmap="coolwarm",
        norm=norm,
    )
    full_contour = contour_if_present(
        ax,
        delta_values,
        uhat_re_values,
        omega_full_grid,
        levels=[0.12],
        colors="black",
        linewidths=1.5,
    )
    standard_grid = np.repeat(omega_standard[None, :], uhat_re_values.size, axis=0)
    standard_contour = contour_if_present(
        ax,
        delta_values,
        uhat_re_values,
        standard_grid,
        levels=[0.12],
        colors="0.45",
        linewidths=1.3,
        linestyles="--",
    )
    ax.axhline(0.0, color="white", linewidth=1.0, alpha=0.9)
    ax.axvline(0.0, color="white", linewidth=1.0, alpha=0.9)
    draw_overlay(ax, curves)
    ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
    ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    ax.set_title(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    legend_handles = overlay_legend_handles()
    if full_contour is not None:
        legend_handles.append(Line2D([0], [0], color="black", linewidth=1.5, label=r"$\Omega_{\rm full} h^2=0.12$"))
    if standard_contour is not None:
        legend_handles.append(
            Line2D([0], [0], color="0.45", linewidth=1.3, linestyle="--", label=r"$\Omega_{\rm standard} h^2=0.12$")
        )
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.93, edgecolor="0.82")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(RELIC_PDF, bbox_inches="tight")
    fig.savefig(RELIC_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize(
    args: argparse.Namespace,
    velocity_result: dict[str, object],
    imu_result: dict[str, object],
    pilot_result: dict[str, object],
    production_result: dict[str, object] | None,
    overlay_rows: list[dict[str, float | bool]],
    use_table_heff: bool,
) -> str:
    lines: list[str] = []
    alpha_res = alpha_from_delta(float(args.rho), 0.0)
    lines.extend(
        [
            "Universal local resonance contact scan summary\n",
            "=============================================\n\n",
            f"M = {args.M:.8e} GeV\n",
            f"rho = mphi/M = {args.rho:.8e}\n",
            f"mphi = {args.rho * args.M:.8e} GeV\n",
            f"mu = {args.mu:.8e} GeV\n",
            f"eta3 = 9*pi^2/6 = {ETA3:.8e}\n",
            f"alpha(delta=0) = rho * eta3 = {alpha_res:.8e}\n",
            f"fixed uhat_im = M^2(-Im_u) = {FIXED_UHAT_IM:.8e}\n",
            f"fixed -Im_u = {FIXED_UHAT_IM / (args.M**2):.8e} GeV^-2\n",
            f"sigma_v_tree_input = {args.sigma_v_tree_input:.8e} GeV^-2\n",
            f"Borsanyi table = {args.sqrt_gstar_table}\n",
            f"use_table_heff_for_yeq = {use_table_heff}\n\n",
        ]
    )

    ratio_grids = velocity_result["ratio_grids"]
    lines.append("Part A: fixed-velocity enhancement ranges\n")
    for velocity in VELOCITIES:
        ratio = np.asarray(ratio_grids[velocity], dtype=float)
        finite = ratio[np.isfinite(ratio) & (ratio > 0.0)]
        lines.append(
            f"  v={velocity:g}: S_full/S_standard in [{np.nanmin(finite):.8e}, {np.nanmax(finite):.8e}]\n"
        )
    lines.append("\n")

    lines.append("Part B: Im_u companion figure\n")
    for uhat_im in COMPANION_UHAT_IM_VALUES:
        ratio = np.asarray(imu_result["ratio_grids"][uhat_im], dtype=float)
        finite = ratio[np.isfinite(ratio) & (ratio > 0.0)]
        lines.append(
            f"  uhat_im={uhat_im:g}: S_full/S_standard in [{np.nanmin(finite):.8e}, {np.nanmax(finite):.8e}]\n"
        )
    lines.append("\n")

    lines.extend(
        [
            "Relic pilot runtime gate\n",
            f"  pilot grid = {pilot_result['stage'].delta_count} delta x {pilot_result['stage'].uhat_re_count} uhat_re\n",
            f"  pilot elapsed time = {pilot_result['elapsed_seconds']:.2f} s\n",
            f"  runtime per Boltzmann point = {pilot_result['seconds_per_point']:.4f} s\n",
        ]
    )
    prod_stage = production_stage()
    estimated_total = pilot_result["seconds_per_point"] * prod_stage.delta_count * (1 + prod_stage.uhat_re_count)
    lines.append(f"  estimated production runtime = {estimated_total / 60.0:.2f} min\n")
    lines.append(f"  pilot judged physically useful = {pilot_result['pilot_useful']}\n\n")

    final_relic = production_result if production_result is not None else pilot_result
    omega_standard = np.asarray(final_relic["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(final_relic["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    finite_ratio = ratio_grid[np.isfinite(ratio_grid) & (ratio_grid > 0.0)]
    lines.append("Part C: relic-density resonance map\n")
    lines.append(
        f"  Omega_full/Omega_standard in [{np.nanmin(finite_ratio):.8e}, {np.nanmax(finite_ratio):.8e}]\n"
    )
    standard_roots = find_level_roots(np.asarray(final_relic["delta_values"], dtype=float), omega_standard, 0.12)
    full_roots: list[float] = []
    for row in omega_full_grid:
        full_roots.extend(find_level_roots(np.asarray(final_relic["delta_values"], dtype=float), row, 0.12))
    both_exist = bool(standard_roots) and bool(full_roots)
    displacement_visible = False
    max_sep = 0.0
    if both_exist:
        nearest = [min(abs(root - sroot) for sroot in standard_roots) for root in full_roots]
        max_sep = max(nearest) if nearest else 0.0
        displacement_visible = max_sep >= 0.003
    lines.append(f"  Omega_standard h^2 = 0.12 contour exists: {bool(standard_roots)}\n")
    lines.append(f"  Omega_full h^2 = 0.12 contour exists: {bool(full_roots)}\n")
    lines.append(f"  both contours exist: {both_exist}\n")
    lines.append(f"  contour displacement visible: {displacement_visible}\n")
    if both_exist:
        lines.append(f"  max nearest contour shift in delta = {max_sep:.6f}\n")
    lines.append("\n")

    lines.append("Part D: scalar overlay\n")
    in_window = [row for row in overlay_rows if bool(row["in_window"])]
    lines.append(f"  in-window overlay points: {len(in_window)} / {len(overlay_rows)}\n")
    for gk in OVERLAY_GK_VALUES:
        subset = [row for row in in_window if math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)]
        if not subset:
            lines.append(f"  gk={gk:g}: no points in the displayed window\n")
            continue
        delta_vals = np.array([float(row["delta"]) for row in subset], dtype=float)
        uhat_vals = np.array([float(row["uhat_re"]) for row in subset], dtype=float)
        uhat_im_vals = np.array([float(row["uhat_im"]) for row in subset], dtype=float)
        lines.append(
            f"  gk={gk:g}: delta in [{np.nanmin(delta_vals):.6f}, {np.nanmax(delta_vals):.6f}], "
            f"uhat_re in [{np.nanmin(uhat_vals):.8e}, {np.nanmax(uhat_vals):.8e}], "
            f"uhat_im in [{np.nanmin(uhat_im_vals):.8e}, {np.nanmax(uhat_im_vals):.8e}]\n"
        )

    interesting = False
    if production_result is not None:
        delta_axis = np.asarray(production_result["delta_values"], dtype=float)
        uhat_axis = np.asarray(production_result["uhat_re_values"], dtype=float)
        relic_log = np.log10(np.asarray(production_result["omega_full_grid"], dtype=float) / omega_standard[None, :])
        lowv_log = np.log10(np.asarray(velocity_result["ratio_grids"][1.0e-4], dtype=float))
        vel_delta = np.asarray(velocity_result["delta_values"], dtype=float)
        vel_uhat = np.asarray(velocity_result["uhat_re_values"], dtype=float)
        for row in in_window:
            i_relic = int(np.argmin(np.abs(uhat_axis - float(row["uhat_re"]))))
            j_relic = int(np.argmin(np.abs(delta_axis - float(row["delta"]))))
            i_vel = int(np.argmin(np.abs(vel_uhat - float(row["uhat_re"]))))
            j_vel = int(np.argmin(np.abs(vel_delta - float(row["delta"]))))
            if abs(float(relic_log[i_relic, j_relic])) >= 0.05 or abs(float(lowv_log[i_vel, j_vel])) >= 0.1:
                interesting = True
                break
    lines.append(f"  lambda_h=1 scalar trajectory intersects an interesting contact-resummed region: {interesting}\n\n")

    lines.append("Interpretation\n")
    lines.append("  The resonance maps are expressed directly in the universal variables alpha, Re_u and Im_u before specialising to the scalar model.\n")
    lines.append("  The appendix Im_u scan shows that Im_u does affect the resummed enhancement, but the lambda_h=1 scalar overlay varies mostly in uhat_re over the plotted window.\n")
    lines.append("  This is why the scalar mapping can look more sensitive to Re_u even though the denominator depends on both parts of u through |1 + u G|^2.\n")

    text = "".join(lines)
    SUMMARY_TXT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_TXT.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    args = parse_args()
    if args.pilot_only and args.production_only:
        raise SystemExit("Choose at most one of --pilot-only and --production-only.")
    if not args.sqrt_gstar_table.exists():
        raise FileNotFoundError(f"sqrt(gstar) table not found: {args.sqrt_gstar_table}")

    use_table_heff = auto_use_table_heff(args)
    overlay_rows = build_scalar_overlay(args)

    velocity_result = compute_velocity_maps(args, overlay_rows)
    imu_result = compute_imu_companion(args)
    save_csv(OVERLAY_CSV, overlay_rows)
    save_csv(VELOCITY_CSV, velocity_result["rows"] + imu_result["rows"])
    plot_velocity_maps(velocity_result, args)
    plot_imu_companion(imu_result)

    pilot_result: dict[str, object]
    production_result: dict[str, object] | None = None

    if args.production_only:
        pilot_result = {
            "stage": pilot_stage(),
            "elapsed_seconds": math.nan,
            "seconds_per_point": math.nan,
            "pilot_useful": True,
            "delta_values": np.array([], dtype=float),
            "uhat_re_values": np.array([], dtype=float),
            "omega_standard": np.array([], dtype=float),
            "omega_full_grid": np.empty((0, 0), dtype=float),
        }
    else:
        pilot_result = run_relic_stage(pilot_stage(), args, use_table_heff)
        if args.pilot_only:
            save_csv(RELIC_CSV, pilot_result["rows"])
            summarize(args, velocity_result, imu_result, pilot_result, None, overlay_rows, use_table_heff)
            return

    if args.production_only or bool(pilot_result["pilot_useful"]):
        production_result = run_relic_stage(production_stage(), args, use_table_heff)
        save_csv(RELIC_CSV, production_result["rows"])
        plot_relic_map(production_result, overlay_rows)
    else:
        save_csv(RELIC_CSV, pilot_result["rows"])

    summarize(args, velocity_result, imu_result, pilot_result, production_result, overlay_rows, use_table_heff)


if __name__ == "__main__":
    main()

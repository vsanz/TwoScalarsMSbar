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
from simp.tree_level import sigma_ann_v_tree
from simp.universal import model_params_from_alpha
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"

VELOCITY_CSV = DATA_DIR / "universal_resonance_velocity.csv"
RELIC_CSV = DATA_DIR / "universal_resonance_relic.csv"
OVERLAY_CSV = DATA_DIR / "universal_resonance_scalar_overlay.csv"
MATCHED_OVERLAY_CSV = DATA_DIR / "universal_resonance_scalar_matched_overlay.csv"
SUMMARY_TXT = DATA_DIR / "universal_resonance_summary.txt"
REPORT_TXT = DATA_DIR / "universal_resonance_report.txt"
MATCHED_SUMMARY_TXT = DATA_DIR / "universal_resonance_scalar_matched_overlay_summary.txt"

VELOCITY_PDF = PAPER_DIR / "universal_resonance_contact_velocity.pdf"
VELOCITY_PNG = PAPER_DIR / "universal_resonance_contact_velocity.png"
IMU_PDF = PAPER_DIR / "universal_resonance_contact_imu.pdf"
RELIC_PDF = PAPER_DIR / "universal_resonance_relic.pdf"
RELIC_PNG = PAPER_DIR / "universal_resonance_relic.png"
SCALAR_MAP_PDF = PAPER_DIR / "universal_resonance_scalar_projection.pdf"
SCALAR_MAP_PNG = PAPER_DIR / "universal_resonance_scalar_projection.png"
MATCHED_OVERLAY_PDF = PAPER_DIR / "universal_resonance_scalar_matched_overlay.pdf"

PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
ETA3 = 9.0 * math.pi**2 / 6.0
TARGET_RHO = 1.0e-2
VELOCITIES = (0.2, 1.0e-3, 1.0e-4)
COMPANION_UHAT_IM_VALUES = (1.0e-3, 1.0e-2, 1.0e-1)
OVERLAY_GK_VALUES = (0.2, 0.5, 1.0)
OVERLAY_RHO_COUNT = 100
REFERENCE_BENCHMARK_M = 1000.0
TARGET_OMEGA_H2 = 0.12
MATCHED_UHAT_IM_TARGET = 4.42e-4
MATCHED_LAMBDA_H = 1.0
MATCHED_LAMBDA_3 = 0.0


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


def tree_baseline_params(mass: float) -> ModelParams:
    return ModelParams(
        M=float(mass),
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=float(mass),
    )


def tree_omega_h2_for_sigma(
    sigma_v_tree: float,
    *,
    x_initial: float,
    x_final: float,
    n_x_average: int,
    sqrt_gstar_table: Path,
    use_table_heff_for_yeq: bool,
    gstar_s_fallback: float,
    rtol: float,
    atol: float,
) -> float:
    x_grid = np.logspace(np.log10(x_initial), np.log10(x_final), n_x_average)
    sigma_grid = np.full_like(x_grid, sigma_v_tree, dtype=float)
    result = solve_boltzmann_from_sigma_grid(
        tree_baseline_params(REFERENCE_BENCHMARK_M),
        x_grid,
        sigma_grid,
        gstar_mode="table",
        sqrt_gstar_table=sqrt_gstar_table,
        gstar_s=float(gstar_s_fallback),
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        rtol=rtol,
        atol=atol,
    )
    return float(result["omega_h2"])


def calibrate_fixed_uhat_im(
    *,
    x_initial: float,
    x_final: float,
    n_x_average: int,
    sqrt_gstar_table: Path,
    use_table_heff_for_yeq: bool,
    gstar_s_fallback: float,
    rtol: float,
    atol: float,
) -> tuple[float, float]:
    sigma_low = 1.0e-12
    sigma_high = 1.0e-6
    omega_low = tree_omega_h2_for_sigma(
        sigma_low,
        x_initial=x_initial,
        x_final=x_final,
        n_x_average=n_x_average,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        gstar_s_fallback=gstar_s_fallback,
        rtol=rtol,
        atol=atol,
    )
    omega_high = tree_omega_h2_for_sigma(
        sigma_high,
        x_initial=x_initial,
        x_final=x_final,
        n_x_average=n_x_average,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        gstar_s_fallback=gstar_s_fallback,
        rtol=rtol,
        atol=atol,
    )
    while omega_low < TARGET_OMEGA_H2:
        sigma_low *= 0.5
        omega_low = tree_omega_h2_for_sigma(
            sigma_low,
            x_initial=x_initial,
            x_final=x_final,
            n_x_average=n_x_average,
            sqrt_gstar_table=sqrt_gstar_table,
            use_table_heff_for_yeq=use_table_heff_for_yeq,
            gstar_s_fallback=gstar_s_fallback,
            rtol=rtol,
            atol=atol,
        )
    while omega_high > TARGET_OMEGA_H2:
        sigma_high *= 2.0
        omega_high = tree_omega_h2_for_sigma(
            sigma_high,
            x_initial=x_initial,
            x_final=x_final,
            n_x_average=n_x_average,
            sqrt_gstar_table=sqrt_gstar_table,
            use_table_heff_for_yeq=use_table_heff_for_yeq,
            gstar_s_fallback=gstar_s_fallback,
            rtol=rtol,
            atol=atol,
        )

    sigma_mid = math.nan
    omega_mid = math.nan
    for _ in range(64):
        sigma_mid = math.sqrt(sigma_low * sigma_high)
        omega_mid = tree_omega_h2_for_sigma(
            sigma_mid,
            x_initial=x_initial,
            x_final=x_final,
            n_x_average=n_x_average,
            sqrt_gstar_table=sqrt_gstar_table,
            use_table_heff_for_yeq=use_table_heff_for_yeq,
            gstar_s_fallback=gstar_s_fallback,
            rtol=rtol,
            atol=atol,
        )
        if abs(omega_mid / TARGET_OMEGA_H2 - 1.0) < 2.0e-3:
            break
        if omega_mid > TARGET_OMEGA_H2:
            sigma_low = sigma_mid
        else:
            sigma_high = sigma_mid

    return REFERENCE_BENCHMARK_M**2 * 0.25 * float(sigma_mid), float(omega_mid)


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


def matched_scalar_params(gk: float, rho: float, lambda_m: float) -> ModelParams:
    return ModelParams(
        M=REFERENCE_BENCHMARK_M,
        mphi=float(rho * REFERENCE_BENCHMARK_M),
        kappa=float(gk * REFERENCE_BENCHMARK_M),
        lambda_h=MATCHED_LAMBDA_H,
        lambda_m=float(lambda_m),
        lambda_3=MATCHED_LAMBDA_3,
        mu=REFERENCE_BENCHMARK_M,
    )


def exact_sigma_quadratic_coefficients(gk: float, rho: float) -> tuple[float, float, float]:
    sigma_minus = sigma_ann_v_tree(matched_scalar_params(gk, rho, -1.0))
    sigma_zero = sigma_ann_v_tree(matched_scalar_params(gk, rho, 0.0))
    sigma_plus = sigma_ann_v_tree(matched_scalar_params(gk, rho, 1.0))
    c_coeff = float(sigma_zero)
    a_coeff = 0.5 * float(sigma_plus + sigma_minus) - c_coeff
    b_coeff = 0.5 * float(sigma_plus - sigma_minus)
    return float(a_coeff), float(b_coeff), float(c_coeff)


def solve_matched_lambda_m_branches(gk: float, rho: float, uhat_im_target: float) -> list[tuple[int, float]]:
    target_sigma = 4.0 * float(uhat_im_target) / (REFERENCE_BENCHMARK_M**2)
    a_coeff, b_coeff, c_coeff = exact_sigma_quadratic_coefficients(gk, rho)
    discriminant = b_coeff**2 - 4.0 * a_coeff * (c_coeff - target_sigma)
    if discriminant < -1.0e-18:
        return []
    discriminant = max(discriminant, 0.0)
    sqrt_disc = math.sqrt(discriminant)
    denom = 2.0 * a_coeff
    if abs(denom) < 1.0e-18:
        return []
    roots = sorted([(-b_coeff - sqrt_disc) / denom, (-b_coeff + sqrt_disc) / denom])
    branches: list[tuple[int, float]] = []
    if roots:
        branches.append((-1, float(roots[0])))
    if len(roots) > 1 and not math.isclose(roots[1], roots[0], rel_tol=0.0, abs_tol=1.0e-14):
        branches.append((+1, float(roots[1])))
    return branches


def build_matched_scalar_overlay() -> list[dict[str, float | bool | str | int]]:
    rows: list[dict[str, float | bool | str | int]] = []
    for gk in OVERLAY_GK_VALUES:
        alpha = gk**2 / (4.0 * math.pi)
        for delta in delta_grid(production_stage().delta_count):
            rho = alpha / (ETA3 * (1.0 + float(delta)))
            branches = solve_matched_lambda_m_branches(float(gk), float(rho), MATCHED_UHAT_IM_TARGET)
            if not branches:
                rows.append(
                    {
                        "gk": float(gk),
                        "rho": float(rho),
                        "delta": float(delta),
                        "lambda_m": math.nan,
                        "alpha": float(alpha),
                        "uhat_re": math.nan,
                        "uhat_im": float(MATCHED_UHAT_IM_TARGET),
                        "branch_sign": 0,
                        "perturbative_flag": False,
                        "stability_flag": MATCHED_LAMBDA_H > 0.0,
                        "kept_for_overlay": False,
                        "discard_reason": "no_real_branch",
                    }
                )
                continue
            for branch_sign, lambda_m in branches:
                params = matched_scalar_params(float(gk), float(rho), float(lambda_m))
                u_value = contact_coupling_u_msbar(params)
                uhat_re = float((REFERENCE_BENCHMARK_M**2) * u_value.real)
                uhat_im = float((REFERENCE_BENCHMARK_M**2) * (-u_value.imag))
                perturbative_flag = bool(abs(lambda_m) <= 4.0 * math.pi and abs(MATCHED_LAMBDA_H) <= 4.0 * math.pi)
                stability_flag = bool(MATCHED_LAMBDA_H > 0.0)
                kept = bool(perturbative_flag and stability_flag and np.isfinite(uhat_re))
                discard_reason = ""
                if not perturbative_flag:
                    discard_reason = "nonperturbative_lambda_m"
                elif not stability_flag:
                    discard_reason = "stability_failed"
                rows.append(
                    {
                        "gk": float(gk),
                        "rho": float(rho),
                        "delta": float(delta),
                        "lambda_m": float(lambda_m),
                        "alpha": float(alpha),
                        "uhat_re": uhat_re,
                        "uhat_im": uhat_im,
                        "branch_sign": int(branch_sign),
                        "perturbative_flag": perturbative_flag,
                        "stability_flag": stability_flag,
                        "kept_for_overlay": kept,
                        "discard_reason": discard_reason,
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


def compute_velocity_maps(
    args: argparse.Namespace,
    *,
    fixed_uhat_im: float,
) -> dict[str, object]:
    delta_values = velocity_delta_grid()
    uhat_re_values = velocity_uhat_re_grid()
    uhat_im = float(fixed_uhat_im)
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
    sigma_standard = float(task["sigma_v_tree"]) * cache.standard_reduced_sigma_grid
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
    sigma_full = full_sigma_grids_from_u_values(cache, u_values, float(task["sigma_v_tree"]))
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


def run_relic_stage(
    stage: RelicStage,
    args: argparse.Namespace,
    use_table_heff: bool,
    *,
    fixed_uhat_im: float,
    tree_sigma_v: float,
) -> dict[str, object]:
    delta_values = delta_grid(stage.delta_count)
    uhat_re_values = relic_uhat_re_grid(stage.uhat_re_count)
    tasks = [
        {
            "delta": float(delta),
            "M": float(args.M),
            "rho": float(args.rho),
            "mu": float(args.mu),
            "uhat_re_values": uhat_re_values,
            "uhat_im": float(fixed_uhat_im),
            "sigma_v_tree": float(tree_sigma_v),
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
                    "uhat_im": float(fixed_uhat_im),
                    "Re_u": float(uhat_re / (args.M**2)),
                    "minus_Im_u": float(fixed_uhat_im / (args.M**2)),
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


def scalar_projection_curves(rows: list[dict[str, float | bool]]) -> dict[float, list[dict[str, float | bool]]]:
    curves: dict[float, list[dict[str, float | bool]]] = {}
    for gk in OVERLAY_GK_VALUES:
        subset = [row for row in rows if math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)]
        curves[float(gk)] = sorted(subset, key=lambda row: float(row["rho"]))
    return curves


def plot_velocity_maps(result: dict[str, object]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(result["uhat_re_values"], dtype=float)
    all_log = np.concatenate(
        [
            np.log10(np.asarray(result["ratio_grids"][velocity], dtype=float))
            for velocity in VELOCITIES
        ]
    )
    norm = choose_two_slope_norm(all_log)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    mesh = None
    for panel_index, (ax, velocity) in enumerate(zip(np.ravel(axes), VELOCITIES)):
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
        ax.set_title(rf"({PANEL_LETTERS[panel_index]}) $v={velocity:g}$")
        ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
        ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    fig.colorbar(mesh, ax=np.ravel(axes).tolist(), label=r"$\log_{10}(S_{\rm full}/S_{\rm standard})$")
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


def plot_relic_map(result: dict[str, object]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(result["uhat_re_values"], dtype=float)
    omega_standard = np.asarray(result["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(result["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    log_ratio = np.log10(ratio_grid)
    norm = choose_two_slope_norm(log_ratio)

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
    ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
    ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    ax.set_title(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    legend_handles: list[Line2D] = []
    if full_contour is not None:
        legend_handles.append(Line2D([0], [0], color="black", linewidth=1.5, label=r"$\Omega_{\rm full} h^2=0.12$"))
    if standard_contour is not None:
        legend_handles.append(
            Line2D([0], [0], color="0.45", linewidth=1.3, linestyle="--", label=r"$\Omega_{\rm standard} h^2=0.12$")
        )
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.93, edgecolor="0.82")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(RELIC_PDF, bbox_inches="tight")
    fig.savefig(RELIC_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scalar_projection(rows: list[dict[str, float | bool]], *, fixed_uhat_im: float) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    curves = scalar_projection_curves(rows)
    colors = {0.2: "#E07A5F", 0.5: "#3D405B", 1.0: "#2A9D8F"}
    linestyles = {0.2: "solid", 0.5: (0, (6, 2.2)), 1.0: (0, (2, 1.6))}
    markers = {0.2: "o", 0.5: "s", 1.0: "^"}

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    for panel_index, ax in enumerate(np.ravel(axes)):
        for gk, curve in curves.items():
            alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
            marker_idx = overlay_marker_indices(np.array([float(row["rho"]) for row in curve], dtype=float))
            y_vals = (
                np.array([float(row["uhat_re"]) for row in curve], dtype=float)
                if panel_index == 0
                else np.array([float(row["uhat_im"]) for row in curve], dtype=float)
            )
            ax.plot(alpha_vals, y_vals, color="black", linewidth=3.5, alpha=0.95, zorder=3)
            ax.plot(
                alpha_vals,
                y_vals,
                color=colors[gk],
                linewidth=2.2,
                linestyle=linestyles[gk],
                marker=markers[gk],
                markersize=4.3,
                markerfacecolor="white",
                markeredgewidth=0.8,
                markevery=marker_idx,
                zorder=4,
                label=rf"$g_\kappa={gk:g}$",
            )
        ax.set_xscale("log")
        ax.grid(True, which="major", color="0.65", linewidth=0.6, alpha=0.18)
        ax.grid(False, which="minor")
        ax.set_xlabel(r"$\alpha$")
        ax.set_title(
            rf"({PANEL_LETTERS[panel_index]}) "
            + (r"$M^2\,{\rm Re}\,u$ projection" if panel_index == 0 else r"$M^2(-{\rm Im}\,u)$ projection"),
            loc="left",
        )
    axes[0].set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    axes[0].axhline(0.0, color="0.2", linewidth=0.9, alpha=0.75)
    axes[1].set_ylabel(r"$\hat u_{\rm im}=M^2(-{\rm Im}\,u)$")
    axes[1].axhline(float(fixed_uhat_im), color="0.45", linewidth=1.2, linestyle="--", alpha=0.9)
    axes[1].text(
        0.03,
        0.94,
        rf"fixed-slice value: $\hat u_{{\rm im}}={fixed_uhat_im:.3g}$",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.85", "alpha": 0.92, "pad": 2.5},
    )
    axes[0].legend(
        handles=overlay_legend_handles(),
        title=r"projection only" + "\n" + r"$\lambda_h=1,\ M=1\,{\rm TeV}$",
        loc="best",
        frameon=True,
        framealpha=0.93,
        edgecolor="0.82",
    )
    fig.savefig(SCALAR_MAP_PDF, bbox_inches="tight")
    fig.savefig(SCALAR_MAP_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def matched_overlay_legend_handles() -> list[Line2D]:
    colors = {0.2: "#E07A5F", 0.5: "#3D405B", 1.0: "#2A9D8F"}
    handles = [
        Line2D([0], [0], color=colors[gk], linewidth=2.2, label=rf"$g_\kappa={gk:g}$")
        for gk in OVERLAY_GK_VALUES
    ]
    handles.extend(
        [
            Line2D([0], [0], color="black", linewidth=2.0, linestyle="-", label="upper branch"),
            Line2D([0], [0], color="black", linewidth=2.0, linestyle="--", label="lower branch"),
        ]
    )
    return handles


def plot_matched_scalar_overlay(
    relic_result: dict[str, object],
    matched_rows: list[dict[str, float | bool | str | int]],
) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    delta_values = np.asarray(relic_result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(relic_result["uhat_re_values"], dtype=float)
    omega_standard = np.asarray(relic_result["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(relic_result["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    log_ratio = np.log10(ratio_grid)
    norm = choose_two_slope_norm(log_ratio)
    colors = {0.2: "#E07A5F", 0.5: "#3D405B", 1.0: "#2A9D8F"}
    line_styles = {-1: "--", +1: "-"}

    fig, ax = plt.subplots(figsize=(7.8, 5.8), constrained_layout=True)
    mesh = ax.pcolormesh(
        delta_values,
        uhat_re_values,
        log_ratio,
        shading="auto",
        cmap="coolwarm",
        norm=norm,
    )
    contour_if_present(
        ax,
        delta_values,
        uhat_re_values,
        omega_full_grid,
        levels=[TARGET_OMEGA_H2],
        colors="black",
        linewidths=1.5,
    )
    contour_if_present(
        ax,
        delta_values,
        uhat_re_values,
        np.repeat(omega_standard[None, :], uhat_re_values.size, axis=0),
        levels=[TARGET_OMEGA_H2],
        colors="0.45",
        linewidths=1.3,
        linestyles="--",
    )
    for gk in OVERLAY_GK_VALUES:
        for branch_sign in (-1, +1):
            curve = [
                row for row in matched_rows
                if bool(row["kept_for_overlay"])
                and math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)
                and int(row["branch_sign"]) == branch_sign
            ]
            curve = sorted(curve, key=lambda row: float(row["delta"]))
            if not curve:
                continue
            ax.plot(
                np.array([float(row["delta"]) for row in curve], dtype=float),
                np.array([float(row["uhat_re"]) for row in curve], dtype=float),
                color="black",
                linewidth=3.5,
                alpha=0.95,
                zorder=4,
            )
            ax.plot(
                np.array([float(row["delta"]) for row in curve], dtype=float),
                np.array([float(row["uhat_re"]) for row in curve], dtype=float),
                color=colors[gk],
                linewidth=2.2,
                linestyle=line_styles[branch_sign],
                zorder=5,
            )
    ax.axhline(0.0, color="white", linewidth=1.0, alpha=0.9)
    ax.axvline(0.0, color="white", linewidth=1.0, alpha=0.9)
    ax.set_xlabel(r"$\delta=\eta/\eta_3-1$")
    ax.set_ylabel(r"$\hat u_{\rm re}=M^2\,{\rm Re}\,u$")
    ax.set_title(r"matched scalar overlay on fixed-$\hat u_{\rm im}$ relic slice")
    ax.legend(handles=matched_overlay_legend_handles(), loc="upper right", frameon=True, framealpha=0.93, edgecolor="0.82")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(MATCHED_OVERLAY_PDF, bbox_inches="tight")
    plt.close(fig)


def summarize_matched_overlay(
    matched_rows: list[dict[str, float | bool | str | int]],
    relic_result: dict[str, object],
    old_overlay_rows: list[dict[str, float | bool]],
) -> str:
    kept = [row for row in matched_rows if bool(row["kept_for_overlay"])]
    discarded = [row for row in matched_rows if not bool(row["kept_for_overlay"]) and int(row["branch_sign"]) != 0]
    no_branch = [row for row in matched_rows if int(row["branch_sign"]) == 0]
    delta_values = np.asarray(relic_result["delta_values"], dtype=float)
    uhat_re_values = np.asarray(relic_result["uhat_re_values"], dtype=float)
    omega_standard = np.asarray(relic_result["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(relic_result["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    sizeable_count = 0
    max_abs_log_ratio = 0.0
    for row in kept:
        delta_index = int(np.argmin(np.abs(delta_values - float(row["delta"]))))
        uhat_index = int(np.argmin(np.abs(uhat_re_values - float(row["uhat_re"]))))
        ratio = float(ratio_grid[uhat_index, delta_index])
        if ratio > 0.0 and math.isfinite(ratio):
            abs_log_ratio = abs(math.log10(ratio))
            max_abs_log_ratio = max(max_abs_log_ratio, abs_log_ratio)
            if abs_log_ratio >= 0.1:
                sizeable_count += 1
    lines = [
        "Matched scalar overlay summary\n",
        "==============================\n\n",
        "1. Why the old lambda_m=1 points did not lie on the fixed slice\n",
        "---------------------------------------------------------------\n",
        f"The target slice is uhat_im = {MATCHED_UHAT_IM_TARGET:.6e}. The old lambda_m=1 benchmark projection produced uhat_im values that vary strongly with gk and rho and are generically far from that target, so those points are not members of the fixed-u_hat_im universal heatmap.\n",
    ]
    for gk in OVERLAY_GK_VALUES:
        subset = [row for row in old_overlay_rows if math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)]
        if subset:
            uhat_vals = np.array([float(row["uhat_im"]) for row in subset], dtype=float)
            lines.append(
                f"gk={gk:g}: old lambda_m=1 projection had uhat_im in [{float(np.min(uhat_vals)):.6e}, {float(np.max(uhat_vals)):.6e}]\n"
            )
    lines.extend(
        [
            "\n",
            "2. Perturbativity and branch structure\n",
            "--------------------------------------\n",
            f"Kept matched points for overlay: {len(kept)}\n",
            f"Discarded matched branch points: {len(discarded)}\n",
            f"Delta values with no real matched branch: {len(no_branch)}\n",
        ]
    )
    for gk in OVERLAY_GK_VALUES:
        subset = [row for row in matched_rows if math.isclose(float(row["gk"]), float(gk), abs_tol=1.0e-14)]
        kept_subset = [row for row in subset if bool(row["kept_for_overlay"])]
        discarded_subset = [row for row in subset if not bool(row["kept_for_overlay"]) and int(row["branch_sign"]) != 0]
        no_branch_subset = [row for row in subset if int(row["branch_sign"]) == 0]
        lines.append(
            f"gk={gk:g}: kept={len(kept_subset)}, discarded_nonpert_or_unstable={len(discarded_subset)}, no_real_branch={len(no_branch_subset)}\n"
        )
        if kept_subset:
            lambda_vals = np.array([float(row["lambda_m"]) for row in kept_subset], dtype=float)
            lines.append(
                f"  kept lambda_m range = [{float(np.min(lambda_vals)):.6e}, {float(np.max(lambda_vals)):.6e}]\n"
            )
    lines.extend(
        [
            "\n",
            "3. Passage through sizeable Omega_full/Omega_standard shifts\n",
            "-----------------------------------------------------------\n",
            f"Kept matched points with |log10(Omega_full/Omega_standard)| >= 0.1: {sizeable_count}\n",
            f"Maximum |log10(Omega_full/Omega_standard)| sampled along kept matched curves: {max_abs_log_ratio:.6e}\n",
            (
                "The matched scalar curves do pass through regions with sizeable fixed-slice relic shifts.\n"
                if sizeable_count > 0
                else "The matched scalar curves do not pass through regions with sizeable fixed-slice relic shifts in the scanned window.\n"
            ),
        ]
    )
    text = "".join(lines)
    MATCHED_SUMMARY_TXT.write_text(text, encoding="utf-8")
    return text


def evaluate_scalar_trajectories(
    rows: list[dict[str, float | bool]],
    args: argparse.Namespace,
    use_table_heff: bool,
    *,
    stage: RelicStage,
    fixed_uhat_im: float,
) -> list[dict[str, float | bool]]:
    evaluated: list[dict[str, float | bool]] = []
    x_grid = np.logspace(np.log10(float(args.x_initial)), np.log10(float(args.x_final)), int(stage.n_x_average))
    for row in rows:
        if not bool(row["in_window"]):
            continue
        alpha = float(row["alpha"])
        rho = float(row["rho"])
        uhat_re = float(row["uhat_re"])
        uhat_im = float(row["uhat_im"])
        tree_sigma_v = 4.0 * uhat_im / (float(args.M) ** 2)
        params = model_params_from_alpha(float(args.M), float(rho * args.M), alpha, mu=float(args.mu))
        cache = build_long_distance_thermal_cache(
            params,
            x_grid,
            y_max=float(stage.y_max),
            n_y_nodes=int(stage.n_y_nodes),
        )
        sigma_standard_grid = tree_sigma_v * cache.standard_reduced_sigma_grid
        standard_result = solve_boltzmann_from_sigma_grid(
            params,
            x_grid,
            sigma_standard_grid,
            gstar_mode="table",
            sqrt_gstar_table=str(args.sqrt_gstar_table),
            gstar_s=float(args.gstar_s_fallback),
            use_table_heff_for_yeq=bool(use_table_heff),
            rtol=float(stage.rtol),
            atol=float(stage.atol),
        )
        sigma_full_grid = full_sigma_grids_from_u_values(
            cache,
            np.array([u_from_hats(float(args.M), uhat_re, uhat_im)], dtype=complex),
            tree_sigma_v,
        )[0]
        full_result = solve_boltzmann_from_sigma_grid(
            params,
            x_grid,
            sigma_full_grid,
            gstar_mode="table",
            sqrt_gstar_table=str(args.sqrt_gstar_table),
            gstar_s=float(args.gstar_s_fallback),
            use_table_heff_for_yeq=bool(use_table_heff),
            rtol=float(stage.rtol),
            atol=float(stage.atol),
        )
        omega_standard = float(standard_result["omega_h2"])
        omega_full = float(full_result["omega_h2"])
        ratio = omega_full / omega_standard if omega_standard > 0.0 else math.nan
        near_full_contour = abs(omega_full / TARGET_OMEGA_H2 - 1.0) <= 0.25 if omega_full > 0.0 else False
        in_interesting_region = bool(
            bool(row["in_window"])
            and (
                near_full_contour
                or (ratio > 0.0 and abs(math.log10(ratio)) >= 0.1)
            )
        )
        evaluated.append(
            {
                **row,
                "omega_standard_actual": omega_standard,
                "omega_full_actual": omega_full,
                "ratio_actual": ratio,
                "near_full_contour": near_full_contour,
                "in_interesting_region": in_interesting_region,
                "on_fixed_uhat_im_slice": abs(uhat_im / fixed_uhat_im - 1.0) <= 0.05 if fixed_uhat_im > 0.0 else False,
            }
        )

    return evaluated


def summarize(
    args: argparse.Namespace,
    velocity_result: dict[str, object],
    imu_result: dict[str, object],
    pilot_result: dict[str, object],
    production_result: dict[str, object] | None,
    overlay_rows: list[dict[str, float | bool]],
    use_table_heff: bool,
    *,
    fixed_uhat_im: float,
    reference_tree_omega_h2: float,
    tree_sigma_v: float,
    scalar_eval: list[dict[str, float | bool]],
) -> str:
    lines: list[str] = []
    alpha_res = alpha_from_delta(float(args.rho), 0.0)
    final_relic = production_result if production_result is not None else pilot_result
    omega_standard = np.asarray(final_relic["omega_standard"], dtype=float)
    omega_full_grid = np.asarray(final_relic["omega_full_grid"], dtype=float)
    ratio_grid = omega_full_grid / omega_standard[None, :]
    finite_ratio = ratio_grid[np.isfinite(ratio_grid) & (ratio_grid > 0.0)]
    standard_roots = find_level_roots(np.asarray(final_relic["delta_values"], dtype=float), omega_standard, TARGET_OMEGA_H2)
    full_roots: list[float] = []
    for row in omega_full_grid:
        full_roots.extend(find_level_roots(np.asarray(final_relic["delta_values"], dtype=float), row, TARGET_OMEGA_H2))
    contour_shift = math.nan
    if standard_roots and full_roots:
        contour_shift = max(min(abs(full_root - std_root) for std_root in standard_roots) for full_root in full_roots)
    interesting_points = [row for row in scalar_eval if bool(row["in_interesting_region"])]
    fixed_slice_matches = [row for row in interesting_points if bool(row["on_fixed_uhat_im_slice"])]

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
            f"calibrated fixed uhat_im = M^2(-Im_u) = {fixed_uhat_im:.8e}\n",
            f"calibrated fixed -Im_u = {fixed_uhat_im / (REFERENCE_BENCHMARK_M**2):.8e} GeV^-2 at M=1 TeV\n",
            f"derived tree-level sigma_ann v_rel = -4 Im_u = {tree_sigma_v:.8e} GeV^-2\n",
            f"reference Omega_tree h^2 = {reference_tree_omega_h2:.8e}\n",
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

    if math.isfinite(float(pilot_result["elapsed_seconds"])):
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

    lines.append("Part C: relic-density resonance map\n")
    lines.append(
        f"  Omega_full/Omega_standard in [{np.nanmin(finite_ratio):.8e}, {np.nanmax(finite_ratio):.8e}]\n"
    )
    both_exist = bool(standard_roots) and bool(full_roots)
    lines.append(f"  Omega_standard h^2 = 0.12 contour exists: {bool(standard_roots)}\n")
    lines.append(f"  Omega_full h^2 = 0.12 contour exists: {bool(full_roots)}\n")
    lines.append(f"  both contours exist: {both_exist}\n")
    if both_exist:
        lines.append(f"  max nearest contour shift in delta = {contour_shift:.6f}\n")
    else:
        lines.append("  max nearest contour shift in delta = not available inside the scanned window\n")
    lines.append("\n")

    lines.append("Part D: scalar projection\n")
    in_window = [row for row in overlay_rows if bool(row["in_window"])]
    lines.append("  This projection figure is not a fixed-u_hat_im slice of the universal relic map.\n")
    lines.append(f"  in-window projection points: {len(in_window)} / {len(overlay_rows)}\n")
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

    lines.append("Part E: actual scalar trajectories with their own uhat_im\n")
    lines.append(f"  evaluated scalar points: {len(scalar_eval)}\n")
    lines.append(f"  interesting points after using actual uhat_im: {len(interesting_points)}\n")
    lines.append(f"  of those, points within 5% of the fixed uhat_im slice: {len(fixed_slice_matches)}\n")
    lines.append(
        "  lambda_h=1 scalar trajectories intersect the phenomenologically interesting universal region once actual uhat_im is accounted for: "
        f"{bool(interesting_points)}\n\n"
    )

    lines.append("Interpretation\n")
    lines.append("  The universal heatmaps are fixed-u_hat_im slices and should not be read as the colour of the scalar projection curves.\n")
    lines.append("  The separate scalar figure is therefore labelled as a projection into universal parameter space.\n")
    if interesting_points:
        best = min(interesting_points, key=lambda row: abs(float(row["omega_full_actual"]) / TARGET_OMEGA_H2 - 1.0))
        lines.append(
            f"  The closest interesting scalar point has gk={float(best['gk']):.3g}, rho={float(best['rho']):.4g}, "
            f"delta={float(best['delta']):+.5f}, uhat_re={float(best['uhat_re']):+.6e}, "
            f"uhat_im={float(best['uhat_im']):.6e}, Omega_full={float(best['omega_full_actual']):.6e}, "
            f"Omega_full/Omega_standard={float(best['ratio_actual']):.6e}.\n"
        )
    else:
        lines.append("  No lambda_h=1 trajectory point simultaneously enters the displayed window and remains phenomenologically interesting after using its actual uhat_im.\n")

    text = "".join(lines)
    SUMMARY_TXT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_TXT.write_text(text, encoding="utf-8")
    REPORT_TXT.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    args = parse_args()
    if args.pilot_only and args.production_only:
        raise SystemExit("Choose at most one of --pilot-only and --production-only.")
    if not args.sqrt_gstar_table.exists():
        raise FileNotFoundError(f"sqrt(gstar) table not found: {args.sqrt_gstar_table}")

    use_table_heff = auto_use_table_heff(args)
    calibration_stage = production_stage() if not args.pilot_only else pilot_stage()
    fixed_uhat_im, reference_tree_omega_h2 = calibrate_fixed_uhat_im(
        x_initial=float(args.x_initial),
        x_final=float(args.x_final),
        n_x_average=calibration_stage.n_x_average,
        sqrt_gstar_table=args.sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff,
        gstar_s_fallback=float(args.gstar_s_fallback),
        rtol=calibration_stage.rtol,
        atol=calibration_stage.atol,
    )
    tree_sigma_v = 4.0 * fixed_uhat_im / (REFERENCE_BENCHMARK_M**2)
    overlay_rows = build_scalar_overlay(args)
    matched_overlay_rows = build_matched_scalar_overlay()

    velocity_result = compute_velocity_maps(args, fixed_uhat_im=fixed_uhat_im)
    imu_result = compute_imu_companion(args)
    save_csv(OVERLAY_CSV, overlay_rows)
    save_csv(MATCHED_OVERLAY_CSV, matched_overlay_rows)
    save_csv(VELOCITY_CSV, velocity_result["rows"] + imu_result["rows"])
    plot_velocity_maps(velocity_result)
    plot_imu_companion(imu_result)
    plot_scalar_projection(overlay_rows, fixed_uhat_im=fixed_uhat_im)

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
        pilot_result = run_relic_stage(
            pilot_stage(),
            args,
            use_table_heff,
            fixed_uhat_im=fixed_uhat_im,
            tree_sigma_v=tree_sigma_v,
        )
        if args.pilot_only:
            save_csv(RELIC_CSV, pilot_result["rows"])
            scalar_eval = evaluate_scalar_trajectories(
                overlay_rows,
                args,
                use_table_heff,
                stage=pilot_stage(),
                fixed_uhat_im=fixed_uhat_im,
            )
            summarize(
                args,
                velocity_result,
                imu_result,
                pilot_result,
                None,
                overlay_rows,
                use_table_heff,
                fixed_uhat_im=fixed_uhat_im,
                reference_tree_omega_h2=reference_tree_omega_h2,
                tree_sigma_v=tree_sigma_v,
                scalar_eval=scalar_eval,
            )
            return

    if args.production_only or bool(pilot_result["pilot_useful"]):
        production_result = run_relic_stage(
            production_stage(),
            args,
            use_table_heff,
            fixed_uhat_im=fixed_uhat_im,
            tree_sigma_v=tree_sigma_v,
        )
        save_csv(RELIC_CSV, production_result["rows"])
        plot_relic_map(production_result)
        plot_matched_scalar_overlay(production_result, matched_overlay_rows)
        summarize_matched_overlay(matched_overlay_rows, production_result, overlay_rows)
    else:
        save_csv(RELIC_CSV, pilot_result["rows"])

    scalar_eval = evaluate_scalar_trajectories(
        overlay_rows,
        args,
        use_table_heff,
        stage=production_stage() if production_result is not None else pilot_stage(),
        fixed_uhat_im=fixed_uhat_im,
    )
    summarize(
        args,
        velocity_result,
        imu_result,
        pilot_result,
        production_result,
        overlay_rows,
        use_table_heff,
        fixed_uhat_im=fixed_uhat_im,
        reference_tree_omega_h2=reference_tree_omega_h2,
        tree_sigma_v=tree_sigma_v,
        scalar_eval=scalar_eval,
    )


if __name__ == "__main__":
    main()

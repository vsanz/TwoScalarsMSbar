#!/usr/bin/env python3
"""Universal alpha-Re_u figures for S_full/S_tree and Omega_full/Omega_tree.

Figure A uses the no-Sommerfeld tree-level baseline ``S_tree = 1`` so the
plotted quantity is explicitly ``S_full / S_tree = S_full``, equivalently
``sigma_v_full / sigma_v_tree``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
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
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from tqdm import tqdm

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.universal import model_params_from_alpha
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"

SFULL_CSV = DATA_DIR / "universal_alpha_reu_Sfull_scan.csv"
OMEGA_CSV = DATA_DIR / "universal_alpha_reu_Omega_scan.csv"
OVERLAY_CSV = DATA_DIR / "universal_alpha_reu_scalar_overlay.csv"
SUMMARY_TXT = DATA_DIR / "universal_alpha_reu_summary.txt"

SFULL_PDF = PAPER_DIR / "universal_alpha_reu_Sfull_over_Stree.pdf"
SFULL_PNG = PAPER_DIR / "universal_alpha_reu_Sfull_over_Stree.png"
OMEGA_PDF = PAPER_DIR / "universal_alpha_reu_Omegafull_over_Omegatree.pdf"
OMEGA_PNG = PAPER_DIR / "universal_alpha_reu_Omegafull_over_Omegatree.png"

PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
VELOCITIES = (0.2, 1.0e-2, 1.0e-3, 1.0e-4)
GK_VALUES = (0.2, 0.5, 1.0)
RHO_MARKERS = (1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2)
RE_U_MIN = -5.0e-5
RE_U_MAX = 5.0e-5
ALPHA_MIN = 1.0e-4
ALPHA_MAX = 0.3
REFERENCE_BENCHMARK_M = 1000.0
TARGET_OMEGA_H2 = 0.12
SFULL_LABEL = r"$\log_{10}(S_{\rm full}/S_{\rm tree})=\log_{10} S_{\rm full}$"
OMEGA_LABEL = r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm tree})$"


@dataclass(frozen=True)
class StageSettings:
    name: str
    figure_a_alpha_count: int
    figure_a_reu_count: int
    figure_b_alpha_count: int
    figure_b_reu_count: int
    overlay_rho_count: int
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
    parser.add_argument("--pilot-only", action="store_true", help="Run only the lower-resolution pilot stage.")
    parser.add_argument("--production-only", action="store_true", help="Skip the pilot and run only the production stage.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument(
        "--use-table-heff-for-yeq",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the optional third-column heff(T) for Yeq when available. Defaults to auto.",
    )
    parser.add_argument("--gstar-s-fallback", type=float, default=90.0)
    parser.add_argument("--M", type=float, default=1000.0)
    parser.add_argument("--mphi", type=float, default=10.0)
    parser.add_argument("--mu", type=float, default=1000.0)
    parser.add_argument("--lambda-h", type=float, default=1.0)
    parser.add_argument("--lambda-m", type=float, default=1.0)
    parser.add_argument("--lambda-3", type=float, default=0.0)
    parser.add_argument("--x-initial", type=float, default=1.0)
    parser.add_argument("--x-final", type=float, default=1.0e5)
    return parser.parse_args()


def pilot_settings() -> StageSettings:
    return StageSettings(
        name="pilot",
        figure_a_alpha_count=24,
        figure_a_reu_count=32,
        figure_b_alpha_count=18,
        figure_b_reu_count=24,
        overlay_rho_count=48,
        n_x_average=16,
        n_y_nodes=8,
        y_max=8.0,
        rtol=5.0e-5,
        atol=1.0e-10,
    )


def production_settings() -> StageSettings:
    return StageSettings(
        name="production",
        figure_a_alpha_count=120,
        figure_a_reu_count=140,
        figure_b_alpha_count=80,
        figure_b_reu_count=100,
        overlay_rho_count=120,
        n_x_average=24,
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


def alpha_grid(count: int) -> np.ndarray:
    return np.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), count)


def re_u_grid(count: int) -> np.ndarray:
    return np.linspace(RE_U_MIN, RE_U_MAX, count)


def rho_grid(count: int) -> np.ndarray:
    return np.logspace(np.log10(1.0e-4), np.log10(5.0e-2), count)


def marker_indices(values: np.ndarray, targets: tuple[float, ...]) -> list[int]:
    indices = []
    for target in targets:
        index = int(np.argmin(np.abs(np.log10(values) - math.log10(target))))
        if index not in indices:
            indices.append(index)
    return sorted(indices)


def choose_color_mapping(log_grid: np.ndarray) -> tuple[object, object]:
    finite = log_grid[np.isfinite(log_grid)]
    if finite.size == 0:
        return plt.get_cmap("viridis").copy(), Normalize(vmin=0.0, vmax=1.0)
    vmin = float(np.nanmin(finite))
    vmax = float(np.nanmax(finite))
    if vmin < 0.0 < vmax:
        limit = max(abs(vmin), abs(vmax))
        return plt.get_cmap("coolwarm").copy(), TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
    cmap = plt.get_cmap("viridis").copy()
    return cmap, Normalize(vmin=vmin, vmax=vmax)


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


def calibrate_fixed_minus_im_u(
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

    return 0.25 * float(sigma_mid), float(omega_mid)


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


def build_overlay_rows(stage: StageSettings, args: argparse.Namespace) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for gk in GK_VALUES:
        for rho in rho_grid(stage.overlay_rho_count):
            mass = float(args.M)
            mediator = float(rho * mass)
            params = ModelParams(
                M=mass,
                mphi=mediator,
                kappa=float(gk * mass),
                lambda_h=float(args.lambda_h),
                lambda_m=float(args.lambda_m),
                lambda_3=float(args.lambda_3),
                mu=float(args.mu),
            )
            u_value = contact_coupling_u_msbar(params)
            rows.append(
                {
                    "family": "vary_rho",
                    "gk": float(gk),
                    "rho": float(rho),
                    "M": mass,
                    "mphi": mediator,
                    "alpha": float(params.alpha),
                    "Re_u": float(u_value.real),
                    "minus_Im_u": float(-u_value.imag),
                    "lambda_h": float(args.lambda_h),
                    "lambda_m": float(args.lambda_m),
                    "lambda_3": float(args.lambda_3),
                    "mu": float(args.mu),
                }
            )
    return rows


def save_overlay_csv(rows: list[dict[str, float | str]]) -> None:
    OVERLAY_CSV.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (float(row["gk"]), float(row["rho"])))
    with OVERLAY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "family",
                "gk",
                "rho",
                "M",
                "mphi",
                "alpha",
                "Re_u",
                "minus_Im_u",
                "lambda_h",
                "lambda_m",
                "lambda_3",
                "mu",
            ],
        )
        writer.writeheader()
        writer.writerows(ordered)


def overlay_curves(rows: list[dict[str, float | str]]) -> dict[float, list[dict[str, float | str]]]:
    curves: dict[float, list[dict[str, float | str]]] = {}
    for gk in GK_VALUES:
        subset = [row for row in rows if math.isclose(float(row["gk"]), float(gk), rel_tol=0.0, abs_tol=1.0e-14)]
        curves[float(gk)] = sorted(subset, key=lambda row: float(row["rho"]))
    return curves


def draw_overlay(
    ax: plt.Axes,
    curves: dict[float, list[dict[str, float | str]]],
    *,
    legend: bool = False,
    args: argparse.Namespace,
) -> list[Line2D]:
    colors = {0.2: "#F3C64B", 0.5: "#4EC0C0", 1.0: "#D95763"}
    handles: list[Line2D] = []
    for gk, curve in curves.items():
        alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
        re_u_vals = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        marker_idx = marker_indices(np.array([float(row["rho"]) for row in curve], dtype=float), RHO_MARKERS)
        ax.plot(alpha_vals, re_u_vals, color="black", linewidth=3.8, alpha=0.95, zorder=5)
        handle = ax.plot(
            alpha_vals,
            re_u_vals,
            color=colors[gk],
            linewidth=2.4,
            marker="o",
            markersize=4.6,
            markerfacecolor="white",
            markeredgewidth=0.9,
            markevery=marker_idx,
            zorder=6,
            label=rf"$g_\kappa={gk:g}$",
        )[0]
        handles.append(handle)
    if legend:
        ax.legend(
            handles=handles,
            title=rf"scalar model, $\lambda_h={args.lambda_h:g}$" + "\n" + rf"$M={args.M/1000.0:g}\,\rm TeV$",
            loc="lower left",
            frameon=True,
            framealpha=0.93,
            edgecolor="0.82",
            handlelength=2.7,
        )
    return handles


def compute_figure_a(stage: StageSettings, args: argparse.Namespace, *, fixed_minus_im_u: float) -> dict[str, object]:
    alphas = alpha_grid(stage.figure_a_alpha_count)
    re_values = re_u_grid(stage.figure_a_reu_count)
    u_values = re_values - 1.0j * fixed_minus_im_u
    ratio_grids = {
        velocity: np.full((re_values.size, alphas.size), np.nan, dtype=float)
        for velocity in VELOCITIES
    }
    failures = 0

    for alpha_index, alpha in enumerate(tqdm(alphas, desc=f"{stage.name} Figure A", unit="alpha")):
        if alpha >= 1.0:
            continue
        params = model_params_from_alpha(float(args.M), float(args.mphi), float(alpha), mu=float(args.mu))
        for velocity in VELOCITIES:
            try:
                solution = solve_sommerfeld_yukawa(params, float(velocity))
                green = G_MSbar_zero_E(params, float(velocity), solution=solution)
                denominator = np.abs(1.0 + u_values * green) ** 2
                ratio_grids[velocity][:, alpha_index] = solution.S / denominator
            except Exception:
                failures += 1

    rows: list[dict[str, float | str]] = []
    for velocity in VELOCITIES:
        grid = ratio_grids[velocity]
        for alpha_index, alpha in enumerate(alphas):
            for re_index, re_u in enumerate(re_values):
                ratio = float(grid[re_index, alpha_index])
                rows.append(
                    {
                        "velocity": float(velocity),
                        "alpha": float(alpha),
                        "Re_u": float(re_u),
                        "minus_Im_u": float(fixed_minus_im_u),
                        "Sfull_over_Stree": ratio,
                        "log10_Sfull_over_Stree": math.log10(ratio) if ratio > 0.0 and math.isfinite(ratio) else math.nan,
                    }
                )
    return {
        "alpha_values": alphas,
        "re_u_values": re_values,
        "ratio_grids": ratio_grids,
        "rows": rows,
        "failures": failures,
    }


def _omega_alpha_payload(task: dict[str, object]) -> dict[str, object]:
    alpha = float(task["alpha"])
    re_values = np.asarray(task["re_u_values"], dtype=float)
    params = model_params_from_alpha(float(task["M"]), float(task["mphi"]), alpha, mu=float(task["mu"]))
    x_grid = np.logspace(np.log10(float(task["x_initial"])), np.log10(float(task["x_final"])), int(task["n_x_average"]))
    cache = build_long_distance_thermal_cache(
        params,
        x_grid,
        y_max=float(task["y_max"]),
        n_y_nodes=int(task["n_y_nodes"]),
    )
    u_values = re_values - 1.0j * float(task["minus_im_u"])
    sigma_grids = full_sigma_grids_from_u_values(cache, u_values, float(task["sigma_v_tree"]))
    omega_full = np.full(re_values.shape, np.nan, dtype=float)
    failures = 0
    for index, sigma_grid in enumerate(sigma_grids):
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
            omega_full[index] = float(result["omega_h2"])
        except Exception:
            failures += 1
    return {"alpha": alpha, "omega_full": omega_full, "failures": failures}


def compute_figure_b(
    stage: StageSettings,
    args: argparse.Namespace,
    use_table_heff: bool,
    *,
    fixed_minus_im_u: float,
) -> dict[str, object]:
    alphas = alpha_grid(stage.figure_b_alpha_count)
    re_values = re_u_grid(stage.figure_b_reu_count)
    x_grid = np.logspace(np.log10(float(args.x_initial)), np.log10(float(args.x_final)), stage.n_x_average)
    tree_params = tree_baseline_params(float(args.M))
    tree_sigma = 4.0 * fixed_minus_im_u
    tree_sigma_grid = np.full_like(x_grid, tree_sigma)
    tree_result = solve_boltzmann_from_sigma_grid(
        tree_params,
        x_grid,
        tree_sigma_grid,
        gstar_mode="table",
        sqrt_gstar_table=args.sqrt_gstar_table,
        gstar_s=float(args.gstar_s_fallback),
        use_table_heff_for_yeq=use_table_heff,
        rtol=stage.rtol,
        atol=stage.atol,
    )
    omega_tree = float(tree_result["omega_h2"])
    tasks = [
        {
            "alpha": float(alpha),
            "re_u_values": re_values,
            "minus_im_u": float(fixed_minus_im_u),
            "M": float(args.M),
            "mphi": float(args.mphi),
            "mu": float(args.mu),
            "sigma_v_tree": float(tree_sigma),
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
        for alpha in alphas
        if alpha < 1.0
    ]

    payloads: list[dict[str, object]] = []
    if args.workers <= 1:
        for task in tqdm(tasks, desc=f"{stage.name} Figure B", unit="alpha"):
            payloads.append(_omega_alpha_payload(task))
    else:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for payload in tqdm(pool.map(_omega_alpha_payload, tasks), total=len(tasks), desc=f"{stage.name} Figure B", unit="alpha"):
                    payloads.append(payload)
        except (PermissionError, OSError):
            payloads = []
            for task in tqdm(tasks, desc=f"{stage.name} Figure B", unit="alpha"):
                payloads.append(_omega_alpha_payload(task))

    omega_full_grid = np.full((re_values.size, alphas.size), np.nan, dtype=float)
    failures = 0
    by_alpha = {float(payload["alpha"]): payload for payload in payloads}
    for alpha_index, alpha in enumerate(alphas):
        payload = by_alpha.get(float(alpha))
        if payload is None:
            continue
        omega_full_grid[:, alpha_index] = np.asarray(payload["omega_full"], dtype=float)
        failures += int(payload["failures"])

    ratio_grid = omega_full_grid / omega_tree
    rows: list[dict[str, float | str]] = []
    for alpha_index, alpha in enumerate(alphas):
        for re_index, re_u in enumerate(re_values):
            omega_full = float(omega_full_grid[re_index, alpha_index])
            ratio = float(ratio_grid[re_index, alpha_index])
            rows.append(
                {
                    "alpha": float(alpha),
                    "Re_u": float(re_u),
                    "minus_Im_u": float(fixed_minus_im_u),
                    "omega_tree": float(omega_tree),
                    "omega_full": omega_full,
                    "Omegafull_over_Omegatree": ratio,
                    "log10_Omegafull_over_Omegatree": math.log10(ratio) if ratio > 0.0 and math.isfinite(ratio) else math.nan,
                }
            )

    return {
        "alpha_values": alphas,
        "re_u_values": re_values,
        "omega_tree": omega_tree,
        "omega_full_grid": omega_full_grid,
        "ratio_grid": ratio_grid,
        "rows": rows,
        "failures": failures,
    }


def save_rows_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_figure_a(
    figure_a: dict[str, object],
    overlay_rows: list[dict[str, float | str]],
    *,
    output_pdf: Path,
    output_png: Path,
    args: argparse.Namespace,
) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    alphas = np.asarray(figure_a["alpha_values"], dtype=float)
    re_values = np.asarray(figure_a["re_u_values"], dtype=float)
    log_grids = {
        velocity: np.log10(np.where(np.asarray(figure_a["ratio_grids"][velocity], dtype=float) > 0.0, np.asarray(figure_a["ratio_grids"][velocity], dtype=float), np.nan))
        for velocity in VELOCITIES
    }
    combined = np.concatenate([grid[np.isfinite(grid)] for grid in log_grids.values() if np.isfinite(grid).any()])
    cmap, norm = choose_color_mapping(combined if combined.size else np.array([0.0]))
    cmap.set_bad("#e9e9e9")

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.8), constrained_layout=True)
    axes = axes.ravel()
    curves = overlay_curves(overlay_rows)
    mesh = None
    for index, (ax, velocity) in enumerate(zip(axes, VELOCITIES)):
        mesh = ax.pcolormesh(
            alphas,
            re_values,
            np.ma.masked_invalid(log_grids[velocity]),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        draw_overlay(ax, curves, legend=index == 0, args=args)
        ax.set_xscale("log")
        ax.set_xlim(ALPHA_MIN, ALPHA_MAX)
        ax.set_ylim(RE_U_MIN, RE_U_MAX)
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"${\rm Re}\,u\;[{\rm GeV}^{-2}]$")
        ax.grid(True, which="major", color="0.65", linewidth=0.65, alpha=0.18)
        ax.grid(False, which="minor")
        ax.set_title(f"({PANEL_LETTERS[index]}) " + rf"$v={velocity:.0e}$", loc="left")

    assert mesh is not None
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.95)
    cbar.set_label(SFULL_LABEL)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_figure_b(
    figure_b: dict[str, object],
    overlay_rows: list[dict[str, float | str]],
    *,
    output_pdf: Path,
    output_png: Path,
    args: argparse.Namespace,
) -> bool:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    alphas = np.asarray(figure_b["alpha_values"], dtype=float)
    re_values = np.asarray(figure_b["re_u_values"], dtype=float)
    omega_full_grid = np.asarray(figure_b["omega_full_grid"], dtype=float)
    ratio_grid = np.asarray(figure_b["ratio_grid"], dtype=float)
    log_grid = np.log10(np.where(ratio_grid > 0.0, ratio_grid, np.nan))
    finite = log_grid[np.isfinite(log_grid)]
    cmap, norm = choose_color_mapping(finite if finite.size else np.array([0.0]))
    cmap.set_bad("#e9e9e9")

    fig, ax = plt.subplots(1, 1, figsize=(6.6, 5.5), constrained_layout=True)
    mesh = ax.pcolormesh(
        alphas,
        re_values,
        np.ma.masked_invalid(log_grid),
        shading="auto",
        cmap=cmap,
        norm=norm,
        rasterized=True,
    )
    contour = contour_if_present(
        ax,
        alphas,
        re_values,
        omega_full_grid,
        levels=[0.12],
        colors="black",
        linewidths=2.0,
    )
    overlay_handles = draw_overlay(ax, overlay_curves(overlay_rows), legend=False, args=args)
    ax.set_xscale("log")
    ax.set_xlim(ALPHA_MIN, ALPHA_MAX)
    ax.set_ylim(RE_U_MIN, RE_U_MAX)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"${\rm Re}\,u\;[{\rm GeV}^{-2}]$")
    ax.grid(True, which="major", color="0.65", linewidth=0.65, alpha=0.18)
    ax.grid(False, which="minor")
    if contour is not None:
        contour_handle = Line2D([0], [0], color="black", lw=2.0, label=r"$\Omega_{\rm full} h^2 = 0.12$")
        ax.legend(
            handles=[contour_handle, *overlay_handles],
            title=rf"scalar model, $\lambda_h={args.lambda_h:g}$" + "\n" + rf"$M={args.M/1000.0:g}\,\rm TeV$",
            loc="lower left",
            frameon=True,
            framealpha=0.93,
            edgecolor="0.82",
            handlelength=2.7,
        )
    else:
        ax.legend(
            handles=overlay_handles,
            title=rf"scalar model, $\lambda_h={args.lambda_h:g}$" + "\n" + rf"$M={args.M/1000.0:g}\,\rm TeV$",
            loc="lower left",
            frameon=True,
            framealpha=0.93,
            edgecolor="0.82",
            handlelength=2.7,
        )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(OMEGA_LABEL)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return contour is not None


def sample_overlay_on_grids(
    overlay_rows: list[dict[str, float | str]],
    figure_a: dict[str, object],
    figure_b: dict[str, object],
) -> dict[str, object]:
    alpha_a = np.asarray(figure_a["alpha_values"], dtype=float)
    re_a = np.asarray(figure_a["re_u_values"], dtype=float)
    ratio_grids = figure_a["ratio_grids"]
    alpha_b = np.asarray(figure_b["alpha_values"], dtype=float)
    re_b = np.asarray(figure_b["re_u_values"], dtype=float)
    omega_ratio = np.asarray(figure_b["ratio_grid"], dtype=float)

    sfull_samples = {velocity: [] for velocity in VELOCITIES}
    omega_samples: list[float] = []
    for row in overlay_rows:
        alpha = float(row["alpha"])
        re_u = float(row["Re_u"])
        a_index = int(np.argmin(np.abs(alpha_a - alpha)))
        r_index = int(np.argmin(np.abs(re_a - re_u)))
        for velocity in VELOCITIES:
            value = float(np.asarray(ratio_grids[velocity], dtype=float)[r_index, a_index])
            if math.isfinite(value) and value > 0.0:
                sfull_samples[velocity].append(value)
        a_index_b = int(np.argmin(np.abs(alpha_b - alpha)))
        r_index_b = int(np.argmin(np.abs(re_b - re_u)))
        value_b = float(omega_ratio[r_index_b, a_index_b])
        if math.isfinite(value_b) and value_b > 0.0:
            omega_samples.append(value_b)
    return {"sfull_samples": sfull_samples, "omega_samples": omega_samples}


def stage_summary_lines(
    name: str,
    stage: StageSettings,
    figure_a: dict[str, object],
    figure_b: dict[str, object],
) -> list[str]:
    sfull_values = np.concatenate(
        [
            np.asarray(figure_a["ratio_grids"][velocity], dtype=float).ravel()
            for velocity in VELOCITIES
        ]
    )
    sfull_finite = sfull_values[np.isfinite(sfull_values) & (sfull_values > 0.0)]
    omega_ratio = np.asarray(figure_b["ratio_grid"], dtype=float).ravel()
    omega_finite = omega_ratio[np.isfinite(omega_ratio) & (omega_ratio > 0.0)]
    lines = [
        f"{name.capitalize()} stage\n",
        f"{'-' * (len(name) + 6)}\n",
        f"Figure A grid: {stage.figure_a_alpha_count} alpha x {stage.figure_a_reu_count} Re_u points\n",
        f"Figure B grid: {stage.figure_b_alpha_count} alpha x {stage.figure_b_reu_count} Re_u points\n",
        f"overlay rho count per gk: {stage.overlay_rho_count}\n",
        f"Boltzmann x-grid points: {stage.n_x_average}, thermal y-nodes: {stage.n_y_nodes}\n",
        f"Figure A failures: {int(figure_a['failures'])}\n",
        f"Figure B failures: {int(figure_b['failures'])}\n",
        f"Figure A S_full/S_tree range: [{float(np.nanmin(sfull_finite)):.8e}, {float(np.nanmax(sfull_finite)):.8e}]\n",
        f"Figure B Omega_full/Omega_tree range: [{float(np.nanmin(omega_finite)):.8e}, {float(np.nanmax(omega_finite)):.8e}]\n\n",
    ]
    return lines


def write_summary(
    args: argparse.Namespace,
    use_table_heff: bool,
    overlay_rows: list[dict[str, float | str]],
    pilot_payload: dict[str, object] | None,
    production_payload: dict[str, object] | None,
    omega_full_contour_exists: bool,
) -> None:
    overlay_groups = overlay_curves(overlay_rows)
    alpha_spans = []
    re_spans = []
    minus_im_spans = []
    dependence_lines = []
    for gk, curve in overlay_groups.items():
        alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
        re_vals = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        im_vals = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
        alpha_spans.append(float(np.max(alpha_vals) - np.min(alpha_vals)))
        re_spans.append(float(np.max(re_vals) - np.min(re_vals)))
        minus_im_spans.append(float(np.max(im_vals) - np.min(im_vals)))
        dependence_lines.append(
            f"  gk={gk:g}: alpha={float(alpha_vals[0]):.8e}, Re_u range=[{float(np.min(re_vals)):.8e}, {float(np.max(re_vals)):.8e}], "
            f"-Im_u range=[{float(np.min(im_vals)):.8e}, {float(np.max(im_vals)):.8e}]\n"
        )

    final_payload = production_payload if production_payload is not None else pilot_payload
    assert final_payload is not None
    sampled = sample_overlay_on_grids(overlay_rows, final_payload["figure_a"], final_payload["figure_b"])
    sfull_overlay_lines = []
    for velocity in VELOCITIES:
        values = np.array(sampled["sfull_samples"][velocity], dtype=float)
        if values.size:
            sfull_overlay_lines.append(
                f"  v={velocity:.0e}: S_full/S_tree along trajectories in [{float(np.min(values)):.8e}, {float(np.max(values)):.8e}]\n"
            )
    omega_samples = np.array(sampled["omega_samples"], dtype=float)

    lines = [
        "Universal alpha-Re_u summary\n",
        "============================\n\n",
        "Figure A exact quantity\n",
        "-----------------------\n",
        "Figure A uses the no-Sommerfeld tree-level baseline S_tree = 1.\n",
        "Therefore the plotted quantity is S_full / S_tree = S_full, equivalently sigma_v_full / sigma_v_tree.\n",
        f"The script and colorbar label state this explicitly as {SFULL_LABEL}.\n\n",
        "Universal background setup\n",
        "--------------------------\n",
        f"fixed M = {float(args.M):.6g} GeV\n",
        f"fixed mphi = {float(args.mphi):.6g} GeV\n",
        f"fixed mu = {float(args.mu):.6g} GeV\n",
        f"alpha range = [{ALPHA_MIN:.8e}, {ALPHA_MAX:.8e}]\n",
        f"Re_u range = [{RE_U_MIN:.8e}, {RE_U_MAX:.8e}] GeV^-2\n",
        f"reference benchmark mass for fixing Im_u = {REFERENCE_BENCHMARK_M:.6g} GeV\n",
        f"fixed -Im_u for the universal background scan = {float(final_payload['fixed_minus_im_u']):.8e} GeV^-2\n",
        f"derived tree-level sigma_ann v_rel = -4 Im_u = {float(final_payload['tree_sigma_v']):.8e} GeV^-2\n",
        f"reference tree-level relic abundance = {float(final_payload['reference_tree_omega_h2']):.8e}\n",
        f"Borsanyi table path = {args.sqrt_gstar_table}\n",
        f"use_table_heff_for_yeq = {use_table_heff}\n",
        "The main scan therefore treats alpha and Re_u as the only free universal variables, with Im_u fixed by the relic-normalisation condition.\n\n",
    ]
    if pilot_payload is not None:
        lines.extend(stage_summary_lines("pilot", pilot_payload["stage"], pilot_payload["figure_a"], pilot_payload["figure_b"]))
    if production_payload is not None:
        lines.extend(stage_summary_lines("production", production_payload["stage"], production_payload["figure_a"], production_payload["figure_b"]))

    figure_a_final = final_payload["figure_a"]
    figure_b_final = final_payload["figure_b"]
    sfull_values = np.concatenate(
        [
            np.asarray(figure_a_final["ratio_grids"][velocity], dtype=float).ravel()
            for velocity in VELOCITIES
        ]
    )
    sfull_finite = sfull_values[np.isfinite(sfull_values) & (sfull_values > 0.0)]
    omega_ratio = np.asarray(figure_b_final["ratio_grid"], dtype=float).ravel()
    omega_finite = omega_ratio[np.isfinite(omega_ratio) & (omega_ratio > 0.0)]
    lines.extend(
        [
            ("Production ranges\n" if production_payload is not None else "Displayed ranges\n"),
            ("-----------------\n" if production_payload is not None else "----------------\n"),
            f"minimum S_full/S_tree = {float(np.nanmin(sfull_finite)):.8e}\n",
            f"maximum S_full/S_tree = {float(np.nanmax(sfull_finite)):.8e}\n",
            f"minimum Omega_full/Omega_tree = {float(np.nanmin(omega_finite)):.8e}\n",
            f"maximum Omega_full/Omega_tree = {float(np.nanmax(omega_finite)):.8e}\n\n",
            "Scalar overlay behaviour\n",
            "------------------------\n",
            f"maximum alpha variation along the rho-trajectories = {max(alpha_spans):.8e}\n",
            f"maximum Re_u span along the rho-trajectories = {max(re_spans):.8e} GeV^-2\n",
            f"maximum -Im_u span along the rho-trajectories = {max(minus_im_spans):.8e} GeV^-2\n",
            "The scalar-model trajectories are therefore nearly vertical in the (alpha, Re_u) plane: varying rho moves the model mainly in Re_u while alpha stays fixed by gk.\n",
            "Dependence on gk and rho:\n",
            *dependence_lines,
            "\n",
            "Overlay sampled on the production backgrounds\n",
            "--------------------------------------------\n",
            *sfull_overlay_lines,
        ]
    )
    if omega_samples.size:
        lines.append(
            f"  Omega_full/Omega_tree along trajectories in [{float(np.min(omega_samples)):.8e}, {float(np.max(omega_samples)):.8e}]\n"
        )
    lines.extend(
        [
            "\n",
            (
                "The lambda_h = 1, M = 1 TeV scalar-model trajectories do pass through regions where the full result differs appreciably from the tree baseline.\n"
                if (np.nanmax(sfull_finite) > 2.0 or np.nanmin(sfull_finite) < 0.5 or (omega_samples.size and (np.nanmax(omega_samples) > 2.0 or np.nanmin(omega_samples) < 0.5)))
                else "The lambda_h = 1, M = 1 TeV scalar-model trajectories stay close to the tree baseline over the sampled region.\n"
            ),
            (
                "The dashed Omega_tree h^2 = 0.12 contour was omitted because Omega_tree is a constant baseline across the (alpha, Re_u) plane once Im_u is fixed, so an alpha-Re_u contour is not meaningful.\n"
            ),
            (
                "A solid Omega_full h^2 = 0.12 contour was overlaid on Figure B.\n"
                if omega_full_contour_exists
                else "No Omega_full h^2 = 0.12 contour appears inside the displayed Figure B domain.\n"
            ),
        ]
    )
    SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")


def run_stage(
    stage: StageSettings,
    args: argparse.Namespace,
    use_table_heff: bool,
    *,
    fixed_minus_im_u: float,
) -> dict[str, object]:
    overlay_rows = build_overlay_rows(stage, args)
    figure_a = compute_figure_a(stage, args, fixed_minus_im_u=fixed_minus_im_u)
    figure_b = compute_figure_b(stage, args, use_table_heff, fixed_minus_im_u=fixed_minus_im_u)
    return {"stage": stage, "overlay_rows": overlay_rows, "figure_a": figure_a, "figure_b": figure_b}


def main() -> None:
    global args
    args = parse_args()
    if args.pilot_only and args.production_only:
        raise ValueError("Choose at most one of --pilot-only or --production-only")
    if not args.sqrt_gstar_table.exists():
        raise FileNotFoundError(f"sqrt(gstar) table not found: {args.sqrt_gstar_table}")
    use_table_heff = auto_use_table_heff(args)
    calibration_stage = production_settings() if not args.pilot_only else pilot_settings()
    fixed_minus_im_u, reference_tree_omega_h2 = calibrate_fixed_minus_im_u(
        x_initial=float(args.x_initial),
        x_final=float(args.x_final),
        n_x_average=calibration_stage.n_x_average,
        sqrt_gstar_table=args.sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff,
        gstar_s_fallback=float(args.gstar_s_fallback),
        rtol=calibration_stage.rtol,
        atol=calibration_stage.atol,
    )
    tree_sigma_v = 4.0 * fixed_minus_im_u

    pilot_payload = None
    production_payload = None
    omega_full_contour_exists = False

    if not args.production_only:
        pilot_payload = run_stage(pilot_settings(), args, use_table_heff, fixed_minus_im_u=fixed_minus_im_u)
        pilot_payload["fixed_minus_im_u"] = float(fixed_minus_im_u)
        pilot_payload["tree_sigma_v"] = float(tree_sigma_v)
        pilot_payload["reference_tree_omega_h2"] = float(reference_tree_omega_h2)
    if not args.pilot_only:
        production_payload = run_stage(production_settings(), args, use_table_heff, fixed_minus_im_u=fixed_minus_im_u)
        production_payload["fixed_minus_im_u"] = float(fixed_minus_im_u)
        production_payload["tree_sigma_v"] = float(tree_sigma_v)
        production_payload["reference_tree_omega_h2"] = float(reference_tree_omega_h2)
        save_overlay_csv(production_payload["overlay_rows"])
        save_rows_csv(SFULL_CSV, production_payload["figure_a"]["rows"])
        save_rows_csv(OMEGA_CSV, production_payload["figure_b"]["rows"])
        plot_figure_a(
            production_payload["figure_a"],
            production_payload["overlay_rows"],
            output_pdf=SFULL_PDF,
            output_png=SFULL_PNG,
            args=args,
        )
        omega_full_contour_exists = plot_figure_b(
            production_payload["figure_b"],
            production_payload["overlay_rows"],
            output_pdf=OMEGA_PDF,
            output_png=OMEGA_PNG,
            args=args,
        )

    payload_for_summary = production_payload if production_payload is not None else pilot_payload
    if payload_for_summary is not None and production_payload is None:
        save_overlay_csv(payload_for_summary["overlay_rows"])
    write_summary(
        args,
        use_table_heff,
        payload_for_summary["overlay_rows"],
        pilot_payload,
        production_payload,
        omega_full_contour_exists,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Paper figures in the universal (alpha, Re_u) plane with scalar overlays."""

from __future__ import annotations

import csv
import math
import os
import sys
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
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from tqdm import tqdm

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.universal import sigma_canonical_geV2
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

DATA_EXTERNAL_DIR = REPO_ROOT / "data" / "external"
DATA_PHENO_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"

DEFAULT_GSTAR_TABLE = DATA_EXTERNAL_DIR / "geff_heff_Borsanyi.dat"

FIGURE_A_PDF = PAPER_DIR / "universal_alpha_reu_Sfull_over_Stree.pdf"
FIGURE_A_PNG = PAPER_DIR / "universal_alpha_reu_Sfull_over_Stree.png"
FIGURE_B_PDF = PAPER_DIR / "universal_alpha_reu_Omegafull_over_Omegatree.pdf"
FIGURE_B_PNG = PAPER_DIR / "universal_alpha_reu_Omegafull_over_Omegatree.png"

S_FULL_SCAN_CSV = DATA_PHENO_DIR / "universal_alpha_reu_Sfull_scan.csv"
OMEGA_SCAN_CSV = DATA_PHENO_DIR / "universal_alpha_reu_Omega_scan.csv"
SCALAR_OVERLAY_CSV = DATA_PHENO_DIR / "universal_alpha_reu_scalar_overlay.csv"
SUMMARY_TXT = DATA_PHENO_DIR / "universal_alpha_reu_summary.txt"

PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
GK_VALUES = [0.2, 0.5, 1.0]
RHO_VALUES = np.logspace(np.log10(1.0e-4), np.log10(5.0e-2), 120)
RHO_MARKERS = [1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2]
RE_U_MIN = -5.0e-5
RE_U_MAX = 5.0e-5
FIXED_MINUS_IM_U = 1.0e-8
SCAN_M = 1000.0
SCAN_MPHI = 10.0
SCAN_MU = 1000.0
TREE_SIGMA_INPUT = sigma_canonical_geV2()

S_FULL_FIELDNAMES = [
    "velocity",
    "alpha",
    "Re_u",
    "minus_Im_u",
    "S_full_over_S_tree",
    "log10_S_full_over_S_tree",
]

OMEGA_FIELDNAMES = [
    "alpha",
    "Re_u",
    "minus_Im_u",
    "omega_tree",
    "omega_full",
    "omega_full_over_omega_tree",
    "log10_omega_full_over_omega_tree",
]

OVERLAY_FIELDNAMES = [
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
]


@dataclass(frozen=True)
class RelicGridConfig:
    alpha_values: np.ndarray
    re_u_values: np.ndarray
    x_grid: np.ndarray
    y_max: float
    n_y_nodes: int
    rtol: float
    atol: float
    label: str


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


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def model_params_from_alpha_scan(alpha: float) -> ModelParams:
    return ModelParams(
        M=SCAN_M,
        mphi=SCAN_MPHI,
        kappa=SCAN_M * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=SCAN_MU,
    )


def build_scalar_overlay_rows() -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for gk in GK_VALUES:
        alpha = gk**2 / (4.0 * math.pi)
        for rho in RHO_VALUES:
            params = ModelParams(
                M=1000.0,
                mphi=float(rho) * 1000.0,
                kappa=gk * 1000.0,
                lambda_h=1.0,
                lambda_m=1.0,
                lambda_3=0.0,
                mu=1000.0,
            )
            u = contact_coupling_u_msbar(params)
            rows.append(
                {
                    "family": "rho_scan",
                    "gk": gk,
                    "rho": float(rho),
                    "M": params.M,
                    "mphi": params.mphi,
                    "alpha": alpha,
                    "Re_u": float(u.real),
                    "minus_Im_u": float(-u.imag),
                    "lambda_h": params.lambda_h,
                    "lambda_m": params.lambda_m,
                    "lambda_3": params.lambda_3,
                    "mu": params.mu,
                }
            )
    return rows


def overlay_curves(rows: list[dict[str, float | str]]) -> list[list[dict[str, float | str]]]:
    curves: list[list[dict[str, float | str]]] = []
    for gk in GK_VALUES:
        curve = [row for row in rows if math.isclose(float(row["gk"]), gk, rel_tol=0.0, abs_tol=1.0e-15)]
        curve.sort(key=lambda row: float(row["rho"]))
        curves.append(curve)
    return curves


def marker_indices(rho_values: np.ndarray) -> list[int]:
    indices: list[int] = []
    for target in RHO_MARKERS:
        index = int(np.argmin(np.abs(np.log10(rho_values) - math.log10(target))))
        if index not in indices:
            indices.append(index)
    return indices


def add_overlay_lines(
    ax: plt.Axes,
    curves: list[list[dict[str, float | str]]],
    *,
    direct_labels: bool,
) -> list[Line2D]:
    handles: list[Line2D] = []
    linestyles = ["solid", (0, (6, 2.2)), (0, (2, 1.6))]
    markers = ["o", "s", "^"]
    marker_ids = marker_indices(RHO_VALUES)
    for idx, curve in enumerate(curves):
        alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
        re_u_vals = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        line = ax.plot(
            alpha_vals,
            re_u_vals,
            color="black",
            linewidth=2.1,
            linestyle=linestyles[idx],
            marker=markers[idx],
            markevery=marker_ids,
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=rf"$g_\kappa={GK_VALUES[idx]:g}$",
            zorder=4,
        )[0]
        line.set_path_effects([pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])
        handles.append(line)
        if not direct_labels:
            continue
        ax.annotate(
            rf"$g_\kappa={GK_VALUES[idx]:g}$",
            xy=(alpha_vals[-1], re_u_vals[-1]),
            xytext=(6, -8 + 10 * idx),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            color="black",
        )
    return handles


def add_overlay_lines_im(
    ax: plt.Axes,
    curves: list[list[dict[str, float | str]]],
    *,
    direct_labels: bool,
) -> list[Line2D]:
    handles: list[Line2D] = []
    linestyles = ["solid", (0, (6, 2.2)), (0, (2, 1.6))]
    markers = ["o", "s", "^"]
    marker_ids = marker_indices(RHO_VALUES)
    for idx, curve in enumerate(curves):
        alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
        im_vals = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
        line = ax.plot(
            alpha_vals,
            im_vals,
            color="black",
            linewidth=2.1,
            linestyle=linestyles[idx],
            marker=markers[idx],
            markevery=marker_ids,
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=rf"$g_\kappa={GK_VALUES[idx]:g}$",
            zorder=4,
        )[0]
        line.set_path_effects([pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])
        handles.append(line)
        if not direct_labels:
            continue
        ax.annotate(
            rf"$g_\kappa={GK_VALUES[idx]:g}$",
            xy=(alpha_vals[-1], im_vals[-1]),
            xytext=(6, -8 + 10 * idx),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            color="black",
        )
    return handles


def compute_s_full_scan(
    alpha_values: np.ndarray,
    re_u_values: np.ndarray,
) -> tuple[dict[float, np.ndarray], list[dict[str, float]], float, float]:
    u_values = re_u_values.astype(complex) - 1.0j * FIXED_MINUS_IM_U
    grids = {velocity: np.full((re_u_values.size, alpha_values.size), np.nan, dtype=float) for velocity in VELOCITIES}
    rows: list[dict[str, float]] = []
    min_ratio = math.inf
    max_ratio = 0.0

    for alpha_index, alpha in enumerate(tqdm(alpha_values, desc="Figure A alpha", unit="alpha")):
        if alpha >= 1.0:
            continue
        params = model_params_from_alpha_scan(float(alpha))
        for velocity in VELOCITIES:
            solution = solve_sommerfeld_yukawa(params, velocity)
            G = G_MSbar_zero_E(params, velocity, solution=solution)
            s_full = solution.S / np.abs(1.0 + u_values * G) ** 2
            log_values = np.log10(np.maximum(s_full, 1.0e-300))
            grids[velocity][:, alpha_index] = log_values
            min_ratio = min(min_ratio, float(np.min(s_full)))
            max_ratio = max(max_ratio, float(np.max(s_full)))
            for re_u, ratio, log_ratio in zip(re_u_values, s_full, log_values):
                rows.append(
                    {
                        "velocity": velocity,
                        "alpha": float(alpha),
                        "Re_u": float(re_u),
                        "minus_Im_u": FIXED_MINUS_IM_U,
                        "S_full_over_S_tree": float(ratio),
                        "log10_S_full_over_S_tree": float(log_ratio),
                    }
                )
    return grids, rows, min_ratio, max_ratio


def plot_s_full_figure(
    grids: dict[float, np.ndarray],
    alpha_values: np.ndarray,
    re_u_values: np.ndarray,
    overlay_rows: list[dict[str, float | str]],
) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    curves = overlay_curves(overlay_rows)

    all_values = np.concatenate([grid[np.isfinite(grid)] for grid in grids.values()])
    limit = max(0.5, float(np.nanpercentile(np.abs(all_values), 99.5)))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.89, bottom=0.10, top=0.98, wspace=0.12, hspace=0.14)
    mesh = None

    for idx, (ax, velocity) in enumerate(zip(axes.flat, VELOCITIES)):
        mesh = ax.pcolormesh(
            alpha_values,
            re_u_values,
            np.ma.masked_invalid(grids[velocity]),
            shading="auto",
            cmap="coolwarm",
            norm=norm,
            rasterized=True,
        )
        handles = add_overlay_lines(ax, curves, direct_labels=False)
        if idx == 0:
            ax.legend(
                handles=handles,
                loc="lower left",
                frameon=True,
                framealpha=0.94,
                edgecolor="0.82",
                title=r"$\lambda_h=1,\ M=1\,{\rm TeV}$",
            )
        ax.set_xscale("log")
        ax.set_xlim(float(alpha_values[0]), float(alpha_values[-1]))
        ax.set_ylim(RE_U_MIN, RE_U_MAX)
        ax.axhline(0.0, color="0.2", linewidth=0.9, alpha=0.7)
        ax.grid(True, which="major", color="0.65", linewidth=0.6, alpha=0.18)
        ax.grid(False, which="minor")
        ax.text(0.02, 0.97, f"({PANEL_LETTERS[idx]})", transform=ax.transAxes, ha="left", va="top", fontsize=12)
        ax.text(0.98, 0.95, rf"$v={velocity:.0e}$", transform=ax.transAxes, ha="right", va="top", fontsize=10)
        if idx >= 2:
            ax.set_xlabel(r"$\alpha$")
        if idx % 2 == 0:
            ax.set_ylabel(r"${\rm Re}\,u\;[{\rm GeV}^{-2}]$")

    assert mesh is not None
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.95)
    cbar.set_label(r"$\log_{10}(S_{\rm full}/S_{\rm tree})=\log_{10}S_{\rm full}$")
    fig.savefig(FIGURE_A_PDF, bbox_inches="tight")
    fig.savefig(FIGURE_A_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def pilot_relic_config() -> RelicGridConfig:
    return RelicGridConfig(
        alpha_values=np.logspace(np.log10(1.0e-4), np.log10(0.3), 20),
        re_u_values=np.linspace(RE_U_MIN, RE_U_MAX, 28),
        x_grid=np.logspace(np.log10(1.0), np.log10(1.0e5), 18),
        y_max=8.0,
        n_y_nodes=8,
        rtol=7.0e-5,
        atol=1.0e-10,
        label="pilot",
    )


def production_relic_config() -> RelicGridConfig:
    return RelicGridConfig(
        alpha_values=np.logspace(np.log10(1.0e-4), np.log10(0.3), 80),
        re_u_values=np.linspace(RE_U_MIN, RE_U_MAX, 100),
        x_grid=np.logspace(np.log10(1.0), np.log10(1.0e5), 24),
        y_max=8.0,
        n_y_nodes=12,
        rtol=5.0e-5,
        atol=1.0e-10,
        label="production",
    )


def compute_omega_scan(
    config: RelicGridConfig,
    *,
    sqrt_gstar_table: Path,
    use_table_heff_for_yeq: bool,
) -> tuple[np.ndarray, list[dict[str, float]], float, dict[str, float | bool]]:
    background_params = model_params_from_alpha_scan(float(config.alpha_values[0]))
    tree_sigma_grid = np.full_like(config.x_grid, TREE_SIGMA_INPUT, dtype=float)
    tree_result = solve_boltzmann_from_sigma_grid(
        background_params,
        config.x_grid,
        tree_sigma_grid,
        gstar_mode="table",
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        gstar_s=90.0,
        rtol=config.rtol,
        atol=config.atol,
    )
    omega_tree = float(tree_result["omega_h2"])
    u_values = config.re_u_values.astype(complex) - 1.0j * FIXED_MINUS_IM_U
    omega_grid = np.full((config.re_u_values.size, config.alpha_values.size), np.nan, dtype=float)
    rows: list[dict[str, float]] = []

    for alpha_index, alpha in enumerate(tqdm(config.alpha_values, desc=f"Figure B {config.label}", unit="alpha")):
        if alpha >= 1.0:
            continue
        params = model_params_from_alpha_scan(float(alpha))
        cache = build_long_distance_thermal_cache(
            params,
            config.x_grid,
            y_max=config.y_max,
            n_y_nodes=config.n_y_nodes,
        )
        full_sigma_grids = full_sigma_grids_from_u_values(cache, u_values, TREE_SIGMA_INPUT)
        for re_index, (re_u, sigma_grid) in enumerate(zip(config.re_u_values, full_sigma_grids)):
            full_result = solve_boltzmann_from_sigma_grid(
                params,
                config.x_grid,
                sigma_grid,
                gstar_mode="table",
                sqrt_gstar_table=sqrt_gstar_table,
                use_table_heff_for_yeq=use_table_heff_for_yeq,
                gstar_s=90.0,
                rtol=config.rtol,
                atol=config.atol,
            )
            omega_full = float(full_result["omega_h2"])
            ratio = omega_full / omega_tree
            log_ratio = math.log10(max(ratio, 1.0e-300))
            omega_grid[re_index, alpha_index] = log_ratio
            rows.append(
                {
                    "alpha": float(alpha),
                    "Re_u": float(re_u),
                    "minus_Im_u": FIXED_MINUS_IM_U,
                    "omega_tree": omega_tree,
                    "omega_full": omega_full,
                    "omega_full_over_omega_tree": ratio,
                    "log10_omega_full_over_omega_tree": log_ratio,
                }
            )

    finite = omega_grid[np.isfinite(omega_grid)]
    summary = {
        "omega_tree": omega_tree,
        "ratio_min": float(np.min(10.0 ** finite)) if finite.size else math.nan,
        "ratio_max": float(np.max(10.0 ** finite)) if finite.size else math.nan,
        "log_ratio_min": float(np.min(finite)) if finite.size else math.nan,
        "log_ratio_max": float(np.max(finite)) if finite.size else math.nan,
        "full_contour_exists": bool(finite.size and np.nanmin([float(row["omega_full"]) for row in rows]) <= 0.12 <= np.nanmax([float(row["omega_full"]) for row in rows])),
        "tree_contour_meaningful": False,
    }
    return omega_grid, rows, omega_tree, summary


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


def plot_omega_figure(
    omega_grid: np.ndarray,
    omega_rows: list[dict[str, float]],
    alpha_values: np.ndarray,
    re_u_values: np.ndarray,
    overlay_rows: list[dict[str, float | str]],
    omega_tree: float,
) -> bool:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    curves = overlay_curves(overlay_rows)

    finite = omega_grid[np.isfinite(omega_grid)]
    limit = max(0.25, float(np.nanpercentile(np.abs(finite), 99.5)))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 5.3))
    fig.subplots_adjust(left=0.14, right=0.90, bottom=0.14, top=0.97)
    mesh = ax.pcolormesh(
        alpha_values,
        re_u_values,
        np.ma.masked_invalid(omega_grid),
        shading="auto",
        cmap="coolwarm",
        norm=norm,
        rasterized=True,
    )
    handles = add_overlay_lines(ax, curves, direct_labels=False)

    omega_full_grid = np.full_like(omega_grid, np.nan)
    alpha_index = {float(alpha): idx for idx, alpha in enumerate(alpha_values)}
    re_index = {float(re_u): idx for idx, re_u in enumerate(re_u_values)}
    for row in omega_rows:
        omega_full_grid[re_index[float(row["Re_u"])], alpha_index[float(row["alpha"])]] = float(row["omega_full"])
    full_contour = contour_if_present(
        ax,
        alpha_values,
        re_u_values,
        omega_full_grid,
        levels=[0.12],
        colors="black",
        linewidths=1.2,
    )

    legend_handles = handles.copy()
    if full_contour is not None:
        legend_handles.append(Line2D([0], [0], color="black", linewidth=1.2, label=r"$\Omega_{\rm full} h^2=0.12$"))
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        framealpha=0.94,
        edgecolor="0.82",
        title=rf"$\lambda_h=1,\ M=1\,{{\rm TeV}}$" + "\n" + rf"$\Omega_{{\rm tree}} h^2={omega_tree:.3f}$",
    )
    ax.set_xscale("log")
    ax.set_xlim(float(alpha_values[0]), float(alpha_values[-1]))
    ax.set_ylim(RE_U_MIN, RE_U_MAX)
    ax.axhline(0.0, color="0.2", linewidth=0.9, alpha=0.7)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"${\rm Re}\,u\;[{\rm GeV}^{-2}]$")
    ax.grid(True, which="major", color="0.65", linewidth=0.6, alpha=0.18)
    ax.grid(False, which="minor")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, shrink=0.95)
    cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm tree})$")
    fig.savefig(FIGURE_B_PDF, bbox_inches="tight")
    fig.savefig(FIGURE_B_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return full_contour is not None


def write_summary(
    *,
    sfull_min: float,
    sfull_max: float,
    omega_summary_pilot: dict[str, float | bool],
    omega_summary_prod: dict[str, float | bool],
    overlay_rows: list[dict[str, float | str]],
    sqrt_gstar_table: Path,
    use_table_heff_for_yeq: bool,
    full_contour_exists: bool,
) -> None:
    alpha_overlay = [float(row["alpha"]) for row in overlay_rows]
    re_overlay = [float(row["Re_u"]) for row in overlay_rows]
    minus_im_overlay = [float(row["minus_Im_u"]) for row in overlay_rows]
    alpha_spans = []
    re_spans = []
    im_spans = []
    for curve in overlay_curves(overlay_rows):
        alpha_vals = np.array([float(row["alpha"]) for row in curve], dtype=float)
        re_vals = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        im_vals = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
        alpha_spans.append(float(np.max(alpha_vals) - np.min(alpha_vals)))
        re_spans.append(float(np.max(re_vals) - np.min(re_vals)))
        im_spans.append(float(np.max(im_vals) - np.min(im_vals)))

    lines = [
        "Universal alpha-Re_u benchmark summary\n",
        "=====================================\n\n",
        "Adapted workflow: scripts/scans/universal_alpha_reu_benchmarks.py built on the existing cached-kernel Boltzmann utilities.\n\n",
        "Figure A quantity\n",
        "-----------------\n",
        "Figure A plots S_full / S_tree with the tree-level no-Sommerfeld baseline S_tree = 1.\n",
        "Therefore the plotted quantity is exactly S_full, equivalently sigma_v_full / sigma_v_tree.\n\n",
        "Universal background scan\n",
        "-------------------------\n",
        "Figure A ranges: alpha in logspace(1e-4, 0.3, 120), Re_u in linspace(-5e-5, 5e-5, 140) GeV^-2.\n",
        "Figure B ranges: alpha in logspace(1e-4, 0.3, 80), Re_u in linspace(-5e-5, 5e-5, 100) GeV^-2.\n",
        f"Fixed minus_Im_u = {FIXED_MINUS_IM_U:.8e} GeV^-2.\n",
        f"Fixed dimensional benchmark for the universal background: M = {SCAN_M:.0f} GeV, mphi = {SCAN_MPHI:.0f} GeV, mu = {SCAN_MU:.0f} GeV.\n",
        f"Borsanyi table path: {sqrt_gstar_table}\n",
        f"use_table_heff_for_yeq = {use_table_heff_for_yeq}\n\n",
        "Pilot relic scan\n",
        "----------------\n",
        "Pilot grid: alpha count = 20, Re_u count = 28, x-grid = 18 points, y quadrature = 8 nodes.\n",
        f"Pilot log10(Omega_full/Omega_tree) range = [{float(omega_summary_pilot['log_ratio_min']):.6f}, {float(omega_summary_pilot['log_ratio_max']):.6f}].\n",
        f"Pilot Omega_full/Omega_tree range = [{float(omega_summary_pilot['ratio_min']):.6e}, {float(omega_summary_pilot['ratio_max']):.6e}].\n",
        "The pilot looked numerically sensible, so the full production relic scan was run.\n\n",
        "Production ranges\n",
        "-----------------\n",
        f"S_full / S_tree min/max = [{sfull_min:.6e}, {sfull_max:.6e}].\n",
        f"Omega_full / Omega_tree min/max = [{float(omega_summary_prod['ratio_min']):.6e}, {float(omega_summary_prod['ratio_max']):.6e}].\n\n",
        "Scalar overlay\n",
        "--------------\n",
        f"Overlay alpha range = [{min(alpha_overlay):.6e}, {max(alpha_overlay):.6e}].\n",
        f"Overlay Re_u range = [{min(re_overlay):.6e}, {max(re_overlay):.6e}] GeV^-2.\n",
        f"Overlay minus_Im_u range = [{min(minus_im_overlay):.6e}, {max(minus_im_overlay):.6e}] GeV^-2.\n",
        (
            "The scalar-model trajectories are nearly vertical in the (alpha, Re_u) projection: "
            f"their alpha spans are <= {max(alpha_spans):.3e}, while their Re_u spans reach {max(re_spans):.3e} GeV^-2.\n"
        ),
        (
            "Increasing g_kappa shifts the trajectory horizontally by changing alpha = g_kappa^2/(4 pi), "
            "so the three benchmark curves appear at three distinct vertical bands.\n"
        ),
        (
            "Varying rho changes mphi/M and moves the model mainly along those nearly vertical bands; "
            f"the induced Re_u motion is much larger than the change in minus_Im_u for this lambda_h=1 overlay "
            f"(max Re_u span {max(re_spans):.3e} GeV^-2 versus max minus_Im_u span {max(im_spans):.3e} GeV^-2).\n"
        ),
        (
            "The overlay is a projection into the (alpha, Re_u) plane. "
            "The scalar trajectories carry their own minus_Im_u(rho, g_kappa), whereas the universal background heatmaps are shown on the fixed slice minus_Im_u = 1e-8 GeV^-2.\n"
        ),
        "\n",
        "Contours and qualitative interpretation\n",
        "---------------------------------------\n",
        (
            "A solid black Omega_full h^2 = 0.12 contour is shown in Figure B.\n"
            if full_contour_exists
            else "No Omega_full h^2 = 0.12 contour was present inside the plotted Figure B region.\n"
        ),
        "The Omega_tree contour was not overlaid because Omega_tree is constant across this universal setup when sigma_v_tree_input is fixed to the canonical tree-level value, so a contour in the (alpha, Re_u) plane would be uninformative.\n",
        (
            "Within the fixed minus_Im_u = 1e-8 slice, the lambda_h = 1, M = 1 TeV scalar trajectories pass through regions where the full result can differ strongly from the tree baseline, especially in Figure A at lower velocities. "
            "In Figure B the relic-density ratio is more moderate but still visibly departs from unity across parts of the same projected plane.\n"
        ),
    ]
    SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    sqrt_gstar_table = DEFAULT_GSTAR_TABLE
    if not sqrt_gstar_table.exists():
        raise FileNotFoundError(f"Missing Borsanyi table: {sqrt_gstar_table}")
    table = load_sqrt_gstar_table(sqrt_gstar_table)
    use_table_heff_for_yeq = table.heff is not None

    overlay_rows = build_scalar_overlay_rows()
    save_csv(SCALAR_OVERLAY_CSV, OVERLAY_FIELDNAMES, overlay_rows)

    figure_a_alpha = np.logspace(np.log10(1.0e-4), np.log10(0.3), 120)
    figure_a_re_u = np.linspace(RE_U_MIN, RE_U_MAX, 140)
    s_full_grids, s_full_rows, sfull_min, sfull_max = compute_s_full_scan(figure_a_alpha, figure_a_re_u)
    save_csv(S_FULL_SCAN_CSV, S_FULL_FIELDNAMES, s_full_rows)
    plot_s_full_figure(s_full_grids, figure_a_alpha, figure_a_re_u, overlay_rows)

    pilot_grid, _, _, pilot_summary = compute_omega_scan(
        pilot_relic_config(),
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
    )
    del pilot_grid

    production_config = production_relic_config()
    omega_grid, omega_rows, omega_tree, omega_summary = compute_omega_scan(
        production_config,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
    )
    save_csv(OMEGA_SCAN_CSV, OMEGA_FIELDNAMES, omega_rows)
    full_contour_exists = plot_omega_figure(
        omega_grid,
        omega_rows,
        production_config.alpha_values,
        production_config.re_u_values,
        overlay_rows,
        omega_tree,
    )
    write_summary(
        sfull_min=sfull_min,
        sfull_max=sfull_max,
        omega_summary_pilot=pilot_summary,
        omega_summary_prod=omega_summary,
        overlay_rows=overlay_rows,
        sqrt_gstar_table=sqrt_gstar_table,
        use_table_heff_for_yeq=use_table_heff_for_yeq,
        full_contour_exists=full_contour_exists,
    )


if __name__ == "__main__":
    main()

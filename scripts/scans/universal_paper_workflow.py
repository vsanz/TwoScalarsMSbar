#!/usr/bin/env python3
"""Controlled paper-ready workflow for the universal non-relativistic scan."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from tqdm import tqdm

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.gstar import inspect_sqrt_gstar_table, load_sqrt_gstar_table
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.universal import model_params_from_alpha, sigma_canonical_geV2
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

DATA_EXTERNAL_DIR = REPO_ROOT / "data" / "external"
DATA_CHECKS_DIR = REPO_ROOT / "data" / "checks"
DATA_PHENO_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
DEFAULT_GSTAR_TABLE = DATA_EXTERNAL_DIR / "geff_heff_Borsanyi.dat"

TABLE_SUMMARY_TXT = DATA_EXTERNAL_DIR / "geff_heff_Borsanyi_summary.txt"
DENOMINATOR_PDF = PAPER_DIR / "universal_denominator_decomposition.pdf"
DENOMINATOR_COMPACT_PDF = PAPER_DIR / "universal_denominator_compact.pdf"
DENOMINATOR_COMPACT_PNG = PAPER_DIR / "universal_denominator_compact.png"
DENOMINATOR_TERMS_COMPACT_PDF = PAPER_DIR / "universal_denominator_terms_compact.pdf"
DENOMINATOR_SUMMARY_TXT = DATA_CHECKS_DIR / "universal_denominator_decomposition_summary.txt"

PILOT_ALPHA_REU_CSV = DATA_PHENO_DIR / "universal_relic_alpha_reu_pilot.csv"
PILOT_ALPHA_IMU_CSV = DATA_PHENO_DIR / "universal_relic_alpha_imu_pilot.csv"
PILOT_REU_IMU_CSV = DATA_PHENO_DIR / "universal_relic_reu_imu_pilot.csv"
PILOT_SUMMARY_TXT = DATA_PHENO_DIR / "universal_relic_pilot_summary.txt"

PILOT_ALPHA_REU_PDF = PAPER_DIR / "universal_relic_alpha_reu_pilot.pdf"
PILOT_ALPHA_IMU_PDF = PAPER_DIR / "universal_relic_alpha_imu_pilot.pdf"
PILOT_REU_IMU_PDF = PAPER_DIR / "universal_relic_reu_imu_pilot.pdf"
OVERLAY_MAIN_PDF = PAPER_DIR / "universal_scalar_overlay.pdf"
OVERLAY_MAIN_PNG = PAPER_DIR / "universal_scalar_overlay.png"
OVERLAY_COUPLINGS_PDF = PAPER_DIR / "universal_scalar_overlay_couplings.pdf"
OVERLAY_MASS_PDF = PAPER_DIR / "universal_scalar_overlay_mass.pdf"
OVERLAY_V2_PDF = PAPER_DIR / "universal_scalar_overlay_v2.pdf"
OVERLAY_V2_PNG = PAPER_DIR / "universal_scalar_overlay_v2.png"
OVERLAY_MASS_V2_PDF = PAPER_DIR / "universal_scalar_overlay_mass_v2.pdf"
OVERLAY_MASS_V2_PNG = PAPER_DIR / "universal_scalar_overlay_mass_v2.png"
OVERLAY_MASS_RAW_V2_PDF = PAPER_DIR / "universal_scalar_overlay_mass_raw_v2.pdf"
OVERLAY_RHO_APPENDIX_PDF = PAPER_DIR / "universal_scalar_overlay_rho_appendix.pdf"
OVERLAY_CSV = DATA_PHENO_DIR / "universal_scalar_overlay_curves.csv"
OVERLAY_SUMMARY_TXT = DATA_PHENO_DIR / "universal_scalar_overlay_summary.txt"

OMEGA_TARGET = 0.12
RE_U_MIN = -5.0e-5
RE_U_MAX = 5.0e-5
MINUS_IM_U_MIN = 1.0e-11
MINUS_IM_U_MAX = 1.0e-6
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
REFERENCE_X = 20.0
GCHI = 1.0

PLANE_FIELDNAMES = [
    "plane",
    "panel_value",
    "alpha",
    "Re_u",
    "Im_u",
    "minus_Im_u",
    "omega_standard",
    "omega_full",
    "ratio_omega",
    "log10_ratio_omega",
    "ratio_S_x20",
    "denominator_abs_sq_x20",
]

SCALAR_LAMBDA_H_VALUES = [-4.0 * math.pi, -3.0, -1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0, 3.0, 4.0 * math.pi]
SCALAR_LAMBDA_H_MARKERS = [0.0, 1.0, 4.0 * math.pi]
SCALAR_GK_VALUES = [0.2, 0.5, 1.0]
SCALAR_GK_MARKERS = [0.2, 0.5, 1.0]
SCALAR_GK_SCAN_VALUES = np.logspace(np.log10(1.0e-2), np.log10(1.2), 80)
SCALAR_RHO_VALUES = np.logspace(np.log10(1.0e-4), np.log10(5.0e-2), 80)
SCALAR_RHO_MARKERS = [1.0e-3, 1.0e-2]
SCALAR_M_VALUES = [300.0, 1000.0, 3000.0, 10000.0]
SCALAR_M_MARKERS = [1000.0, 3000.0]
SCALAR_M_DENSE_VALUES = np.logspace(np.log10(300.0), np.log10(10000.0), 240)
SCALAR_MPHI = 10.0
SCALAR_RHO_FIXED = 1.0e-2
SCALAR_LAMBDA_M = 1.0
SCALAR_LAMBDA_3 = 0.0
SCALAR_FAMILY_STYLES = {
    "family1": {"color": "#C46A1C", "title": r"vary $\lambda_h$"},
    "family2": {"color": "#1F5AA6", "title": r"vary $g_\kappa=\kappa/M$"},
    "family3": {"color": "#2D8A54", "title": r"vary $\rho=m_\phi/M$"},
    "family4": {"color": "#A63B35", "title": r"vary $M$"},
}
SCALAR_LINESTYLES = ["solid", (0, (6, 2.2)), (0, (2, 1.6)), (0, (7, 2, 1.8, 2))]


@dataclass(frozen=True)
class PilotConfig:
    alpha_values: np.ndarray
    re_u_values: np.ndarray
    minus_im_u_values: np.ndarray
    plane_a_panels: tuple[float, ...]
    plane_b_panels: tuple[float, ...]
    plane_c_panels: tuple[float, ...]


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
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument(
        "--use-table-heff-for-yeq",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the third-column heff(T) for Yeq when available. Defaults to auto.",
    )
    parser.add_argument("--gstar-s-fallback", type=float, default=90.0)
    parser.add_argument("--M", type=float, default=3000.0)
    parser.add_argument("--mphi", type=float, default=10.0)
    parser.add_argument("--mu", type=float, default=3000.0)
    parser.add_argument("--sigma-v-tree-input", type=float, default=sigma_canonical_geV2())
    parser.add_argument("--x-initial", type=float, default=1.0)
    parser.add_argument("--x-final", type=float, default=1.0e5)
    parser.add_argument("--n-x-average", type=int, default=24)
    parser.add_argument("--y-max", type=float, default=8.0)
    parser.add_argument("--n-y-nodes", type=int, default=12)
    parser.add_argument("--rtol", type=float, default=5.0e-5)
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--skip-denominator", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--skip-overlay", action="store_true")
    return parser.parse_args()


def pilot_config() -> PilotConfig:
    return PilotConfig(
        alpha_values=np.logspace(np.log10(1.0e-4), np.log10(0.3), 30),
        re_u_values=np.linspace(RE_U_MIN, RE_U_MAX, 40),
        minus_im_u_values=np.logspace(np.log10(MINUS_IM_U_MIN), np.log10(MINUS_IM_U_MAX), 40),
        plane_a_panels=(1.0e-9, 1.0e-8),
        plane_b_panels=(0.0, 3.0e-5),
        plane_c_panels=(0.02, 0.1),
    )


def inspect_table_and_write_summary(args: argparse.Namespace) -> tuple[object, object, bool]:
    summary = inspect_sqrt_gstar_table(args.sqrt_gstar_table)
    table = load_sqrt_gstar_table(args.sqrt_gstar_table)
    raw = np.loadtxt(args.sqrt_gstar_table, comments="#", ndmin=2)
    descending_T = bool(np.all(np.diff(raw[:, 0]) < 0.0))
    ascending_T = bool(np.all(np.diff(raw[:, 0]) > 0.0))
    use_table_heff = table.heff is not None if args.use_table_heff_for_yeq is None else bool(args.use_table_heff_for_yeq)

    lines = [
        "Borsanyi table summary\n",
        "======================\n\n",
        f"path: {summary.path}\n",
        f"rows: {summary.n_rows}\n",
        f"columns: {summary.n_columns}\n",
        f"header lines:\n",
    ]
    for line in summary.header_lines:
        lines.append(f"  {line}\n")
    lines.extend(
        [
            "\n",
            f"inferred column labels: {', '.join(summary.column_labels)}\n",
            f"T range [GeV]: {summary.temperature_min:.8e} to {summary.temperature_max:.8e}\n",
            f"table sorted descending in T: {descending_T}\n",
            f"table sorted ascending in T: {ascending_T}\n\n",
        ]
    )
    for idx, (label, col_min, col_max) in enumerate(zip(summary.column_labels, summary.column_mins, summary.column_maxs), start=1):
        lines.append(f"column {idx} ({label}): min={col_min:.8e}, max={col_max:.8e}\n")
    lines.extend(
        [
            "\n",
            f"heff column present: {table.heff is not None}\n",
            f"use_table_heff_for_yeq selected: {use_table_heff}\n",
            (
                "In table mode the Boltzmann prefactor uses the tabulated sqrt(gstar)(T), "
                "while Yeq uses heff(T).\n"
                if use_table_heff
                else f"In table mode the Boltzmann prefactor uses the tabulated sqrt(gstar)(T), while Yeq falls back to constant gstar_s={args.gstar_s_fallback:.6g}.\n"
            ),
        ]
    )
    TABLE_SUMMARY_TXT.parent.mkdir(parents=True, exist_ok=True)
    TABLE_SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")
    return summary, table, use_table_heff


def denominator_classification(
    G: complex,
    re_range: tuple[float, float],
    minus_im_range: tuple[float, float],
) -> tuple[str, dict[str, float]]:
    re_abs_max = max(abs(re_range[0]), abs(re_range[1]))
    im_abs_max = max(abs(minus_im_range[0]), abs(minus_im_range[1]))
    linear_pref_ratio = abs(G.real) / max(abs(G.imag), 1.0e-300)
    re_span = 2.0 * abs(G.real) * abs(re_range[1] - re_range[0])
    im_span = 2.0 * abs(G.imag) * abs(minus_im_range[1] - minus_im_range[0])
    re_peak = 2.0 * abs(G.real) * re_abs_max
    im_peak = 2.0 * abs(G.imag) * im_abs_max
    corners = [
        complex(re_val, -im_val)
        for re_val in re_range
        for im_val in minus_im_range
    ]
    quad_peak = max(abs(u * G) ** 2 for u in corners)
    if linear_pref_ratio > 1.5 and re_peak > 2.0 * im_peak and quad_peak < 0.5 * re_peak:
        label = "a"
    elif re_span > 3.0 * im_span and quad_peak < max(re_peak, im_peak):
        label = "b"
    elif quad_peak > 2.0 * max(re_peak, im_peak) and linear_pref_ratio <= 1.5:
        label = "c"
    else:
        label = "d"
    return label, {
        "linear_pref_ratio": linear_pref_ratio,
        "re_span": re_span,
        "im_span": im_span,
        "re_peak": re_peak,
        "im_peak": im_peak,
        "quad_peak": quad_peak,
    }


def run_denominator_diagnostic(args: argparse.Namespace) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    DATA_CHECKS_DIR.mkdir(parents=True, exist_ok=True)

    re_u_values = np.linspace(RE_U_MIN, RE_U_MAX, 120)
    minus_im_u_values = np.logspace(np.log10(MINUS_IM_U_MIN), np.log10(MINUS_IM_U_MAX), 120)
    re_grid, minus_im_grid = np.meshgrid(re_u_values, minus_im_u_values)
    u_grid = re_grid - 1.0j * minus_im_grid
    velocities = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
    alpha_values = [0.005, 0.02, 0.05, 0.1]

    quantity_metadata = [
        ("linear", r"$2\,{\rm Re}(uG)$", lambda G: 2.0 * np.real(u_grid * G), "diverging"),
        ("quadratic", r"$|uG|^2$", lambda G: np.abs(u_grid * G) ** 2, "log"),
        ("log_denom", r"$\log_{10}|1+uG|^2$", lambda G: np.log10(np.abs(1.0 + u_grid * G) ** 2), "diverging"),
        ("log_ratio", r"$\log_{10}(S_{\rm full}/S_{\rm standard})$", lambda G: -np.log10(np.abs(1.0 + u_grid * G) ** 2), "diverging"),
    ]

    evaluated: dict[str, dict[tuple[float, float], np.ndarray]] = defaultdict(dict)
    summary_lines = [
        "Universal denominator decomposition summary\n",
        "=========================================\n\n",
        f"M = {args.M:.6g} GeV\n",
        f"mphi = {args.mphi:.6g} GeV\n",
        f"mu = {args.mu:.6g} GeV\n",
        f"Re_u range = [{RE_U_MIN:.8e}, {RE_U_MAX:.8e}] GeV^-2\n",
        f"-Im_u range = [{MINUS_IM_U_MIN:.8e}, {MINUS_IM_U_MAX:.8e}] GeV^-2\n\n",
    ]
    overall_labels: list[str] = []

    for velocity in velocities:
        summary_lines.append(f"velocity v = {velocity:.8e}\n")
        for alpha in alpha_values:
            params = model_params_from_alpha(args.M, args.mphi, alpha, mu=args.mu)
            solution = solve_sommerfeld_yukawa(params, velocity)
            G = G_MSbar_zero_E(params, velocity, solution=solution)
            label, payload = denominator_classification(
                G,
                (RE_U_MIN, RE_U_MAX),
                (MINUS_IM_U_MIN, MINUS_IM_U_MAX),
            )
            overall_labels.append(label)
            for key, _, builder, _ in quantity_metadata:
                evaluated[key][(velocity, alpha)] = builder(G)
            summary_lines.extend(
                [
                    f"  alpha = {alpha:.6g}\n",
                    f"    G_MSbar(0;E) = {G.real:.8e} + i {G.imag:.8e}\n",
                    f"    |ReG|/|ImG| = {payload['linear_pref_ratio']:.8e}\n",
                    f"    full-span excursion from Re_u range = {payload['re_span']:.8e}\n",
                    f"    full-span excursion from -Im_u range = {payload['im_span']:.8e}\n",
                    f"    max linear |2 Re_u ReG| = {payload['re_peak']:.8e}\n",
                    f"    max linear |2 (-Im_u) ImG| = {payload['im_peak']:.8e}\n",
                    f"    max corner |uG|^2 = {payload['quad_peak']:.8e}\n",
                    f"    classification = ({label})\n",
                ]
            )
        summary_lines.append("\n")

    if overall_labels:
        count_d = overall_labels.count("d")
        count_b = overall_labels.count("b")
        count_c = overall_labels.count("c")
        count_a = overall_labels.count("a")
        if count_a == 0 and (count_b + count_c + count_d) > 0:
            overall_statement = (
                "Overall classification: combination of (b) scan-range effects and (c) quadratic amplification, "
                "with (a) intrinsic linear-term preference for Re_u disfavored by the computed |ReG|/|ImG| values."
            )
        elif count_d + count_b >= count_c + count_a:
            overall_statement = (
                "Overall, the apparent stronger Re_u dependence is not driven by an intrinsic linear preference for Re_u. "
                "It mainly comes from the scan ranges, while the quadratic |uG|^2 term can reinforce the effect once |uG| is large."
            )
        else:
            overall_statement = "Overall, the denominator behaviour is mixed across velocity/alpha combinations."
        summary_lines.extend(
            [
                "Overall interpretation\n",
                "----------------------\n",
                f"counts: (a)={count_a}, (b)={count_b}, (c)={count_c}, (d)={count_d}\n",
                overall_statement + "\n",
                "The apparent Re_u dominance is mainly a scan-range effect.\n",
                "The denominator depends on both Re_u and Im_u through uG.\n",
                "In the chosen ranges, the Re_u interval induces a larger variation in uG than the -Im_u interval.\n",
            ]
        )

    DENOMINATOR_SUMMARY_TXT.write_text("".join(summary_lines), encoding="utf-8")

    with PdfPages(DENOMINATOR_PDF) as pdf:
        for key, label, _, mode in quantity_metadata:
            fig, axes = plt.subplots(len(velocities), len(alpha_values), figsize=(13.2, 10.0), constrained_layout=True)
            for row, velocity in enumerate(velocities):
                for col, alpha in enumerate(alpha_values):
                    ax = axes[row, col]
                    values = evaluated[key][(velocity, alpha)]
                    if mode == "diverging":
                        limit = max(1.0e-12, float(np.nanmax(np.abs(values))))
                        norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
                    else:
                        finite_positive = values[np.isfinite(values) & (values > 0.0)]
                        vmin = max(1.0e-12, float(np.nanmin(finite_positive)))
                        vmax = max(vmin * 10.0, float(np.nanmax(finite_positive)))
                        norm = LogNorm(vmin=vmin, vmax=vmax)
                    mesh = ax.pcolormesh(
                        re_u_values,
                        minus_im_u_values,
                        np.ma.masked_invalid(values),
                        shading="auto",
                        cmap="coolwarm" if mode == "diverging" else "viridis",
                        norm=norm,
                        rasterized=True,
                    )
                    if row == len(velocities) - 1:
                        ax.set_xlabel(r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$")
                    if col == 0:
                        ax.set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$")
                    ax.set_yscale("log")
                    ax.grid(True, which="major", color="0.65", linewidth=0.5, alpha=0.15)
                    ax.grid(False, which="minor")
                    ax.set_title(rf"$v={velocity:.0e},\ \alpha={alpha:.3g}$", fontsize=9)
            cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.95)
            cbar.set_label(label)
            fig.suptitle(label, y=1.01, fontsize=13)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    compact_velocities = [0.2, 1.0e-4]
    compact_alphas = [0.02, 0.1]
    compact_values = [evaluated["log_ratio"][(velocity, alpha)] for velocity in compact_velocities for alpha in compact_alphas]
    compact_limit = max(1.0e-12, max(float(np.nanmax(np.abs(values))) for values in compact_values))
    compact_norm = TwoSlopeNorm(vcenter=0.0, vmin=-compact_limit, vmax=compact_limit)

    fig, axes = plt.subplots(
        len(compact_velocities),
        len(compact_alphas),
        figsize=(7.6, 6.6),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    last_mesh = None
    for row, velocity in enumerate(compact_velocities):
        for col, alpha in enumerate(compact_alphas):
            ax = axes[row, col]
            values = evaluated["log_ratio"][(velocity, alpha)]
            last_mesh = ax.pcolormesh(
                re_u_values,
                minus_im_u_values,
                np.ma.masked_invalid(values),
                shading="auto",
                cmap="coolwarm",
                norm=compact_norm,
                rasterized=True,
            )
            ax.axvline(0.0, color="black", linewidth=0.85, linestyle="--", alpha=0.85)
            contour_if_present(
                ax,
                re_u_values,
                minus_im_u_values,
                values,
                levels=[0.0],
                colors="black",
                linewidths=0.95,
                linestyles="-",
            )
            if row == len(compact_velocities) - 1:
                ax.set_xlabel(r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$")
            if col == 0:
                ax.set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$")
            ax.set_yscale("log")
            ax.grid(True, which="major", color="0.65", linewidth=0.5, alpha=0.15)
            ax.grid(False, which="minor")
            ax.set_title(rf"$v={velocity:.0e},\ \alpha={alpha:.3g}$", fontsize=10)
    cbar = fig.colorbar(last_mesh, ax=axes, pad=0.02, shrink=0.95)
    cbar.set_label(r"$\log_{10}(S_{\rm full}/S_{\rm standard})$")
    fig.savefig(DENOMINATOR_COMPACT_PDF, bbox_inches="tight")
    fig.savefig(DENOMINATOR_COMPACT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    representative_velocity = 1.0e-4
    representative_alpha = 0.02
    representative_params = model_params_from_alpha(args.M, args.mphi, representative_alpha, mu=args.mu)
    representative_solution = solve_sommerfeld_yukawa(representative_params, representative_velocity)
    representative_G = G_MSbar_zero_E(representative_params, representative_velocity, solution=representative_solution)
    representative_linear = 2.0 * np.real(u_grid * representative_G)
    representative_quadratic = np.abs(u_grid * representative_G) ** 2
    representative_log_ratio = -np.log10(np.abs(1.0 + u_grid * representative_G) ** 2)
    representative_panels = [
        (representative_linear, r"$2\,{\rm Re}(uG)$", "diverging"),
        (representative_quadratic, r"$|uG|^2$", "log"),
        (representative_log_ratio, r"$\log_{10}(S_{\rm full}/S_{\rm standard})$", "diverging"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), sharex=True, sharey=True)
    for ax, (values, label, mode) in zip(axes, representative_panels):
        if mode == "diverging":
            limit = max(1.0e-12, float(np.nanmax(np.abs(values))))
            norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
            cmap = "coolwarm"
        else:
            finite_positive = values[np.isfinite(values) & (values > 0.0)]
            vmin = max(1.0e-12, float(np.nanmin(finite_positive)))
            vmax = max(vmin * 10.0, float(np.nanmax(finite_positive)))
            norm = LogNorm(vmin=vmin, vmax=vmax)
            cmap = "viridis"
        mesh = ax.pcolormesh(
            re_u_values,
            minus_im_u_values,
            np.ma.masked_invalid(values),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        ax.axvline(0.0, color="black", linewidth=0.85, linestyle="--", alpha=0.85)
        if label == representative_panels[-1][1]:
            contour_if_present(
                ax,
                re_u_values,
                minus_im_u_values,
                values,
                levels=[0.0],
                colors="black",
                linewidths=0.95,
                linestyles="-",
            )
        ax.set_yscale("log")
        ax.grid(True, which="major", color="0.65", linewidth=0.5, alpha=0.15)
        ax.grid(False, which="minor")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$")
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02, shrink=0.92)
        cbar.set_label(label)
    axes[0].set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$")
    fig.suptitle(r"$v=10^{-4},\ \alpha=0.02$", y=0.98, fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(DENOMINATOR_TERMS_COMPACT_PDF, bbox_inches="tight")
    plt.close(fig)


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


def make_panel_grid(
    rows: list[dict[str, float | str]],
    panel_value: float,
    *,
    x_key: str,
    y_key: str,
    z_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [row for row in rows if math.isclose(float(row["panel_value"]), panel_value, rel_tol=0.0, abs_tol=1.0e-18)]
    x_values = np.array(sorted({float(row[x_key]) for row in selected}), dtype=float)
    y_values = np.array(sorted({float(row[y_key]) for row in selected}), dtype=float)
    z = np.full((y_values.size, x_values.size), np.nan)
    x_index = {value: idx for idx, value in enumerate(x_values)}
    y_index = {value: idx for idx, value in enumerate(y_values)}
    for row in selected:
        z[y_index[float(row[y_key])], x_index[float(row[x_key])]] = float(row[z_key])
    return x_values, y_values, z


def save_rows_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["plane"]),
            float(row["panel_value"]),
            float(row["alpha"]),
            float(row["Re_u"]),
            float(row["minus_Im_u"]),
        ),
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLANE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(ordered)


def solve_standard_and_full_rows(
    alpha: float,
    point_metadata: list[dict[str, float | str]],
    *,
    args: argparse.Namespace,
    use_table_heff: bool,
) -> tuple[float, list[dict[str, float | str]]]:
    params = model_params_from_alpha(args.M, args.mphi, alpha, mu=args.mu)
    x_grid = np.logspace(np.log10(args.x_initial), np.log10(args.x_final), args.n_x_average)
    cache = build_long_distance_thermal_cache(
        params,
        x_grid,
        y_max=args.y_max,
        n_y_nodes=args.n_y_nodes,
    )
    standard_sigma_grid = args.sigma_v_tree_input * cache.standard_reduced_sigma_grid
    standard_result = solve_boltzmann_from_sigma_grid(
        params,
        x_grid,
        standard_sigma_grid,
        gstar_mode="table",
        sqrt_gstar_table=args.sqrt_gstar_table,
        gstar_s=args.gstar_s_fallback,
        use_table_heff_for_yeq=use_table_heff,
        rtol=args.rtol,
        atol=args.atol,
    )
    v_ref = 1.0 / math.sqrt(REFERENCE_X)
    ref_solution = solve_sommerfeld_yukawa(params, v_ref)
    G_ref = G_MSbar_zero_E(params, v_ref, solution=ref_solution)
    u_values = np.array(
        [complex(float(item["Re_u"]), -float(item["minus_Im_u"])) for item in point_metadata],
        dtype=complex,
    )
    sigma_grids = full_sigma_grids_from_u_values(cache, u_values, args.sigma_v_tree_input)
    rows: list[dict[str, float | str]] = []
    for item, u_value, sigma_grid in zip(point_metadata, u_values, sigma_grids):
        full_result = solve_boltzmann_from_sigma_grid(
            params,
            x_grid,
            sigma_grid,
            gstar_mode="table",
            sqrt_gstar_table=args.sqrt_gstar_table,
            gstar_s=args.gstar_s_fallback,
            use_table_heff_for_yeq=use_table_heff,
            rtol=args.rtol,
            atol=args.atol,
        )
        denominator_ref = abs(1.0 + u_value * G_ref) ** 2
        ratio_s_ref = 1.0 / denominator_ref
        ratio_omega = float(full_result["omega_h2"]) / float(standard_result["omega_h2"])
        rows.append(
            {
                "plane": str(item["plane"]),
                "panel_value": float(item["panel_value"]),
                "alpha": alpha,
                "Re_u": float(item["Re_u"]),
                "Im_u": -float(item["minus_Im_u"]),
                "minus_Im_u": float(item["minus_Im_u"]),
                "omega_standard": float(standard_result["omega_h2"]),
                "omega_full": float(full_result["omega_h2"]),
                "ratio_omega": ratio_omega,
                "log10_ratio_omega": math.log10(ratio_omega),
                "ratio_S_x20": ratio_s_ref,
                "denominator_abs_sq_x20": denominator_ref,
            }
        )
    return float(standard_result["omega_h2"]), rows


def pilot_point_groups(config: PilotConfig) -> dict[float, list[dict[str, float | str]]]:
    grouped: dict[float, list[dict[str, float | str]]] = defaultdict(list)
    for panel in config.plane_a_panels:
        for alpha in config.alpha_values:
            for re_u in config.re_u_values:
                grouped[float(alpha)].append(
                    {
                        "plane": "A",
                        "panel_value": float(panel),
                        "alpha": float(alpha),
                        "Re_u": float(re_u),
                        "minus_Im_u": float(panel),
                    }
                )
    for panel in config.plane_b_panels:
        for alpha in config.alpha_values:
            for minus_im in config.minus_im_u_values:
                grouped[float(alpha)].append(
                    {
                        "plane": "B",
                        "panel_value": float(panel),
                        "alpha": float(alpha),
                        "Re_u": float(panel),
                        "minus_Im_u": float(minus_im),
                    }
                )
    for alpha in config.plane_c_panels:
        for re_u in config.re_u_values:
            for minus_im in config.minus_im_u_values:
                grouped[float(alpha)].append(
                    {
                        "plane": "C",
                        "panel_value": float(alpha),
                        "alpha": float(alpha),
                        "Re_u": float(re_u),
                        "minus_Im_u": float(minus_im),
                    }
                )
    return grouped


def plot_two_panel_plane(
    rows: list[dict[str, float | str]],
    *,
    panel_values: tuple[float, float],
    x_key: str,
    y_key: str,
    x_label: str,
    y_label: str,
    output_pdf: Path,
    panel_title,
    x_scale: str = "linear",
    y_scale: str = "linear",
    horizontal_zero: bool = False,
    vertical_zero: bool = False,
) -> list[dict[str, bool | float]]:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    ratios = np.array([float(row["log10_ratio_omega"]) for row in rows if math.isfinite(float(row["log10_ratio_omega"]))], dtype=float)
    color_limit = max(0.2, float(np.nanmax(np.abs(ratios)))) if ratios.size else 1.0
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#e8e8e8")

    legend_handles = [
        Line2D([0], [0], color="black", lw=2.0, label=r"$\Omega_{\rm full}h^2=0.12$"),
        Line2D([0], [0], color="0.35", lw=2.0, ls="--", label=r"$\Omega_{\rm standard}h^2=0.12$"),
    ]

    mesh = None
    panel_summaries: list[dict[str, bool | float]] = []
    for idx, (ax, panel_value) in enumerate(zip(axes, panel_values)):
        x, y, ratio = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="log10_ratio_omega")
        _, _, omega_full = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="omega_full")
        _, _, omega_standard = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="omega_standard")
        mesh = ax.pcolormesh(
            x,
            y,
            np.ma.masked_invalid(ratio),
            shading="auto",
            cmap=cmap,
            norm=TwoSlopeNorm(vcenter=0.0, vmin=-color_limit, vmax=color_limit),
            rasterized=True,
        )
        full_contour = contour_if_present(ax, x, y, omega_full, levels=[OMEGA_TARGET], colors="black", linewidths=2.0)
        standard_contour = contour_if_present(
            ax,
            x,
            y,
            omega_standard,
            levels=[OMEGA_TARGET],
            colors="0.35",
            linestyles="--",
            linewidths=2.0,
        )
        if horizontal_zero:
            ax.axhline(0.0, color="0.2", linewidth=1.0, alpha=0.8)
        if vertical_zero:
            ax.axvline(0.0, color="0.2", linewidth=1.0, alpha=0.8)
        if x_scale == "log":
            ax.set_xscale("log")
        if y_scale == "log":
            ax.set_yscale("log")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, which="major", color="0.65", linewidth=0.7, alpha=0.18)
        ax.grid(False, which="minor")
        ax.set_title(f"({PANEL_LETTERS[idx]}) {panel_title(panel_value)}", loc="left")
        visible_shift = bool(
            full_contour is not None
            and standard_contour is not None
            and np.nanmax(np.abs(ratio)) >= 0.1
        )
        panel_summaries.append(
            {
                "panel_value": float(panel_value),
                "full_contour_exists": full_contour is not None,
                "standard_contour_exists": standard_contour is not None,
                "visible_shift": visible_shift,
                "max_abs_log_ratio": float(np.nanmax(np.abs(ratio))),
                "omega_standard_min": float(np.nanmin(omega_standard)),
                "omega_standard_max": float(np.nanmax(omega_standard)),
                "omega_full_min": float(np.nanmin(omega_full)),
                "omega_full_max": float(np.nanmax(omega_full)),
            }
        )

    assert mesh is not None
    axes[0].legend(handles=legend_handles, loc="lower left", frameon=True, framealpha=0.92, edgecolor="0.82")
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.95)
    cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    return panel_summaries


def run_pilot_scan(args: argparse.Namespace, use_table_heff: bool) -> None:
    config = pilot_config()
    grouped = pilot_point_groups(config)
    all_rows: list[dict[str, float | str]] = []

    for alpha in tqdm(sorted(grouped), desc="pilot alpha", unit="alpha"):
        _, rows = solve_standard_and_full_rows(
            alpha,
            grouped[alpha],
            args=args,
            use_table_heff=use_table_heff,
        )
        all_rows.extend(rows)

    rows_a = [row for row in all_rows if row["plane"] == "A"]
    rows_b = [row for row in all_rows if row["plane"] == "B"]
    rows_c = [row for row in all_rows if row["plane"] == "C"]

    save_rows_csv(PILOT_ALPHA_REU_CSV, rows_a)
    save_rows_csv(PILOT_ALPHA_IMU_CSV, rows_b)
    save_rows_csv(PILOT_REU_IMU_CSV, rows_c)

    summary_a = plot_two_panel_plane(
        rows_a,
        panel_values=config.plane_a_panels,
        x_key="alpha",
        y_key="Re_u",
        x_label=r"$\alpha$",
        y_label=r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=PILOT_ALPHA_REU_PDF,
        panel_title=lambda value: rf"$-{{\rm Im}}\,u = {value:.0e}\,{{\rm GeV}}^{{-2}}$",
        x_scale="log",
        horizontal_zero=True,
    )
    summary_b = plot_two_panel_plane(
        rows_b,
        panel_values=config.plane_b_panels,
        x_key="alpha",
        y_key="minus_Im_u",
        x_label=r"$\alpha$",
        y_label=r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=PILOT_ALPHA_IMU_PDF,
        panel_title=lambda value: rf"${{\rm Re}}\,u = {value:.0e}\,{{\rm GeV}}^{{-2}}$",
        x_scale="log",
        y_scale="log",
    )
    summary_c = plot_two_panel_plane(
        rows_c,
        panel_values=config.plane_c_panels,
        x_key="Re_u",
        y_key="minus_Im_u",
        x_label=r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$",
        y_label=r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=PILOT_REU_IMU_PDF,
        panel_title=lambda value: rf"$\alpha = {value:.3g}$",
        y_scale="log",
        vertical_zero=True,
    )

    all_panel_summaries = [("A", summary_a), ("B", summary_b), ("C", summary_c)]
    total_with_both = sum(
        1
        for _, summaries in all_panel_summaries
        for item in summaries
        if item["full_contour_exists"] and item["standard_contour_exists"]
    )
    full_only_panels = sum(
        1
        for _, summaries in all_panel_summaries
        for item in summaries
        if item["full_contour_exists"] and not item["standard_contour_exists"]
    )
    total_visible = sum(
        1
        for _, summaries in all_panel_summaries
        for item in summaries
        if item["visible_shift"]
    )
    useful_for_paper = total_visible >= 1 or full_only_panels >= 1
    worth_higher_res = useful_for_paper and (
        total_with_both >= 1 or full_only_panels >= 2 or any(
            float(item["max_abs_log_ratio"]) >= 0.5
            for _, summaries in all_panel_summaries
            for item in summaries
        )
    )

    lines = [
        "Universal relic pilot summary\n",
        "============================\n\n",
        f"M = {args.M:.6g} GeV, mphi = {args.mphi:.6g} GeV, mu = {args.mu:.6g} GeV\n",
        f"sigma_v_tree_input = {args.sigma_v_tree_input:.8e} GeV^-2\n",
        f"table = {args.sqrt_gstar_table}\n",
        f"use_table_heff_for_yeq = {use_table_heff}\n",
        f"internal x-grid = {args.n_x_average} points from x={args.x_initial:.6g} to x={args.x_final:.6g}\n",
        f"thermal quadrature = {args.n_y_nodes} nodes, y_max = {args.y_max:.6g}\n\n",
    ]
    for plane, summaries in all_panel_summaries:
        lines.append(f"Plane {plane}\n")
        for item in summaries:
            lines.append(
                f"  panel={float(item['panel_value']):.8e}: "
                f"full contour={bool(item['full_contour_exists'])}, "
                f"standard contour={bool(item['standard_contour_exists'])}, "
                f"visible displacement={bool(item['visible_shift'])}, "
                f"max |log10 ratio|={float(item['max_abs_log_ratio']):.6f}, "
                f"Omega_standard range=[{float(item['omega_standard_min']):.6e}, {float(item['omega_standard_max']):.6e}], "
                f"Omega_full range=[{float(item['omega_full_min']):.6e}, {float(item['omega_full_max']):.6e}]\n"
            )
        lines.append("\n")
    lines.extend(
        [
            f"panels with both contours present: {total_with_both}\n",
            f"panels with full-only contour rescue: {full_only_panels}\n",
            f"panels with visible contour displacement: {total_visible}\n",
            f"universal scan useful enough for paper: {useful_for_paper}\n",
            f"higher-resolution production scan worth running: {worth_higher_res}\n",
            (
                "Interpretation: in this pilot the standard slices remain underabundant and do not reach Omega h^2=0.12, "
                "while the full calculation creates Omega_full=0.12 contours in several panels. That is already useful phenomenology, "
                "even though a same-panel contour displacement cannot yet be shown.\n"
                if full_only_panels >= 1
                else "Interpretation: this pilot does not yet show a useful universal relic feature for the paper.\n"
            ),
            "Experimental bounds should be overlaid only after mapping these EFT/contact parameters onto a microscopic model, "
            "for example for self-interactions, indirect detection, CMB, mediator lifetime/BBN, and perturbativity or unitarity.\n",
        ]
    )
    PILOT_SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")


OVERLAY_FIELDNAMES = [
    "family",
    "scan_label",
    "curve_order",
    "point_index",
    "varying_parameter",
    "parameter_value",
    "is_marker",
    "M",
    "mphi",
    "rho",
    "gk",
    "lambda_h",
    "lambda_m",
    "lambda_3",
    "mu",
    "alpha",
    "Re_u",
    "minus_Im_u",
]


def scalar_lambda_h_label(value: float) -> str:
    if math.isclose(value, 4.0 * math.pi, rel_tol=0.0, abs_tol=1.0e-12):
        return r"4\pi"
    if math.isclose(value, -4.0 * math.pi, rel_tol=0.0, abs_tol=1.0e-12):
        return r"-4\pi"
    if math.isclose(value, round(value), rel_tol=0.0, abs_tol=1.0e-12):
        return f"{int(round(value))}"
    return f"{value:.1f}"


def is_marker_value(value: float, targets: list[float]) -> bool:
    return any(math.isclose(value, target, rel_tol=2.0e-3, abs_tol=1.0e-14) for target in targets)


def build_scalar_overlay_row(
    *,
    family: str,
    scan_label: str,
    curve_order: int,
    point_index: int,
    varying_parameter: str,
    parameter_value: float,
    marker_targets: list[float],
    M: float,
    mphi: float,
    gk: float,
    lambda_h: float,
    lambda_m: float,
    lambda_3: float,
) -> dict[str, float | int | str]:
    params = ModelParams(
        M=M,
        mphi=mphi,
        kappa=gk * M,
        lambda_h=lambda_h,
        lambda_m=lambda_m,
        lambda_3=lambda_3,
        mu=M,
    )
    u = contact_coupling_u_msbar(params)
    return {
        "family": family,
        "scan_label": scan_label,
        "curve_order": curve_order,
        "point_index": point_index,
        "varying_parameter": varying_parameter,
        "parameter_value": parameter_value,
        "is_marker": int(is_marker_value(parameter_value, marker_targets)),
        "M": M,
        "mphi": mphi,
        "rho": mphi / M,
        "gk": gk,
        "lambda_h": lambda_h,
        "lambda_m": lambda_m,
        "lambda_3": lambda_3,
        "mu": M,
        "alpha": params.alpha,
        "Re_u": float(u.real),
        "minus_Im_u": float(-u.imag),
    }


def build_scalar_overlay_rows() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    lambda_h_dense = np.linspace(-4.0 * math.pi, 4.0 * math.pi, 240)

    for curve_order, gk in enumerate(SCALAR_GK_VALUES):
        scan_label = rf"$g_\kappa={gk:g}$"
        for point_index, lambda_h in enumerate(lambda_h_dense):
            rows.append(
                build_scalar_overlay_row(
                    family="family1",
                    scan_label=scan_label,
                    curve_order=curve_order,
                    point_index=point_index,
                    varying_parameter="lambda_h",
                    parameter_value=float(lambda_h),
                    marker_targets=SCALAR_LAMBDA_H_MARKERS,
                    M=3000.0,
                    mphi=10.0,
                    gk=gk,
                    lambda_h=float(lambda_h),
                    lambda_m=1.0,
                    lambda_3=0.0,
                )
            )

    for curve_order, lambda_h in enumerate([0.0, 1.0, 3.0, 4.0 * math.pi]):
        scan_label = rf"$\lambda_h={scalar_lambda_h_label(lambda_h)}$"
        for point_index, gk in enumerate(SCALAR_GK_SCAN_VALUES):
            rows.append(
                build_scalar_overlay_row(
                    family="family2",
                    scan_label=scan_label,
                    curve_order=curve_order,
                    point_index=point_index,
                    varying_parameter="gk",
                    parameter_value=float(gk),
                    marker_targets=SCALAR_GK_MARKERS,
                    M=3000.0,
                    mphi=10.0,
                    gk=float(gk),
                    lambda_h=lambda_h,
                    lambda_m=1.0,
                    lambda_3=0.0,
                )
            )

    for curve_order, gk in enumerate(SCALAR_GK_VALUES):
        scan_label = rf"$g_\kappa={gk:g}$"
        for point_index, rho in enumerate(SCALAR_RHO_VALUES):
            rows.append(
                build_scalar_overlay_row(
                    family="family3",
                    scan_label=scan_label,
                    curve_order=curve_order,
                    point_index=point_index,
                    varying_parameter="rho",
                    parameter_value=float(rho),
                    marker_targets=SCALAR_RHO_MARKERS,
                    M=3000.0,
                    mphi=float(rho) * 3000.0,
                    gk=gk,
                    lambda_h=1.0,
                    lambda_m=1.0,
                    lambda_3=0.0,
                )
            )

    for curve_order, gk in enumerate(SCALAR_GK_VALUES):
        scan_label = rf"$g_\kappa={gk:g}$"
        for point_index, mass in enumerate(SCALAR_M_DENSE_VALUES):
            rows.append(
                build_scalar_overlay_row(
                    family="family4",
                    scan_label=scan_label,
                    curve_order=curve_order,
                    point_index=point_index,
                    varying_parameter="M",
                    parameter_value=float(mass),
                    marker_targets=SCALAR_M_MARKERS,
                    M=float(mass),
                    mphi=SCALAR_RHO_FIXED * float(mass),
                    gk=gk,
                    lambda_h=1.0,
                    lambda_m=1.0,
                    lambda_3=0.0,
                )
            )

    return rows


def save_scalar_overlay_csv(rows: list[dict[str, float | int | str]]) -> None:
    OVERLAY_CSV.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["family"]),
            int(row["curve_order"]),
            int(row["point_index"]),
        ),
    )
    with OVERLAY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OVERLAY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(ordered)


def marker_indices(parameter_values: np.ndarray, flags: np.ndarray) -> list[int]:
    indices = [int(index) for index in np.flatnonzero(flags > 0)]
    if len(indices) <= 6:
        return indices
    return [indices[0], *indices[1:-1: max(1, len(indices[1:-1]) // 3)], indices[-1]]


def family_curve_groups(
    rows: list[dict[str, float | int | str]],
    families: tuple[str, ...],
) -> dict[str, list[list[dict[str, float | int | str]]]]:
    grouped: dict[str, dict[str, list[dict[str, float | int | str]]]] = {family: defaultdict(list) for family in families}
    for row in rows:
        family = str(row["family"])
        if family not in grouped:
            continue
        grouped[family][str(row["scan_label"])].append(row)
    result: dict[str, list[list[dict[str, float | int | str]]]] = {}
    for family in families:
        curves = []
        for scan_label, points in grouped[family].items():
            del scan_label
            curves.append(sorted(points, key=lambda item: int(item["point_index"])))
        curves.sort(key=lambda curve: int(curve[0]["curve_order"]))
        result[family] = curves
    return result


def add_family_legends(
    fig: plt.Figure,
    family_handles: dict[str, list[Line2D]],
    families: tuple[str, ...],
) -> None:
    if not families:
        return
    y_positions = np.linspace(1.0, 0.18, len(families))
    for family, y_pos in zip(families, y_positions):
        legend = fig.legend(
            handles=family_handles.get(family, []),
            title=SCALAR_FAMILY_STYLES[family]["title"],
            loc="upper left",
            bbox_to_anchor=(0.79, float(y_pos)),
            frameon=True,
            framealpha=0.94,
            edgecolor="0.82",
            borderpad=0.6,
            handlelength=2.8,
        )
        legend.set_in_layout(True)


def set_overlay_axes_style(
    axes: np.ndarray,
    *,
    re_u_limits: tuple[float, float],
    minus_im_limits: tuple[float, float],
    x_limits: tuple[float, float],
) -> None:
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")

    axes[0].set_xlim(*x_limits)
    axes[1].set_xlim(*x_limits)
    axes[0].set_ylim(*re_u_limits)
    axes[1].set_ylim(*minus_im_limits)

    axes[0].axhline(0.0, color="0.2", linewidth=0.95, alpha=0.8)
    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$")
    axes[1].set_xlabel(r"$\alpha$")
    axes[1].set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$")

    for idx, ax in enumerate(axes):
        ax.grid(True, which="major", color="0.65", linewidth=0.65, alpha=0.18)
        ax.grid(False, which="minor")
        ax.text(
            0.02,
            0.97,
            f"({PANEL_LETTERS[idx]})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
        )

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 2))
    axes[0].yaxis.set_major_formatter(formatter)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))


def plot_scalar_overlay_figure(
    rows: list[dict[str, float | int | str]],
    *,
    families: tuple[str, ...],
    output_pdf: Path,
    output_png: Path | None = None,
    figure_size: tuple[float, float] = (12.0, 5.0),
    minus_im_floor: float | None = None,
) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    family_groups = family_curve_groups(rows, families)

    selected = [row for row in rows if str(row["family"]) in families]
    alpha_values = np.array([float(row["alpha"]) for row in selected], dtype=float)
    re_u_values = np.array([float(row["Re_u"]) for row in selected], dtype=float)
    minus_im_values = np.array([float(row["minus_Im_u"]) for row in selected], dtype=float)
    x_limits = (float(np.min(alpha_values)) * 0.85, float(np.max(alpha_values)) * 1.18)
    re_pad = 0.08 * max(1.0e-12, float(np.max(re_u_values) - np.min(re_u_values)))
    re_u_limits = (float(np.min(re_u_values) - re_pad), float(np.max(re_u_values) + re_pad))
    minus_im_lower = float(np.min(minus_im_values)) / 1.25
    if minus_im_floor is not None:
        minus_im_lower = max(minus_im_lower, minus_im_floor)
    minus_im_limits = (minus_im_lower, float(np.max(minus_im_values)) * 1.35)

    fig, axes = plt.subplots(1, 2, figsize=figure_size)
    fig.subplots_adjust(left=0.09, right=0.77, bottom=0.14, top=0.96, wspace=0.28)
    family_handles: dict[str, list[Line2D]] = {}
    family_markers = {"family1": "o", "family2": "s", "family3": "D", "family4": "^"}

    for family in families:
        handles: list[Line2D] = []
        for curve in family_groups[family]:
            curve_order = int(curve[0]["curve_order"])
            x = np.array([float(row["alpha"]) for row in curve], dtype=float)
            y_re = np.array([float(row["Re_u"]) for row in curve], dtype=float)
            y_im = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
            flags = np.array([int(row["is_marker"]) for row in curve], dtype=int)
            style = SCALAR_FAMILY_STYLES[family]
            marker = family_markers[family]
            line_kwargs = {
                "color": style["color"],
                "linestyle": SCALAR_LINESTYLES[curve_order % len(SCALAR_LINESTYLES)],
                "linewidth": 2.1,
                "marker": marker,
                "markersize": 4.2,
                "markerfacecolor": "white",
                "markeredgewidth": 0.8,
                "markevery": marker_indices(x, flags),
                "alpha": 0.96,
            }
            handle = axes[0].plot(x, y_re, label=str(curve[0]["scan_label"]), **line_kwargs)[0]
            axes[1].plot(x, y_im, **line_kwargs)
            handles.append(handle)
        family_handles[family] = handles

    set_overlay_axes_style(axes, re_u_limits=re_u_limits, minus_im_limits=minus_im_limits, x_limits=x_limits)
    add_family_legends(fig, family_handles, families)
    fig.savefig(output_pdf, bbox_inches="tight")
    if output_png is not None:
        fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scalar_overlay_v2(rows: list[dict[str, float | int | str]]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    family_groups = family_curve_groups(rows, ("family1", "family2"))
    lambda_curves = family_groups["family1"]
    gk_curves = family_groups["family2"]
    warm_colors = ["#B85A15", "#D4781E", "#E59D3A"]
    cool_colors = ["#1A4F8B", "#2B6CB0", "#4F8FCC", "#84B0E3"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.96, wspace=0.28)

    warm_handles: list[Line2D] = []
    for idx, curve in enumerate(lambda_curves):
        x = np.array([float(row["alpha"]) for row in curve], dtype=float)
        y_re = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        y_im = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
        flags = np.array([int(row["is_marker"]) for row in curve], dtype=int)
        color = warm_colors[idx]
        handle = axes[0].plot(
            x,
            y_re,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=4.6,
            markerfacecolor="white",
            markeredgewidth=0.9,
            markevery=marker_indices(x, flags),
            label=str(curve[0]["scan_label"]),
            zorder=3,
        )[0]
        warm_handles.append(handle)
        axes[1].plot(
            [x[0]],
            [y_im[0]],
            color=color,
            marker="o",
            markersize=6.0,
            markerfacecolor="white",
            markeredgewidth=1.1,
            linestyle="None",
            zorder=4,
        )

    center_curve = lambda_curves[1]
    center_x = float(center_curve[0]["alpha"])
    center_y_min = float(center_curve[0]["Re_u"])
    center_y_max = float(center_curve[-1]["Re_u"])
    axes[0].annotate(
        r"$-4\pi$",
        xy=(center_x, center_y_min),
        xytext=(6, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9,
        color=warm_colors[1],
    )
    axes[0].annotate(
        r"$4\pi$",
        xy=(center_x, center_y_max),
        xytext=(6, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=9,
        color=warm_colors[1],
    )

    for idx, curve in enumerate(gk_curves):
        x = np.array([float(row["alpha"]) for row in curve], dtype=float)
        y_re = np.array([float(row["Re_u"]) for row in curve], dtype=float)
        y_im = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
        flags = np.array([int(row["is_marker"]) for row in curve], dtype=int)
        color = cool_colors[idx]
        axes[0].plot(
            x,
            y_re,
            color=color,
            linestyle=SCALAR_LINESTYLES[idx % len(SCALAR_LINESTYLES)],
            linewidth=2.2,
            marker="s",
            markersize=4.4,
            markerfacecolor="white",
            markeredgewidth=0.9,
            markevery=marker_indices(x, flags),
            zorder=2,
        )
        label_offsets = [-18, -6, 8, 0]
        axes[0].annotate(
            str(curve[0]["scan_label"]),
            xy=(x[-1], y_re[-1]),
            xytext=(-6, label_offsets[idx]),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            color=color,
        )
        if idx == 0:
            axes[1].plot(
                x,
                y_im,
                color=color,
                linewidth=2.6,
                marker="s",
                markersize=4.4,
                markerfacecolor="white",
                markeredgewidth=0.9,
                markevery=marker_indices(x, flags),
                zorder=2,
            )

    axes[1].annotate(
        r"$\lambda_h=0,1,3,4\pi$ overlap",
        xy=(0.018, 8.0e-10),
        xytext=(0.0055, 1.12e-9),
        textcoords="data",
        ha="left",
        va="bottom",
        fontsize=9,
        color=cool_colors[1],
        arrowprops={"arrowstyle": "->", "color": cool_colors[1], "lw": 0.9},
    )
    axes[0].annotate(
        r"vary $\lambda_h$:" "\n" r"fixed $\alpha$",
        xy=(center_x, 2.8e-6),
        xytext=(2.5e-4, 2.0e-6),
        textcoords="data",
        ha="left",
        va="center",
        fontsize=9,
        color=warm_colors[1],
        arrowprops={"arrowstyle": "->", "color": warm_colors[1], "lw": 0.9},
    )
    axes[0].annotate(
        r"vary $g_\kappa$:" "\n" r"changes $\alpha$",
        xy=(2.0e-2, 4.0e-6),
        xytext=(1.7e-3, 4.55e-6),
        textcoords="data",
        ha="left",
        va="top",
        fontsize=9,
        color=cool_colors[1],
        arrowprops={"arrowstyle": "->", "color": cool_colors[1], "lw": 0.9},
    )
    axes[1].annotate(
        r"$\lambda_h$ scan:" "\n" r"little change in $-{\rm Im}\,u$",
        xy=(0.02, float(lambda_curves[1][0]["minus_Im_u"])),
        xytext=(0.0035, 1.7e-11),
        textcoords="data",
        ha="left",
        va="bottom",
        fontsize=9,
        color=warm_colors[1],
        arrowprops={"arrowstyle": "->", "color": warm_colors[1], "lw": 0.9},
    )

    axes[0].legend(
        handles=warm_handles,
        title=r"vary $\lambda_h$",
        loc="lower left",
        frameon=True,
        framealpha=0.94,
        edgecolor="0.82",
        handlelength=2.8,
    )

    re_limit = 1.12 * max(
        np.max(np.abs([float(row["Re_u"]) for curve in lambda_curves for row in curve])),
        np.max(np.abs([float(row["Re_u"]) for curve in gk_curves for row in curve])),
    )
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[0].set_xlim(7.5e-6, 0.12)
    axes[1].set_xlim(7.5e-6, 0.12)
    axes[0].set_ylim(-re_limit, re_limit)
    axes[1].set_ylim(1.0e-15, 1.6e-9)
    axes[0].axhline(0.0, color="0.2", linewidth=0.95, alpha=0.8)
    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$")
    axes[1].set_xlabel(r"$\alpha$")
    axes[1].set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$")
    for idx, ax in enumerate(axes):
        ax.grid(True, which="major", color="0.65", linewidth=0.65, alpha=0.18)
        ax.grid(False, which="minor")
        ax.text(0.02, 0.97, f"({PANEL_LETTERS[idx]})", transform=ax.transAxes, ha="left", va="top", fontsize=12)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 2))
    axes[0].yaxis.set_major_formatter(formatter)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    fig.savefig(OVERLAY_V2_PDF, bbox_inches="tight")
    fig.savefig(OVERLAY_V2_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scalar_overlay_mass_v2(rows: list[dict[str, float | int | str]]) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    family_groups = family_curve_groups(rows, ("family4",))
    mass_curves = family_groups["family4"]
    colors = ["#8C2D23", "#B24336", "#D06757"]
    mass_markers = {
        300.0: "o",
        1000.0: "s",
        3000.0: "D",
        10000.0: "^",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    fig.subplots_adjust(left=0.10, right=0.83, bottom=0.16, top=0.96, wspace=0.30)

    mass_handles: list[Line2D] = []
    for mass, marker in mass_markers.items():
        mass_handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="None",
                markerfacecolor="white",
                markeredgecolor="0.25",
                markersize=6.0,
                label=rf"$M={mass/1000.0:g}\,\rm TeV$",
            )
        )

    for idx, curve in enumerate(mass_curves):
        color = colors[idx]
        x = float(curve[0]["alpha"])
        scaled_re = float(curve[0]["Re_u"]) * float(curve[0]["M"]) ** 2
        scaled_im = float(curve[0]["minus_Im_u"]) * float(curve[0]["M"]) ** 2
        for mass, marker in mass_markers.items():
            axes[0].plot(
                [x],
                [scaled_re],
                marker=marker,
                markersize=6.4,
                markerfacecolor="white",
                markeredgewidth=1.0,
                markeredgecolor=color,
                linestyle="None",
                zorder=3,
            )
            axes[1].plot(
                [x],
                [scaled_im],
                marker=marker,
                markersize=6.4,
                markerfacecolor="white",
                markeredgewidth=1.0,
                markeredgecolor=color,
                linestyle="None",
                zorder=3,
            )
        offset_a = (6, 8) if idx > 0 else (8, 10)
        offset_b = (6, 8) if idx > 0 else (10, 14)
        axes[0].annotate(rf"$g_\kappa={float(curve[0]['gk']):g}$", xy=(x, scaled_re), xytext=offset_a, textcoords="offset points", color=color, fontsize=9)
        axes[1].annotate(rf"$g_\kappa={float(curve[0]['gk']):g}$", xy=(x, scaled_im), xytext=offset_b, textcoords="offset points", color=color, fontsize=9)

    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[0].set_xlim(2.5e-3, 0.095)
    axes[1].set_xlim(2.5e-3, 0.095)
    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"$M^2\,{\rm Re}\,u$")
    axes[1].set_xlabel(r"$\alpha$")
    axes[1].set_ylabel(r"$M^2(-{\rm Im}\,u)$")
    axes[0].text(0.08, 0.94, r"all $M$ markers overlap", transform=axes[0].transAxes, ha="left", va="top", fontsize=9, color=colors[1])
    for idx, ax in enumerate(axes):
        ax.grid(True, which="major", color="0.65", linewidth=0.65, alpha=0.18)
        ax.grid(False, which="minor")
        ax.text(0.02, 0.97, f"({PANEL_LETTERS[idx]})", transform=ax.transAxes, ha="left", va="top", fontsize=12)
    fig.legend(handles=mass_handles, title=r"vary $M$", loc="upper left", bbox_to_anchor=(0.84, 0.96), frameon=True, framealpha=0.94, edgecolor="0.82")
    fig.savefig(OVERLAY_MASS_V2_PDF, bbox_inches="tight")
    fig.savefig(OVERLAY_MASS_V2_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scalar_overlay_mass_raw_v2(rows: list[dict[str, float | int | str]]) -> None:
    plot_scalar_overlay_figure(
        rows,
        families=("family4",),
        output_pdf=OVERLAY_MASS_RAW_V2_PDF,
        figure_size=(10.0, 4.8),
    )


def summarize_scalar_overlay(rows: list[dict[str, float | int | str]]) -> None:
    family_groups = family_curve_groups(rows, ("family1", "family2", "family3", "family4"))
    family_re_spans: dict[str, float] = {}
    family_alpha_spans: dict[str, float] = {}
    family_im_spans: dict[str, float] = {}

    for family, curves in family_groups.items():
        re_spans = []
        alpha_spans = []
        im_spans = []
        for curve in curves:
            alpha_values = np.array([float(row["alpha"]) for row in curve], dtype=float)
            re_values = np.array([float(row["Re_u"]) for row in curve], dtype=float)
            im_values = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float)
            re_spans.append(float(np.max(re_values) - np.min(re_values)))
            alpha_spans.append(float(np.max(alpha_values) - np.min(alpha_values)))
            im_spans.append(float(np.max(im_values) - np.min(im_values)))
        family_re_spans[family] = max(re_spans)
        family_alpha_spans[family] = max(alpha_spans)
        family_im_spans[family] = max(im_spans)

    family4_curves = family_groups["family4"]
    scaled_re_spreads = []
    scaled_im_spreads = []
    for curve in family4_curves:
        masses = np.array([float(row["M"]) for row in curve], dtype=float)
        scaled_re = np.array([float(row["Re_u"]) for row in curve], dtype=float) * masses**2
        scaled_im = np.array([float(row["minus_Im_u"]) for row in curve], dtype=float) * masses**2
        scaled_re_spreads.append(float((np.max(scaled_re) - np.min(scaled_re)) / max(np.max(np.abs(scaled_re)), 1.0e-300)))
        scaled_im_spreads.append(float((np.max(scaled_im) - np.min(scaled_im)) / max(np.max(np.abs(scaled_im)), 1.0e-300)))

    lines = [
        "Universal scalar overlay summary\n",
        "===============================\n\n",
        f"curve CSV: {OVERLAY_CSV}\n",
        f"main figure PDF: {OVERLAY_V2_PDF}\n",
        f"main figure PNG: {OVERLAY_V2_PNG}\n",
        f"mass-scaling PDF: {OVERLAY_MASS_V2_PDF}\n",
        f"mass-scaling PNG: {OVERLAY_MASS_V2_PNG}\n",
        f"raw mass appendix PDF: {OVERLAY_MASS_RAW_V2_PDF}\n",
        f"rho appendix PDF: {OVERLAY_RHO_APPENDIX_PDF}\n\n",
        "Numerical spans\n",
        "---------------\n",
        f"vary lambda_h: max span in Re_u = {family_re_spans['family1']:.8e} GeV^-2, max span in -Im_u = {family_im_spans['family1']:.8e} GeV^-2, max span in alpha = {family_alpha_spans['family1']:.8e}\n",
        f"vary g_kappa: max span in Re_u = {family_re_spans['family2']:.8e} GeV^-2, max span in -Im_u = {family_im_spans['family2']:.8e} GeV^-2, max span in alpha = {family_alpha_spans['family2']:.8e}\n",
        f"vary rho: max span in Re_u = {family_re_spans['family3']:.8e} GeV^-2, max span in -Im_u = {family_im_spans['family3']:.8e} GeV^-2, max span in alpha = {family_alpha_spans['family3']:.8e}\n",
        f"vary M: max span in Re_u = {family_re_spans['family4']:.8e} GeV^-2, max span in -Im_u = {family_im_spans['family4']:.8e} GeV^-2, max span in alpha = {family_alpha_spans['family4']:.8e}\n\n",
        "Requested interpretation\n",
        "------------------------\n",
        "vary lambda_h changes Re_u at fixed alpha, and the change in -Im_u is negligible in this scan.\n",
        "vary g_kappa changes alpha and traces the long horizontal motion in the universal plane.\n",
        (
            "vary M gives a 1/M^2 rescaling of the contact terms at fixed dimensionless couplings. "
            f"The collapse of M^2 Re_u and M^2(-Im_u) is exact to numerical precision, with fractional spreads "
            f"{max(scaled_re_spreads):.3e} and {max(scaled_im_spreads):.3e}.\n"
        ),
        "vary rho mostly affects -Im_u on a smaller absolute scale than the lambda_h-driven motion in Re_u.\n",
        "no experimental constraints are imposed in this universal plot.\n",
    ]
    OVERLAY_SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")


def run_scalar_overlay_figure() -> None:
    rows = build_scalar_overlay_rows()
    save_scalar_overlay_csv(rows)
    plot_scalar_overlay_v2(rows)
    plot_scalar_overlay_mass_v2(rows)
    plot_scalar_overlay_mass_raw_v2(rows)
    plot_scalar_overlay_figure(
        rows,
        families=("family3",),
        output_pdf=OVERLAY_RHO_APPENDIX_PDF,
        figure_size=(10.2, 4.6),
        minus_im_floor=1.0e-20,
    )
    summarize_scalar_overlay(rows)


def main() -> None:
    args = parse_args()
    if not args.sqrt_gstar_table.exists():
        raise FileNotFoundError(f"sqrt(gstar) table not found: {args.sqrt_gstar_table}")

    _, _, use_table_heff = inspect_table_and_write_summary(args)
    if not args.skip_denominator:
        run_denominator_diagnostic(args)
    if not args.skip_pilot:
        run_pilot_scan(args, use_table_heff=use_table_heff)
    if not args.skip_overlay:
        run_scalar_overlay_figure()


if __name__ == "__main__":
    main()

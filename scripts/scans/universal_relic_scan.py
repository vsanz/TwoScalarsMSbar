#!/usr/bin/env python3
"""Universal non-relativistic relic scan in (alpha, Re_u, Im_u)."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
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

from simp.boltzmann import solve_boltzmann_relic
from simp.sommerfeld import G_MSbar_zero_E, full_enhancement
from simp.universal import model_params_from_alpha, sigma_canonical_geV2

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"

OUT_ALPHA_REU_CSV = DATA_DIR / "universal_relic_alpha_reu.csv"
OUT_ALPHA_IMU_CSV = DATA_DIR / "universal_relic_alpha_imu.csv"
OUT_REU_IMU_CSV = DATA_DIR / "universal_relic_reu_imu.csv"
OUT_DIAGNOSTICS = DATA_DIR / "universal_relic_diagnostics.txt"

OUT_ALPHA_REU_PDF = PAPER_DIR / "universal_relic_alpha_reu_panels.pdf"
OUT_ALPHA_IMU_PDF = PAPER_DIR / "universal_relic_alpha_imu_panels.pdf"
OUT_REU_IMU_PDF = PAPER_DIR / "universal_relic_reu_imu_panels.pdf"

OMEGA_TARGET = 0.12
REFERENCE_X = 20.0
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
RE_U_MIN = -5.0e-5
RE_U_MAX = 5.0e-5
MINUS_IM_U_MIN = 1.0e-11
MINUS_IM_U_MAX = 1.0e-6

FIELDNAMES = [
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
    parser.add_argument(
        "--planes",
        nargs="+",
        choices=("A", "B", "C", "all"),
        default=["all"],
        help="Which plane(s) to compute.",
    )
    parser.add_argument("--pilot", action="store_true", help="Use a smaller verification grid.")
    parser.add_argument("--alpha-count", type=int, default=None, help="Override the number of alpha grid points.")
    parser.add_argument("--reu-count", type=int, default=None, help="Override the number of Re_u grid points.")
    parser.add_argument("--imu-count", type=int, default=None, help="Override the number of minus_Im_u grid points.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument(
        "--thermal-workers",
        type=int,
        default=1,
        help="Number of threads used inside each Boltzmann thermal-average grid evaluation.",
    )
    parser.add_argument("--x-final", type=float, default=1.0e5)
    parser.add_argument("--n-x-average", type=int, default=90)
    parser.add_argument("--y-max", type=float, default=8.0)
    parser.add_argument("--epsrel", type=float, default=2.0e-4)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--M", type=float, default=3000.0)
    parser.add_argument("--mphi", type=float, default=10.0)
    parser.add_argument("--mu", type=float, default=3000.0)
    parser.add_argument(
        "--sigma-v-tree-input",
        type=float,
        default=None,
        help="Tree-level sigma v input in GeV^-2. Defaults to the canonical 3e-26 cm^3/s value.",
    )
    parser.add_argument(
        "--sqrt-gstar-table",
        type=Path,
        default=DEFAULT_GSTAR_TABLE,
        help="Path to a table whose first column is T[GeV] and second column is sqrt(gstar).",
    )
    parser.add_argument(
        "--use-table-heff-for-yeq",
        action="store_true",
        help="Use the optional third-column heff(T) for Yeq instead of constant gstar_s.",
    )
    parser.add_argument("--gstar-s-yeq", type=float, default=90.0)
    parser.add_argument(
        "--output-tag",
        default="",
        help="Optional suffix added before file extensions, useful for pilot runs.",
    )
    return parser.parse_args()


def canonical_sigma_input(args: argparse.Namespace) -> float:
    return args.sigma_v_tree_input if args.sigma_v_tree_input is not None else sigma_canonical_geV2()


def alpha_values(args: argparse.Namespace) -> np.ndarray:
    count = args.alpha_count if args.alpha_count is not None else (16 if args.pilot else 80)
    return np.logspace(np.log10(1.0e-4), np.log10(0.3), count)


def re_u_values(args: argparse.Namespace) -> np.ndarray:
    count = args.reu_count if args.reu_count is not None else (21 if args.pilot else 100)
    return np.linspace(RE_U_MIN, RE_U_MAX, count)


def minus_im_u_values(args: argparse.Namespace) -> np.ndarray:
    count = args.imu_count if args.imu_count is not None else (18 if args.pilot else 100)
    return np.logspace(np.log10(MINUS_IM_U_MIN), np.log10(MINUS_IM_U_MAX), count)


def plane_a_panels() -> list[float]:
    return [1.0e-10, 1.0e-9, 1.0e-8, 1.0e-7]


def plane_b_panels() -> list[float]:
    return [-3.0e-5, 0.0, 3.0e-5, 5.0e-5]


def plane_c_panels() -> list[float]:
    return [0.005, 0.02, 0.05, 0.1]


def file_with_tag(path: Path, tag: str) -> Path:
    if not tag:
        return path
    return path.with_name(f"{path.stem}_{tag}{path.suffix}")


def solve_standard_alpha(alpha: float, args: argparse.Namespace) -> float:
    params = model_params_from_alpha(args.M, args.mphi, alpha, mu=args.mu)
    result = solve_boltzmann_relic(
        params,
        mode="standard",
        x_final=args.x_final,
        n_x_average=args.n_x_average,
        sigma_v_tree_input=canonical_sigma_input(args),
        gstar_mode="table",
        sqrt_gstar_table=args.sqrt_gstar_table,
        use_table_heff_for_yeq=args.use_table_heff_for_yeq,
        gstar_s=args.gstar_s_yeq,
        y_max=args.y_max,
        epsrel=args.epsrel,
        limit=args.limit,
        n_workers=args.thermal_workers,
    )
    return float(result["omega_h2"])


def _full_point_payload(task: dict[str, float | str | bool]) -> dict[str, float | str]:
    alpha = float(task["alpha"])
    re_u = float(task["Re_u"])
    minus_im_u = float(task["minus_Im_u"])
    params = model_params_from_alpha(
        float(task["M"]),
        float(task["mphi"]),
        alpha,
        mu=float(task["mu"]),
    )
    u_override = complex(re_u, -minus_im_u)
    result = solve_boltzmann_relic(
        params,
        mode="full",
        x_final=float(task["x_final"]),
        n_x_average=int(task["n_x_average"]),
        sigma_v_tree_input=float(task["sigma_v_tree_input"]),
        u_override=u_override,
        gstar_mode="table",
        sqrt_gstar_table=str(task["sqrt_gstar_table"]),
        use_table_heff_for_yeq=bool(task["use_table_heff_for_yeq"]),
        gstar_s=float(task["gstar_s_yeq"]),
        y_max=float(task["y_max"]),
        epsrel=float(task["epsrel"]),
        limit=int(task["limit"]),
        n_workers=int(task["thermal_workers"]),
    )
    v_ref = 1.0 / math.sqrt(float(task["reference_x"]))
    enhancement = full_enhancement(params, v_ref, u_override=u_override)
    ratio_s = float(enhancement.S_full / enhancement.S_standard) if enhancement.S_standard > 0.0 else math.nan
    return {
        "plane": str(task["plane"]),
        "panel_value": float(task["panel_value"]),
        "alpha": alpha,
        "Re_u": re_u,
        "Im_u": -minus_im_u,
        "minus_Im_u": minus_im_u,
        "omega_full": float(result["omega_h2"]),
        "ratio_S_x20": ratio_s,
        "denominator_abs_sq_x20": float(enhancement.denominator),
    }


def run_parallel_full_points(tasks: list[dict[str, float | str | bool]], workers: int) -> list[dict[str, float | str]]:
    if workers <= 1:
        return [_full_point_payload(task) for task in tqdm(tasks, desc="full points", unit="pt")]

    results: list[dict[str, float | str]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in tqdm(
            pool.map(_full_point_payload, tasks, chunksize=max(1, len(tasks) // max(4 * workers, 1))),
            total=len(tasks),
            desc="full points",
            unit="pt",
        ):
            results.append(row)
    return results


def rows_to_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(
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
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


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


def plot_plane(
    rows: list[dict[str, float | str]],
    *,
    panel_values: list[float],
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
) -> None:
    configure_matplotlib()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.2), constrained_layout=True)
    axes = axes.ravel()
    ratios = np.array([float(row["log10_ratio_omega"]) for row in rows if math.isfinite(float(row["log10_ratio_omega"]))], dtype=float)
    color_limit = max(0.2, float(np.nanmax(np.abs(ratios)))) if ratios.size else 1.0
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#e8e8e8")

    legend_handles = [
        Line2D([0], [0], color="black", lw=2.0, label=r"$\Omega_{\rm full}h^2=0.12$"),
        Line2D([0], [0], color="0.35", lw=2.0, ls="--", label=r"$\Omega_{\rm standard}h^2=0.12$"),
    ]

    mesh = None
    for idx, (ax, panel_value) in enumerate(zip(axes, panel_values)):
        x, y, ratio = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="log10_ratio_omega")
        _, _, omega_full = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="omega_full")
        _, _, omega_standard = make_panel_grid(rows, panel_value, x_key=x_key, y_key=y_key, z_key="omega_standard")

        masked_ratio = np.ma.masked_invalid(ratio)
        mesh = ax.pcolormesh(
            x,
            y,
            masked_ratio,
            shading="auto",
            cmap=cmap,
            norm=TwoSlopeNorm(vcenter=0.0, vmin=-color_limit, vmax=color_limit),
            rasterized=True,
        )
        contour_if_present(ax, x, y, omega_full, levels=[OMEGA_TARGET], colors="black", linewidths=2.0)
        contour_if_present(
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

    assert mesh is not None
    axes[0].legend(handles=legend_handles, loc="lower left", frameon=True, framealpha=0.92, edgecolor="0.82")
    cbar = fig.colorbar(mesh, ax=axes, pad=0.02, shrink=0.94)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def build_rows_with_standard(
    full_rows: list[dict[str, float | str]],
    standard_lookup: dict[tuple[float, float], float],
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for row in full_rows:
        panel_value = float(row["panel_value"])
        alpha = float(row["alpha"])
        omega_standard = standard_lookup[(panel_value, alpha)]
        omega_full = float(row["omega_full"])
        ratio = omega_full / omega_standard if omega_standard > 0.0 else math.nan
        log_ratio = math.log10(ratio) if ratio > 0.0 else math.nan
        merged = dict(row)
        merged["omega_standard"] = omega_standard
        merged["ratio_omega"] = ratio
        merged["log10_ratio_omega"] = log_ratio
        rows.append(merged)
    return rows


def compute_plane_a(args: argparse.Namespace) -> list[dict[str, float | str]]:
    alphas = alpha_values(args)
    re_values = re_u_values(args)
    panels = plane_a_panels()
    standard_by_alpha = {
        float(alpha): solve_standard_alpha(float(alpha), args)
        for alpha in tqdm(alphas, desc="A standard", unit="alpha")
    }
    standard_lookup = {
        (panel, float(alpha)): standard_by_alpha[float(alpha)]
        for panel in panels
        for alpha in alphas
    }
    tasks: list[dict[str, float | str | bool]] = []
    for panel in panels:
        for alpha in alphas:
            for re_u in re_values:
                tasks.append(
                    {
                        "plane": "A",
                        "panel_value": panel,
                        "alpha": float(alpha),
                        "Re_u": float(re_u),
                        "minus_Im_u": float(panel),
                        "M": float(args.M),
                        "mphi": float(args.mphi),
                        "mu": float(args.mu),
                        "sigma_v_tree_input": float(canonical_sigma_input(args)),
                        "sqrt_gstar_table": str(args.sqrt_gstar_table),
                        "use_table_heff_for_yeq": bool(args.use_table_heff_for_yeq),
                        "gstar_s_yeq": float(args.gstar_s_yeq),
                        "x_final": float(args.x_final),
                        "n_x_average": int(args.n_x_average),
                        "y_max": float(args.y_max),
                        "epsrel": float(args.epsrel),
                        "limit": int(args.limit),
                        "reference_x": float(REFERENCE_X),
                        "thermal_workers": int(args.thermal_workers),
                    }
                )
    return build_rows_with_standard(run_parallel_full_points(tasks, args.workers), standard_lookup)


def compute_plane_b(args: argparse.Namespace) -> list[dict[str, float | str]]:
    alphas = alpha_values(args)
    minus_im_values = minus_im_u_values(args)
    panels = plane_b_panels()
    standard_by_alpha = {
        float(alpha): solve_standard_alpha(float(alpha), args)
        for alpha in tqdm(alphas, desc="B standard", unit="alpha")
    }
    standard_lookup = {
        (panel, float(alpha)): standard_by_alpha[float(alpha)]
        for panel in panels
        for alpha in alphas
    }
    tasks: list[dict[str, float | str | bool]] = []
    for panel in panels:
        for alpha in alphas:
            for minus_im_u in minus_im_values:
                tasks.append(
                    {
                        "plane": "B",
                        "panel_value": panel,
                        "alpha": float(alpha),
                        "Re_u": float(panel),
                        "minus_Im_u": float(minus_im_u),
                        "M": float(args.M),
                        "mphi": float(args.mphi),
                        "mu": float(args.mu),
                        "sigma_v_tree_input": float(canonical_sigma_input(args)),
                        "sqrt_gstar_table": str(args.sqrt_gstar_table),
                        "use_table_heff_for_yeq": bool(args.use_table_heff_for_yeq),
                        "gstar_s_yeq": float(args.gstar_s_yeq),
                        "x_final": float(args.x_final),
                        "n_x_average": int(args.n_x_average),
                        "y_max": float(args.y_max),
                        "epsrel": float(args.epsrel),
                        "limit": int(args.limit),
                        "reference_x": float(REFERENCE_X),
                        "thermal_workers": int(args.thermal_workers),
                    }
                )
    return build_rows_with_standard(run_parallel_full_points(tasks, args.workers), standard_lookup)


def compute_plane_c(args: argparse.Namespace) -> list[dict[str, float | str]]:
    re_values = re_u_values(args)
    minus_im_values = minus_im_u_values(args)
    panels = plane_c_panels()
    standard_lookup = {
        (panel, panel): solve_standard_alpha(panel, args)
        for panel in tqdm(panels, desc="C standard", unit="panel")
    }
    tasks: list[dict[str, float | str | bool]] = []
    for panel in panels:
        for re_u in re_values:
            for minus_im_u in minus_im_values:
                tasks.append(
                    {
                        "plane": "C",
                        "panel_value": panel,
                        "alpha": float(panel),
                        "Re_u": float(re_u),
                        "minus_Im_u": float(minus_im_u),
                        "M": float(args.M),
                        "mphi": float(args.mphi),
                        "mu": float(args.mu),
                        "sigma_v_tree_input": float(canonical_sigma_input(args)),
                        "sqrt_gstar_table": str(args.sqrt_gstar_table),
                        "use_table_heff_for_yeq": bool(args.use_table_heff_for_yeq),
                        "gstar_s_yeq": float(args.gstar_s_yeq),
                        "x_final": float(args.x_final),
                        "n_x_average": int(args.n_x_average),
                        "y_max": float(args.y_max),
                        "epsrel": float(args.epsrel),
                        "limit": int(args.limit),
                        "reference_x": float(REFERENCE_X),
                        "thermal_workers": int(args.thermal_workers),
                    }
                )
    return build_rows_with_standard(run_parallel_full_points(tasks, args.workers), standard_lookup)


def write_diagnostics(args: argparse.Namespace) -> None:
    path = file_with_tag(OUT_DIAGNOSTICS, args.output_tag)
    v_ref = 1.0 / math.sqrt(REFERENCE_X)
    representative_points = [
        (0.02, -5.0e-5, 1.0e-8),
        (0.02, 0.0, 1.0e-8),
        (0.02, 5.0e-5, 1.0e-8),
        (0.05, 0.0, 1.0e-6),
        (0.1, 5.0e-5, 1.0e-6),
    ]
    alpha_refs = plane_c_panels()
    lines = [
        "Universal relic diagnostics\n",
        "==========================\n\n",
        f"M = {args.M:.6g} GeV\n",
        f"mphi = {args.mphi:.6g} GeV\n",
        f"mu = {args.mu:.6g} GeV\n",
        f"sigma_v_tree_input = {canonical_sigma_input(args):.8e} GeV^-2\n",
        f"reference_x = {REFERENCE_X:.6g}\n",
        f"reference_v = 1/sqrt(x) = {v_ref:.8e}\n",
        f"sqrt(gstar) table = {args.sqrt_gstar_table}\n",
        (
            "Yeq treatment = heff(T) from the table\n\n"
            if args.use_table_heff_for_yeq
            else f"Yeq treatment = constant gstar_s = {args.gstar_s_yeq:.6g}\n\n"
        ),
        "Sensitivity coefficients from\n",
        "  |1 + u G|^2 = 1 + 2 Re(uG) + |uG|^2\n",
        "with u = Re_u - i minus_Im_u.\n\n",
    ]

    span_re_values: list[float] = []
    span_im_values: list[float] = []
    coeff_ratio_values: list[float] = []

    for alpha in alpha_refs:
        params = model_params_from_alpha(args.M, args.mphi, alpha, mu=args.mu)
        G = G_MSbar_zero_E(params, v_ref)
        coeff_re = 2.0 * G.real
        coeff_minus_im = 2.0 * G.imag
        span_re = abs(coeff_re) * (RE_U_MAX - RE_U_MIN)
        span_im = abs(coeff_minus_im) * (MINUS_IM_U_MAX - MINUS_IM_U_MIN)
        span_re_values.append(span_re)
        span_im_values.append(span_im)
        coeff_ratio_values.append(abs(G.real) / max(abs(G.imag), 1.0e-300))
        lines.extend(
            [
                f"alpha = {alpha:.6g}\n",
                f"  G_MSbar(0;E_ref) = {G.real:.8e} + i {G.imag:.8e}\n",
                f"  2 Re_u ReG coefficient = {coeff_re:.8e}\n",
                f"  2 minus_Im_u ImG coefficient = {coeff_minus_im:.8e}\n",
                f"  span from Re_u scan range = {span_re:.8e}\n",
                f"  span from minus_Im_u scan range = {span_im:.8e}\n",
                f"  |ReG|/|ImG| = {abs(G.real) / max(abs(G.imag), 1.0e-300):.8e}\n\n",
            ]
        )

    median_coeff_ratio = float(np.median(np.asarray(coeff_ratio_values, dtype=float)))
    median_span_ratio = float(
        np.median(np.asarray(span_re_values, dtype=float) / np.maximum(np.asarray(span_im_values, dtype=float), 1.0e-300))
    )
    if median_span_ratio > 5.0 and median_coeff_ratio > 1.5:
        interpretation = "both"
    elif median_span_ratio > 5.0:
        interpretation = "ranges"
    else:
        interpretation = "linear_term"

    lines.extend(
        [
            "Interpretation guide\n",
            "--------------------\n",
            f"median |ReG|/|ImG| = {median_coeff_ratio:.8e}\n",
            f"median span(Re_u)/span(minus_Im_u) = {median_span_ratio:.8e}\n",
            f"heuristic classification = {interpretation}\n\n",
            "Representative denominator points\n",
            "-------------------------------\n",
        ]
    )

    for alpha, re_u, minus_im_u in representative_points:
        params = model_params_from_alpha(args.M, args.mphi, alpha, mu=args.mu)
        G = G_MSbar_zero_E(params, v_ref)
        u = complex(re_u, -minus_im_u)
        uG = u * G
        denominator = abs(1.0 + uG) ** 2
        linear_piece = 1.0 + 2.0 * uG.real
        quadratic_piece = abs(uG) ** 2
        lines.extend(
            [
                f"alpha={alpha:.6g}, Re_u={re_u:.8e}, minus_Im_u={minus_im_u:.8e}\n",
                f"  G = {G.real:.8e} + i {G.imag:.8e}\n",
                f"  uG = {uG.real:.8e} + i {uG.imag:.8e}\n",
                f"  Re(uG) = {uG.real:.8e}\n",
                f"  Im(uG) = {uG.imag:.8e}\n",
                f"  |1 + uG|^2 = {denominator:.8e}\n",
                f"  1 + 2 Re(uG) = {linear_piece:.8e}\n",
                f"  |uG|^2 = {quadratic_piece:.8e}\n",
                f"  reconstructed = {linear_piece + quadratic_piece:.8e}\n\n",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def run_plane_a_outputs(rows: list[dict[str, float | str]], args: argparse.Namespace) -> None:
    rows_to_csv(file_with_tag(OUT_ALPHA_REU_CSV, args.output_tag), rows)
    plot_plane(
        rows,
        panel_values=plane_a_panels(),
        x_key="alpha",
        y_key="Re_u",
        x_label=r"$\alpha$",
        y_label=r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=file_with_tag(OUT_ALPHA_REU_PDF, args.output_tag),
        panel_title=lambda value: rf"$-{{\rm Im}}\,u = {value:.0e}\,{{\rm GeV}}^{{-2}}$",
        x_scale="log",
        horizontal_zero=True,
    )


def run_plane_b_outputs(rows: list[dict[str, float | str]], args: argparse.Namespace) -> None:
    rows_to_csv(file_with_tag(OUT_ALPHA_IMU_CSV, args.output_tag), rows)
    plot_plane(
        rows,
        panel_values=plane_b_panels(),
        x_key="alpha",
        y_key="minus_Im_u",
        x_label=r"$\alpha$",
        y_label=r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=file_with_tag(OUT_ALPHA_IMU_PDF, args.output_tag),
        panel_title=lambda value: rf"${{\rm Re}}\,u = {value:.0e}\,{{\rm GeV}}^{{-2}}$",
        x_scale="log",
        y_scale="log",
    )


def run_plane_c_outputs(rows: list[dict[str, float | str]], args: argparse.Namespace) -> None:
    rows_to_csv(file_with_tag(OUT_REU_IMU_CSV, args.output_tag), rows)
    plot_plane(
        rows,
        panel_values=plane_c_panels(),
        x_key="Re_u",
        y_key="minus_Im_u",
        x_label=r"${\rm Re}\,u\ [{\rm GeV}^{-2}]$",
        y_label=r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$",
        output_pdf=file_with_tag(OUT_REU_IMU_PDF, args.output_tag),
        panel_title=lambda value: rf"$\alpha = {value:.3g}$",
        y_scale="log",
        vertical_zero=True,
    )


def main() -> None:
    args = parse_args()
    if not args.sqrt_gstar_table.exists():
        raise FileNotFoundError(f"sqrt(gstar) table not found: {args.sqrt_gstar_table}")

    planes = set(args.planes)
    if "all" in planes:
        planes = {"A", "B", "C"}

    if "A" in planes:
        run_plane_a_outputs(compute_plane_a(args), args)
    if "B" in planes:
        run_plane_b_outputs(compute_plane_b(args), args)
    if "C" in planes:
        run_plane_c_outputs(compute_plane_c(args), args)
    write_diagnostics(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full-resolution model-level viability-ratio scan for uhat_im targets."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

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
from matplotlib.ticker import MaxNLocator
from scipy.optimize import brentq

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
OUTPUT_CSV = REPO_ROOT / "outputs" / "model_resonance" / "model_uhat_im_target_ratio_full.csv"
OUTPUT_SUMMARY = REPO_ROOT / "outputs" / "model_resonance" / "model_uhat_im_target_ratio_summary.txt"
OUTPUT_FIGURE = REPO_ROOT / "figures" / "model_uhat_im_target_ratio"

TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0
MASS = 1000.0
MU = MASS
LAMBDA_3 = 0.0
DEFAULT_DELTAS = (-0.02, 0.0, 0.02)
DEFAULT_LAMBDA_H_VALUES = (1.0, 2.0, 3.0, 4.0)


@dataclass(frozen=True)
class SolverConfig:
    x_initial: float
    x_final: float
    n_x_points: int
    y_max: float
    n_y_nodes: int
    rtol: float
    atol: float
    sqrt_gstar_table: Path
    use_table_heff_for_yeq: bool


@dataclass(frozen=True)
class RootResult:
    uhat_im_target: float
    omega_at_target: float
    bracket_low: float
    bracket_high: float
    residual_rel: float
    bracket_count: int
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--n-rmass", type=int, default=61)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--production-settings-yaml", type=Path, default=PRODUCTION_SETTINGS_YAML)
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    return parser.parse_args()


def load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        text = value.strip()
        if text in {"true", "false"}:
            parsed: Any = text == "true"
        else:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = text
        data[key.strip()] = parsed
    return data


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_solver_config(settings_yaml: dict[str, Any], table_path: Path) -> SolverConfig:
    return SolverConfig(
        x_initial=float(settings_yaml["x_initial"]),
        x_final=float(settings_yaml["x_final"]),
        n_x_points=int(settings_yaml["thermal_grid_point_count"]),
        y_max=float(ast.literal_eval(str(settings_yaml["velocity_grid_range"]))[1]),
        n_y_nodes=int(settings_yaml["velocity_grid_point_count"]),
        rtol=float(settings_yaml["rtol"]),
        atol=float(settings_yaml["atol"]),
        sqrt_gstar_table=table_path,
        use_table_heff_for_yeq=True,
    )


def x_grid(config: SolverConfig) -> np.ndarray:
    return np.logspace(np.log10(config.x_initial), np.log10(config.x_final), config.n_x_points)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.15,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def eta3_num(metadata: dict[str, Any]) -> float:
    return float(metadata["alpha_peak"]) / float(metadata["rho"])


def model_coords(M_over_mphi: float, eta: float) -> tuple[float, float, float]:
    rho = 1.0 / float(M_over_mphi)
    gkappa = math.sqrt(4.0 * math.pi * rho * eta)
    alpha = gkappa**2 / (4.0 * math.pi)
    return rho, gkappa, alpha


def build_params(M_over_mphi: float, gkappa: float, lambda_h: float) -> ModelParams:
    return ModelParams(
        M=MASS,
        mphi=MASS / float(M_over_mphi),
        kappa=float(gkappa) * MASS,
        lambda_h=float(lambda_h),
        lambda_m=0.0,
        lambda_3=LAMBDA_3,
        mu=MU,
    )


class SliceTargetSolver:
    def __init__(self, params_zero_lambda_m: ModelParams, config: SolverConfig) -> None:
        self.params = params_zero_lambda_m
        self.config = config
        self.xvals = x_grid(config)
        self.cache = build_long_distance_thermal_cache(
            params_zero_lambda_m,
            self.xvals,
            y_max=config.y_max,
            n_y_nodes=config.n_y_nodes,
        )
        self._standard_cache: dict[float, float] = {}
        self._full_cache: dict[tuple[float, float], float] = {}

    def _solve(self, sigma_grid: np.ndarray) -> float:
        result = solve_boltzmann_from_sigma_grid(
            self.params,
            self.xvals,
            sigma_grid,
            gstar_mode="table",
            sqrt_gstar_table=self.config.sqrt_gstar_table,
            use_table_heff_for_yeq=self.config.use_table_heff_for_yeq,
            rtol=self.config.rtol,
            atol=self.config.atol,
        )
        return float(result["omega_h2"])

    def omega_standard(self, uhat_im: float) -> float:
        key = float(uhat_im)
        if key not in self._standard_cache:
            sigma_tree = 4.0 * key / (self.params.M**2)
            sigma_grid = sigma_tree * self.cache.standard_reduced_sigma_grid
            self._standard_cache[key] = self._solve(sigma_grid)
        return self._standard_cache[key]

    def omega_full(self, re_u_hat: float, uhat_im: float) -> float:
        key = (float(re_u_hat), float(uhat_im))
        if key not in self._full_cache:
            sigma_tree = 4.0 * float(uhat_im) / (self.params.M**2)
            u_override = complex(float(re_u_hat) / (self.params.M**2), -float(uhat_im) / (self.params.M**2))
            sigma_grid = full_sigma_grids_from_u_values(self.cache, np.array([u_override], dtype=complex), sigma_tree)[0]
            self._full_cache[key] = self._solve(sigma_grid)
        return self._full_cache[key]


def bracket_and_root(omega_of_uhat_im: Callable[[float], float], *, low: float = ROOT_LOW, high: float = ROOT_HIGH) -> RootResult:
    grid = np.logspace(np.log10(low), np.log10(high), 33)
    residuals: list[tuple[float, float]] = []
    try:
        for point in grid:
            residuals.append((float(point), float(omega_of_uhat_im(float(point))) - TARGET_OMEGA))
    except Exception as exc:
        return RootResult(math.nan, math.nan, low, high, math.inf, 0, f"failed_eval: {exc}")

    sign_change_pairs: list[tuple[float, float, float, float]] = []
    for (left, f_left), (right, f_right) in zip(residuals[:-1], residuals[1:]):
        if not (np.isfinite(f_left) and np.isfinite(f_right)):
            continue
        if f_left == 0.0:
            sign_change_pairs.append((left, left, f_left, f_left))
        elif f_left * f_right < 0.0:
            sign_change_pairs.append((left, right, f_left, f_right))
    bracket_count = len(sign_change_pairs)
    if bracket_count == 0:
        return RootResult(math.nan, math.nan, low, high, math.inf, 0, "no_bracket")
    if bracket_count > 1:
        first = sign_change_pairs[0]
        return RootResult(math.nan, math.nan, float(first[0]), float(first[1]), math.inf, bracket_count, "multiple_brackets")

    left, right, f_left, _ = sign_change_pairs[0]
    if left == right and f_left == 0.0:
        omega = omega_of_uhat_im(left)
        return RootResult(left, omega, left, right, abs(omega / TARGET_OMEGA - 1.0), 1, "ok")

    def residual(log10_uhat_im: float) -> float:
        return omega_of_uhat_im(10.0**log10_uhat_im) - TARGET_OMEGA

    root_log = brentq(residual, np.log10(left), np.log10(right), xtol=1.0e-6, rtol=1.0e-6, maxiter=100)
    root = 10.0**root_log
    omega = omega_of_uhat_im(root)
    residual_rel = abs(omega / TARGET_OMEGA - 1.0)
    status = "ok" if residual_rel <= 5.0e-3 else "residual_too_large"
    return RootResult(root, omega, left, right, residual_rel, 1, status)


def curve_validity(root_standard: RootResult, root_full: RootResult, alpha: float, lambda_h: float) -> str:
    if float(lambda_h) <= 0.0:
        return "stability_failed"
    if abs(float(lambda_h)) > 4.0 * math.pi or float(alpha) >= 1.0:
        return "nonperturbative"
    if root_standard.status != "ok":
        return f"standard_{root_standard.status}"
    if root_full.status != "ok":
        return f"full_{root_full.status}"
    return "ok"


def solve_slice_task(args: tuple[float, float, tuple[float, ...], dict[str, Any], SolverConfig]) -> list[dict[str, Any]]:
    M_over_mphi, delta, lambda_h_values, metadata, config = args
    eta = eta3_num(metadata) * (1.0 + float(delta))
    rho, gkappa, alpha = model_coords(M_over_mphi, eta)

    params_zero = build_params(M_over_mphi, gkappa, 0.0)
    solver = SliceTargetSolver(params_zero, config)
    standard_root = bracket_and_root(solver.omega_standard)

    rows: list[dict[str, Any]] = []
    for lambda_h in lambda_h_values:
        params = build_params(M_over_mphi, gkappa, lambda_h)
        u_value = contact_coupling_u_msbar(params)
        uhat_re = float((MASS**2) * u_value.real)
        full_root = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re, uhat_im))
        validity_status = curve_validity(standard_root, full_root, alpha, lambda_h)
        ratio = (
            float(full_root.uhat_im_target) / float(standard_root.uhat_im_target)
            if validity_status == "ok" and np.isfinite(full_root.uhat_im_target) and np.isfinite(standard_root.uhat_im_target)
            and float(standard_root.uhat_im_target) > 0.0
            else math.nan
        )
        rows.append(
            {
                "delta": float(delta),
                "M_over_mphi": float(M_over_mphi),
                "rho": float(rho),
                "gkappa": float(gkappa),
                "alpha": float(alpha),
                "kappa_GeV": float(gkappa * MASS),
                "lambda_h": float(lambda_h),
                "uhat_re": float(uhat_re),
                "uhat_im_standard": float(standard_root.uhat_im_target),
                "uhat_im_full": float(full_root.uhat_im_target),
                "ratio_full_to_standard": float(ratio),
                "root_status_standard": str(standard_root.status),
                "root_status_full": str(full_root.status),
                "validity_status": validity_status,
                "convergence_variation": math.nan,
                "residual_rel_standard": float(standard_root.residual_rel),
                "residual_rel_full": float(full_root.residual_rel),
                "bracket_count_standard": int(standard_root.bracket_count),
                "bracket_count_full": int(full_root.bracket_count),
            }
        )
    return rows


def rmass_grid(n_points: int) -> np.ndarray:
    return np.geomspace(30.0, 300.0, int(n_points))


def solve_one_point(
    M_over_mphi: float,
    delta: float,
    lambda_h: float,
    metadata: dict[str, Any],
    config: SolverConfig,
) -> dict[str, float | str]:
    eta = eta3_num(metadata) * (1.0 + float(delta))
    rho, gkappa, alpha = model_coords(M_over_mphi, eta)
    solver = SliceTargetSolver(build_params(M_over_mphi, gkappa, 0.0), config)
    standard_root = bracket_and_root(solver.omega_standard)
    params = build_params(M_over_mphi, gkappa, lambda_h)
    uhat_re = float((MASS**2) * contact_coupling_u_msbar(params).real)
    full_root = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re, uhat_im))
    ratio = (
        float(full_root.uhat_im_target) / float(standard_root.uhat_im_target)
        if standard_root.status == "ok" and full_root.status == "ok" and float(standard_root.uhat_im_target) > 0.0
        else math.nan
    )
    return {
        "delta": float(delta),
        "M_over_mphi": float(M_over_mphi),
        "lambda_h": float(lambda_h),
        "uhat_im_standard": float(standard_root.uhat_im_target),
        "uhat_im_full": float(full_root.uhat_im_target),
        "ratio_full_to_standard": float(ratio),
        "root_status_standard": str(standard_root.status),
        "root_status_full": str(full_root.status),
    }


def relative_change(value: float, baseline: float) -> float:
    if not (np.isfinite(value) and np.isfinite(baseline)):
        return math.inf
    if baseline == 0.0:
        return abs(value - baseline)
    return abs(value / baseline - 1.0)


def run_refinement_checks(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    config: SolverConfig,
) -> tuple[list[dict[str, Any]], list[str], float]:
    valid_rows = [row for row in rows if row["validity_status"] == "ok" and np.isfinite(float(row["ratio_full_to_standard"]))]
    if not valid_rows:
        return rows, ["No valid rows available for refinement checks.\n"], math.nan

    smallest_target = min(
        (
            row for row in valid_rows
            if math.isclose(float(row["delta"]), 0.0) and math.isclose(float(row["lambda_h"]), 4.0)
        ),
        key=lambda row: float(row["M_over_mphi"]),
    )
    largest_ratio_target = max(valid_rows, key=lambda row: float(row["ratio_full_to_standard"]))

    checks = [
        ("delta0_lambda4_smallest_mass", smallest_target),
        ("largest_ratio", largest_ratio_target),
    ]
    variants = [
        ("double_thermal_x", replace(config, n_x_points=2 * config.n_x_points - 1)),
        ("larger_velocity_nodes", replace(config, n_y_nodes=max(config.n_y_nodes + 4, 12))),
        ("tight_ode", replace(config, rtol=min(config.rtol, 1.0e-7), atol=min(config.atol, 1.0e-13))),
    ]

    lookup = {
        (float(row["delta"]), float(row["lambda_h"]), float(row["M_over_mphi"])): index
        for index, row in enumerate(rows)
    }
    summary_lines = ["Refinement checks\n", "-----------------\n"]
    max_variation = 0.0

    for label, base_row in checks:
        baseline = solve_one_point(
            float(base_row["M_over_mphi"]),
            float(base_row["delta"]),
            float(base_row["lambda_h"]),
            metadata,
            config,
        )
        summary_lines.append(
            f"{label}: delta={float(base_row['delta']):+.2f}, lambda_h={float(base_row['lambda_h']):.0f}, "
            f"M/mphi={float(base_row['M_over_mphi']):.8f}, ratio={float(baseline['ratio_full_to_standard']):.8f}\n"
        )
        point_variation = 0.0
        for variant_label, variant_config in variants:
            varied = solve_one_point(
                float(base_row["M_over_mphi"]),
                float(base_row["delta"]),
                float(base_row["lambda_h"]),
                metadata,
                variant_config,
            )
            delta_standard = relative_change(float(varied["uhat_im_standard"]), float(baseline["uhat_im_standard"]))
            delta_full = relative_change(float(varied["uhat_im_full"]), float(baseline["uhat_im_full"]))
            delta_ratio = relative_change(float(varied["ratio_full_to_standard"]), float(baseline["ratio_full_to_standard"]))
            point_variation = max(point_variation, delta_standard, delta_full, delta_ratio)
            summary_lines.append(
                f"  {variant_label}: delta_std={delta_standard:.8e}, delta_full={delta_full:.8e}, delta_ratio={delta_ratio:.8e}\n"
            )
        max_variation = max(max_variation, point_variation)
        key = (float(base_row["delta"]), float(base_row["lambda_h"]), float(base_row["M_over_mphi"]))
        rows[lookup[key]]["convergence_variation"] = float(point_variation)
        rows[lookup[key]]["validity_status"] = (
            "ok" if point_variation <= 1.0e-2 and rows[lookup[key]]["validity_status"] == "ok" else "convergence_failed"
        )
        summary_lines.append(f"  max_variation={point_variation:.8e}\n")
    summary_lines.append(f"maximum refinement variation = {max_variation:.8e}\n")
    return rows, summary_lines, max_variation


def segment_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray, *, color: str, label: str | None = None) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & mask
    start = None
    used_label = False
    for index, ok in enumerate(finite):
        if ok and start is None:
            start = index
        at_end = index == len(finite) - 1
        if start is not None and ((not ok) or at_end):
            stop = index + 1 if ok and at_end else index
            ax.plot(
                x[start:stop],
                y[start:stop],
                color=color,
                label=(label if not used_label else None),
            )
            used_label = True
            start = None


def plot_results(rows: list[dict[str, Any]], out_base: Path) -> None:
    configure_matplotlib()
    ordered_rows = sorted(rows, key=lambda row: (float(row["delta"]), float(row["lambda_h"]), float(row["M_over_mphi"])))
    deltas = sorted({float(row["delta"]) for row in ordered_rows})
    lambda_values = [1.0, 2.0, 3.0, 4.0]
    palette = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a"]

    valid_ratios = np.asarray(
        [float(row["ratio_full_to_standard"]) for row in ordered_rows if row["validity_status"] == "ok" and np.isfinite(float(row["ratio_full_to_standard"]))],
        dtype=float,
    )
    y_min = float(np.min(valid_ratios))
    y_max = float(np.max(valid_ratios))
    pad = 0.05 * (y_max - y_min if y_max > y_min else max(abs(y_max), 1.0))
    lower = min(y_min - pad, 0.99 if y_min >= 1.0 else y_min - pad)
    upper = y_max + pad

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharex=True, sharey=True, constrained_layout=True)
    title_map = {-0.02: r"$\delta=-0.02$", 0.0: r"$\delta=0$", 0.02: r"$\delta=+0.02$"}

    for panel_index, (ax, delta) in enumerate(zip(axes, deltas)):
        subset = [row for row in ordered_rows if math.isclose(float(row["delta"]), delta)]
        for color, lambda_h in zip(palette, lambda_values):
            curve = [row for row in subset if math.isclose(float(row["lambda_h"]), lambda_h)]
            x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
            y = np.asarray([float(row["ratio_full_to_standard"]) for row in curve], dtype=float)
            mask = np.asarray([row["validity_status"] == "ok" for row in curve], dtype=bool)
            segment_plot(ax, x, y, mask, color=color, label=rf"$\lambda_h={lambda_h:.0f}$")
        ax.axhline(1.0, color="0.55", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_title(title_map[round(delta, 2)])
        ax.set_xlim(30.0, 300.0)
        ax.set_ylim(lower, upper)
        ax.set_xlabel(r"$M/m_\phi$")
        ax.grid(True, which="major", linestyle=":", alpha=0.28)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if panel_index > 0:
            ax.tick_params(labelleft=False)

    axes[0].set_ylabel(r"$\widehat u_{\rm im}^{\rm full}/\widehat u_{\rm im}^{\rm standard}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", ncol=1, frameon=False, bbox_to_anchor=(1.005, 0.5), handlelength=2.3)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), dpi=240, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def summarize(rows: list[dict[str, Any]], metadata: dict[str, Any], config: SolverConfig, refinement_lines: list[str], max_variation: float) -> str:
    valid = [row for row in rows if row["validity_status"] == "ok" and np.isfinite(float(row["ratio_full_to_standard"]))]
    invalid = [row for row in rows if row["validity_status"] != "ok"]
    min_row = min(valid, key=lambda row: float(row["ratio_full_to_standard"]))
    max_row = max(valid, key=lambda row: float(row["ratio_full_to_standard"]))
    lines = [
        "Model uhat_im target-ratio full scan summary\n",
        "===========================================\n\n",
        f"eta3_num = {eta3_num(metadata):.8f}\n",
        f"Grid: {len(sorted({float(row['M_over_mphi']) for row in rows}))} mass-ratio points x 4 lambda_h curves x 3 delta slices = {len(rows)} points\n",
        f"Production Boltzmann settings: x_final={config.x_final:.1e}, n_x={config.n_x_points}, n_y={config.n_y_nodes}, rtol={config.rtol:.1e}, atol={config.atol:.1e}\n",
        f"Valid displayed points = {len(valid)} / {len(rows)}\n",
        f"Invalid or masked points = {len(invalid)}\n",
        f"Minimum ratio = {float(min_row['ratio_full_to_standard']):.8f} at delta={float(min_row['delta']):+.2f}, lambda_h={float(min_row['lambda_h']):.0f}, M/mphi={float(min_row['M_over_mphi']):.8f}\n",
        f"Maximum ratio = {float(max_row['ratio_full_to_standard']):.8f} at delta={float(max_row['delta']):+.2f}, lambda_h={float(max_row['lambda_h']):.0f}, M/mphi={float(max_row['M_over_mphi']):.8f}\n",
    ]
    if invalid:
        counts: dict[str, int] = {}
        for row in invalid:
            counts[str(row["validity_status"])] = counts.get(str(row["validity_status"]), 0) + 1
        lines.append("Validity-status breakdown\n")
        for key in sorted(counts):
            lines.append(f"  {key}: {counts[key]}\n")
    else:
        lines.append("All displayed points pass perturbativity, stability, unique-root, and convergence checks.\n")
    lines.append("\n")
    lines.extend(refinement_lines)
    lines.append(f"CSV output: {OUTPUT_CSV}\n")
    lines.append(f"Figure output: {OUTPUT_FIGURE.with_suffix('.pdf')}\n")
    if np.isfinite(max_variation):
        lines.append(f"Maximum refinement variation recorded = {max_variation:.8e}\n")
    return "".join(lines)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    production = load_simple_yaml(args.production_settings_yaml)
    config = build_solver_config(production, args.sqrt_gstar_table)

    tasks = [
        (float(M_over_mphi), float(delta), DEFAULT_LAMBDA_H_VALUES, metadata, config)
        for M_over_mphi in rmass_grid(args.n_rmass)
        for delta in DEFAULT_DELTAS
    ]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        batches = list(pool.map(solve_slice_task, tasks))
    rows = [row for batch in batches for row in batch]
    rows.sort(key=lambda row: (float(row["delta"]), float(row["lambda_h"]), float(row["M_over_mphi"])))

    rows, refinement_lines, max_variation = run_refinement_checks(rows, metadata, config)
    rows.sort(key=lambda row: (float(row["delta"]), float(row["lambda_h"]), float(row["M_over_mphi"])))

    fieldnames = [
        "delta",
        "M_over_mphi",
        "rho",
        "gkappa",
        "alpha",
        "kappa_GeV",
        "lambda_h",
        "uhat_re",
        "uhat_im_standard",
        "uhat_im_full",
        "ratio_full_to_standard",
        "root_status_standard",
        "root_status_full",
        "validity_status",
        "convergence_variation",
        "residual_rel_standard",
        "residual_rel_full",
        "bracket_count_standard",
        "bracket_count_full",
    ]
    write_csv(OUTPUT_CSV, fieldnames, rows)
    plot_results(rows, OUTPUT_FIGURE)
    summary = summarize(rows, metadata, config, refinement_lines, max_variation)
    OUTPUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_SUMMARY.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

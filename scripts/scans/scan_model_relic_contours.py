#!/usr/bin/env python3
"""Model-parameter pilot for relic-target contour shifts near the third resonance."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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
from scipy.optimize import brentq

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
RESONANCE_DIR = REPO_ROOT / "outputs" / "model_resonance"
CONTOUR_DIR = REPO_ROOT / "outputs" / "model_relic_contours"

TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0
MASS = 1000.0
MU = MASS
LAMBDA_3 = 0.0
DELTA_BAND = 0.02
FULL_GRID_RMASS = 41
FULL_GRID_LAMBDA_H = 33
FULL_GRID_DELTA = 3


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
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run the requested pilot grid.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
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
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def eta3_num(metadata: dict[str, Any]) -> float:
    return float(metadata["alpha_peak"]) / float(metadata["rho"])


def model_coords(Rmass: float, eta: float) -> tuple[float, float, float, float]:
    rho = 1.0 / float(Rmass)
    gkappa = math.sqrt(4.0 * math.pi * rho * eta)
    alpha = gkappa**2 / (4.0 * math.pi)
    return rho, gkappa, alpha, eta


def build_params(Rmass: float, gkappa: float, lambda_h: float, lambda_m: float) -> ModelParams:
    return ModelParams(
        M=MASS,
        mphi=MASS / float(Rmass),
        kappa=float(gkappa) * MASS,
        lambda_h=float(lambda_h),
        lambda_m=float(lambda_m),
        lambda_3=LAMBDA_3,
        mu=MU,
    )


def uhat_re_formula(lambda_h: float, gkappa: float, rho: float) -> float:
    return 3.0 * float(lambda_h) + float(gkappa) ** 2 / (2.0 * (4.0 - float(rho) ** 2))


def resonance_map_rows(metadata: dict[str, Any]) -> list[dict[str, float | str]]:
    eta3 = eta3_num(metadata)
    Rmass_values = np.linspace(30.0, 300.0, 240)
    rows: list[dict[str, float | str]] = []
    for Rmass in Rmass_values:
        for label, eta in (
            ("lower_band", eta3 * (1.0 - DELTA_BAND)),
            ("center", eta3),
            ("upper_band", eta3 * (1.0 + DELTA_BAND)),
        ):
            rho, gkappa, alpha, _ = model_coords(float(Rmass), float(eta))
            rows.append(
                {
                    "curve": label,
                    "Rmass": float(Rmass),
                    "rho": float(rho),
                    "gkappa": float(gkappa),
                    "alpha": float(alpha),
                    "eta": float(eta),
                }
            )
    _, bench_gkappa, _, _ = model_coords(100.0, eta3)
    rows.append(
        {
            "curve": "benchmark",
            "Rmass": 100.0,
            "rho": 0.01,
            "gkappa": float(bench_gkappa),
            "alpha": float(metadata["alpha_peak"]),
            "eta": eta3,
        }
    )
    return rows


def plot_resonance_map(rows: list[dict[str, Any]], out_base: Path) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    center = [row for row in rows if row["curve"] == "center"]
    lower = [row for row in rows if row["curve"] == "lower_band"]
    upper = [row for row in rows if row["curve"] == "upper_band"]
    bench = [row for row in rows if row["curve"] == "benchmark"][0]
    x = np.asarray([float(row["Rmass"]) for row in center], dtype=float)
    y_center = np.asarray([float(row["gkappa"]) for row in center], dtype=float)
    y_lower = np.asarray([float(row["gkappa"]) for row in lower], dtype=float)
    y_upper = np.asarray([float(row["gkappa"]) for row in upper], dtype=float)
    ax.fill_between(x, y_lower, y_upper, color="#fdae61", alpha=0.22, label=r"third-resonance band")
    ax.plot(x, y_center, color="#d95f02", linestyle="-", label=r"numerical third resonance")
    ax.plot(x, y_lower, color="#d95f02", linestyle=":", linewidth=1.0)
    ax.plot(x, y_upper, color="#d95f02", linestyle=":", linewidth=1.0)
    ax.scatter([float(bench["Rmass"])], [float(bench["gkappa"])], color="#1b9e77", s=38, zorder=3, label="benchmark")
    ax.set_xlabel(r"$R_{\rm mass}=M/m_\phi$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    ax.set_xlim(30.0, 300.0)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.8")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=220, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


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

    def omega_full(self, re_u: float, uhat_im: float) -> float:
        key = (float(re_u), float(uhat_im))
        if key not in self._full_cache:
            sigma_tree = 4.0 * float(uhat_im) / (self.params.M**2)
            u_override = complex(float(re_u) / (self.params.M**2), -float(uhat_im) / (self.params.M**2))
            sigma_grid = full_sigma_grids_from_u_values(self.cache, np.array([u_override], dtype=complex), sigma_tree)[0]
            self._full_cache[key] = self._solve(sigma_grid)
        return self._full_cache[key]


def bracket_and_root(omega_of_uhat_im: Callable[[float], float], *, low: float = ROOT_LOW, high: float = ROOT_HIGH) -> RootResult:
    grid = np.logspace(np.log10(low), np.log10(high), 19)
    residuals: list[tuple[float, float]] = []
    for point in grid:
        try:
            residuals.append((float(point), float(omega_of_uhat_im(float(point))) - TARGET_OMEGA))
        except Exception as exc:
            return RootResult(math.nan, math.nan, low, high, math.inf, f"failed_eval: {exc}")

    for (left, f_left), (right, f_right) in zip(residuals[:-1], residuals[1:]):
        if not (np.isfinite(f_left) and np.isfinite(f_right)):
            continue
        if f_left == 0.0:
            omega = omega_of_uhat_im(left)
            return RootResult(left, omega, left, left, abs(omega / TARGET_OMEGA - 1.0), "ok")
        if f_left * f_right > 0.0:
            continue

        def residual(log10_uhat_im: float) -> float:
            return omega_of_uhat_im(10.0 ** log10_uhat_im) - TARGET_OMEGA

        root_log = brentq(residual, np.log10(left), np.log10(right), xtol=1.0e-6, rtol=1.0e-6, maxiter=100)
        root = 10.0 ** root_log
        omega = omega_of_uhat_im(root)
        residual_rel = abs(omega / TARGET_OMEGA - 1.0)
        return RootResult(root, omega, left, right, residual_rel, "ok" if residual_rel <= 5.0e-3 else "residual_too_large")

    return RootResult(math.nan, math.nan, low, high, math.inf, "no_bracket")


def exact_sigma_quadratic_coefficients(Rmass: float, gkappa: float, lambda_h: float) -> tuple[float, float, float]:
    sigma_minus = sigma_ann_v_tree(build_params(Rmass, gkappa, lambda_h, -1.0))
    sigma_zero = sigma_ann_v_tree(build_params(Rmass, gkappa, lambda_h, 0.0))
    sigma_plus = sigma_ann_v_tree(build_params(Rmass, gkappa, lambda_h, 1.0))
    c_coeff = float(sigma_zero)
    a_coeff = 0.5 * float(sigma_plus + sigma_minus) - c_coeff
    b_coeff = 0.5 * float(sigma_plus - sigma_minus)
    return float(a_coeff), float(b_coeff), float(c_coeff)


def solve_lambda_m_branches(Rmass: float, gkappa: float, lambda_h: float, uhat_im_target: float) -> list[float]:
    target_sigma = 4.0 * float(uhat_im_target) / (MASS**2)
    a_coeff, b_coeff, c_coeff = exact_sigma_quadratic_coefficients(Rmass, gkappa, lambda_h)
    discriminant = b_coeff**2 - 4.0 * a_coeff * (c_coeff - target_sigma)
    if discriminant < -1.0e-18:
        return []
    discriminant = max(discriminant, 0.0)
    denom = 2.0 * a_coeff
    if abs(denom) < 1.0e-18:
        return []
    sqrt_disc = math.sqrt(discriminant)
    roots = sorted([(-b_coeff - sqrt_disc) / denom, (-b_coeff + sqrt_disc) / denom])
    unique_roots: list[float] = []
    for root in roots:
        if not unique_roots or not math.isclose(root, unique_roots[-1], rel_tol=0.0, abs_tol=1.0e-14):
            unique_roots.append(float(root))
    return unique_roots


def choose_positive_branch(roots: list[float]) -> tuple[float, int, str]:
    positive = [root for root in roots if root > 0.0 and abs(root) <= 4.0 * math.pi]
    if not positive:
        return math.nan, 0, "no_positive_branch"
    chosen = min(positive)
    status = "ok" if len(positive) == 1 else "multiple_positive_branches"
    return float(chosen), len(positive), status


def pilot_grids() -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    return np.geomspace(30.0, 300.0, 8), np.linspace(-4.0, 4.0, 9), (-0.02, 0.0, 0.02)


def model_validity(lambda_h: float, lambda_m: float, alpha: float) -> tuple[bool, bool, str]:
    stability = float(lambda_h) > 0.0
    perturbative = abs(float(lambda_h)) <= 4.0 * math.pi and abs(float(lambda_m)) <= 4.0 * math.pi and float(alpha) < 1.0
    if not stability:
        return False, perturbative, "stability_failed"
    if not perturbative:
        return stability, False, "nonperturbative"
    return True, True, "ok"


def solve_slice_task(args: tuple[float, float, tuple[float, ...], dict[str, Any], SolverConfig]) -> list[dict[str, Any]]:
    Rmass, delta, lambda_h_values, metadata, config = args
    eta_central = eta3_num(metadata)
    eta = eta_central * (1.0 + float(delta))
    rho, gkappa, alpha, _ = model_coords(Rmass, eta)

    params_zero = build_params(Rmass, gkappa, 0.0, 0.0)
    solver = SliceTargetSolver(params_zero, config)
    standard_root = bracket_and_root(solver.omega_standard)

    rows: list[dict[str, Any]] = []
    for lambda_h in lambda_h_values:
        params_zero_lambda = build_params(Rmass, gkappa, float(lambda_h), 0.0)
        u_value = contact_coupling_u_msbar(params_zero_lambda)
        uhat_re_match = float((MASS**2) * u_value.real)
        uhat_re_formula_value = uhat_re_formula(float(lambda_h), gkappa, rho)
        stability, perturbative, validity_status = model_validity(float(lambda_h), 0.0, alpha)

        base_row = {
            "Rmass": float(Rmass),
            "rho": float(rho),
            "mphi_GeV": float(MASS * rho),
            "gkappa": float(gkappa),
            "alpha": float(alpha),
            "eta": float(eta),
            "delta": float(delta),
            "lambda_h": float(lambda_h),
            "uhat_re_matched": float(uhat_re_match),
            "uhat_re_formula": float(uhat_re_formula_value),
            "uhat_re_formula_diff": float(uhat_re_match - uhat_re_formula_value),
            "standard_root_status": str(standard_root.status),
            "standard_residual_rel": float(standard_root.residual_rel),
            "uhat_im_standard": float(standard_root.uhat_im_target),
            "full_root_status": "skipped_exclusion",
            "full_residual_rel": math.nan,
            "uhat_im_full": math.nan,
            "uhat_im_ratio": math.nan,
            "lambda_m_standard": math.nan,
            "lambda_m_full": math.nan,
            "lambda_m_ratio": math.nan,
            "standard_branch_count": 0,
            "full_branch_count": 0,
            "standard_branch_status": "",
            "full_branch_status": "",
            "stability_ok": stability,
            "perturbative_ok": perturbative,
            "validity_status": validity_status,
        }
        if not stability or not perturbative or str(standard_root.status) != "ok":
            rows.append(base_row)
            continue

        full_root = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re_match, uhat_im))
        standard_roots = solve_lambda_m_branches(Rmass, gkappa, float(lambda_h), float(standard_root.uhat_im_target))
        full_roots = solve_lambda_m_branches(Rmass, gkappa, float(lambda_h), float(full_root.uhat_im_target)) if str(full_root.status) == "ok" else []
        lambda_m_standard, standard_branch_count, standard_branch_status = choose_positive_branch(standard_roots)
        lambda_m_full, full_branch_count, full_branch_status = choose_positive_branch(full_roots)
        uhat_im_ratio = (
            float(full_root.uhat_im_target) / float(standard_root.uhat_im_target)
            if np.isfinite(full_root.uhat_im_target) and np.isfinite(standard_root.uhat_im_target) and standard_root.uhat_im_target > 0.0
            else math.nan
        )
        lambda_m_ratio = (
            abs(lambda_m_full) / abs(lambda_m_standard)
            if np.isfinite(lambda_m_full) and np.isfinite(lambda_m_standard) and lambda_m_standard != 0.0
            else math.nan
        )
        rows.append(
            {
                **base_row,
                "full_root_status": str(full_root.status),
                "full_residual_rel": float(full_root.residual_rel),
                "uhat_im_full": float(full_root.uhat_im_target),
                "uhat_im_ratio": float(uhat_im_ratio),
                "lambda_m_standard": float(lambda_m_standard),
                "lambda_m_full": float(lambda_m_full),
                "lambda_m_ratio": float(lambda_m_ratio),
                "standard_branch_count": int(standard_branch_count),
                "full_branch_count": int(full_branch_count),
                "standard_branch_status": standard_branch_status,
                "full_branch_status": full_branch_status,
            }
        )
    return rows


def plot_pilot_ratio_slices(rows: list[dict[str, Any]], out_base: Path, *, field: str, ylabel: str) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), sharey=True, constrained_layout=True)
    deltas = sorted({float(row["delta"]) for row in rows})
    lambda_h_values = sorted({float(row["lambda_h"]) for row in rows if float(row["lambda_h"]) > 0.0})
    palette = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, len(lambda_h_values)))
    for ax, delta in zip(axes, deltas):
        subset = [row for row in rows if math.isclose(float(row["delta"]), delta)]
        for color, lambda_h in zip(palette, lambda_h_values):
            curve = [row for row in subset if math.isclose(float(row["lambda_h"]), lambda_h)]
            curve.sort(key=lambda row: float(row["Rmass"]))
            x = np.asarray([float(row["Rmass"]) for row in curve], dtype=float)
            y = np.asarray([float(row[field]) for row in curve], dtype=float)
            mask = np.isfinite(y)
            if np.any(mask):
                ax.plot(x[mask], y[mask], color=color, label=rf"$\lambda_h={lambda_h:g}$")
        ax.set_title(rf"$\delta={delta:+.2f}$")
        ax.set_xlabel(r"$R_{\rm mass}=M/m_\phi$")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
    axes[0].set_ylabel(ylabel)
    if len(lambda_h_values) <= 5:
        axes[-1].legend(loc="best", frameon=True, facecolor="white", framealpha=0.88, edgecolor="0.8")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=220, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.pilot:
        raise SystemExit("This workflow is currently pilot-only by design. Run with --pilot.")

    metadata = load_simple_yaml(args.benchmark_yaml)
    production = load_simple_yaml(args.production_settings_yaml)
    config = build_solver_config(production, args.sqrt_gstar_table)

    RESONANCE_DIR.mkdir(parents=True, exist_ok=True)
    CONTOUR_DIR.mkdir(parents=True, exist_ok=True)

    resonance_rows = resonance_map_rows(metadata)
    write_csv(
        RESONANCE_DIR / "resonance_band_Rmass_gkappa.csv",
        ["curve", "Rmass", "rho", "gkappa", "alpha", "eta"],
        resonance_rows,
    )
    plot_resonance_map(resonance_rows, RESONANCE_DIR / "resonance_band_Rmass_gkappa")

    Rmass_values, lambda_h_values, deltas = pilot_grids()
    start = time.perf_counter()
    tasks = [(float(Rmass), float(delta), tuple(float(x) for x in lambda_h_values), metadata, config) for Rmass in Rmass_values for delta in deltas]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        batches = list(pool.map(solve_slice_task, tasks))
    elapsed = time.perf_counter() - start
    rows = [row for batch in batches for row in batch]
    rows.sort(key=lambda row: (float(row["delta"]), float(row["lambda_h"]), float(row["Rmass"])))

    fieldnames = [
        "Rmass",
        "rho",
        "mphi_GeV",
        "gkappa",
        "alpha",
        "eta",
        "delta",
        "lambda_h",
        "uhat_re_matched",
        "uhat_re_formula",
        "uhat_re_formula_diff",
        "uhat_im_standard",
        "uhat_im_full",
        "uhat_im_ratio",
        "lambda_m_standard",
        "lambda_m_full",
        "lambda_m_ratio",
        "standard_root_status",
        "full_root_status",
        "standard_residual_rel",
        "full_residual_rel",
        "standard_branch_count",
        "full_branch_count",
        "standard_branch_status",
        "full_branch_status",
        "stability_ok",
        "perturbative_ok",
        "validity_status",
    ]
    write_csv(CONTOUR_DIR / "model_relic_contours_pilot.csv", fieldnames, rows)
    plot_pilot_ratio_slices(rows, CONTOUR_DIR / "pilot_uhat_im_ratio_vs_Rmass", field="uhat_im_ratio", ylabel=r"$\widehat u_{{\rm im,full}}/\widehat u_{{\rm im,std}}$")
    plot_pilot_ratio_slices(rows, CONTOUR_DIR / "pilot_lambda_m_ratio_vs_Rmass", field="lambda_m_ratio", ylabel=r"$|\lambda_{m,\rm full}|/|\lambda_{m,\rm std}|$")

    allowed = [row for row in rows if bool(row["stability_ok"]) and bool(row["perturbative_ok"])]
    success = [row for row in allowed if str(row["standard_root_status"]) == "ok" and str(row["full_root_status"]) == "ok"]
    multiple = [
        row
        for row in success
        if int(row["standard_branch_count"]) > 1 or int(row["full_branch_count"]) > 1
        or str(row["standard_branch_status"]) == "multiple_positive_branches"
        or str(row["full_branch_status"]) == "multiple_positive_branches"
    ]
    exclusions = [row for row in rows if str(row["validity_status"]) != "ok"]
    uhat_ratio_vals = np.asarray([float(row["uhat_im_ratio"]) for row in success if np.isfinite(float(row["uhat_im_ratio"]))], dtype=float)
    lambda_ratio_vals = np.asarray([float(row["lambda_m_ratio"]) for row in success if np.isfinite(float(row["lambda_m_ratio"]))], dtype=float)
    per_delta = {}
    for delta in deltas:
        subset = [row for row in success if math.isclose(float(row["delta"]), float(delta))]
        vals = np.asarray([float(row["uhat_im_ratio"]) for row in subset if np.isfinite(float(row["uhat_im_ratio"]))], dtype=float)
        per_delta[delta] = vals
    effect_away = any(vals.size > 0 and (float(np.nanmax(vals)) > 1.2 or float(np.nanmin(vals)) < 0.9) for delta, vals in per_delta.items() if not math.isclose(delta, 0.0))
    point_rate = elapsed / max(len(rows), 1)
    full_points_assumed = FULL_GRID_RMASS * FULL_GRID_LAMBDA_H * FULL_GRID_DELTA
    est_runtime_hours = full_points_assumed * point_rate / 3600.0
    summary_lines = [
        "Model relic-contour pilot summary\n",
        "================================\n\n",
        f"eta3_num = alpha_peak/rho = {eta3_num(metadata):.8f}\n",
        f"Pilot grid: {len(Rmass_values)} Rmass points x {len(lambda_h_values)} lambda_h points x {len(deltas)} delta slices = {len(rows)} points\n",
        f"Improved Boltzmann path: x_final={config.x_final:.1e}, n_x={config.n_x_points}, n_y={config.n_y_nodes}, rtol={config.rtol:.1e}, atol={config.atol:.1e}\n",
        f"Pilot runtime = {elapsed/60.0:.2f} min\n\n",
        f"root-success fraction among allowed points = {len(success)}/{len(allowed)} = {len(success)/len(allowed) if allowed else math.nan:.6f}\n",
        f"multiple-root points (positive perturbative branches) = {len(multiple)}\n",
        f"perturbativity/stability exclusions = {len(exclusions)}\n",
        f"minimum uhat_im target ratio = {float(np.nanmin(uhat_ratio_vals)):.8f}\n",
        f"maximum uhat_im target ratio = {float(np.nanmax(uhat_ratio_vals)):.8f}\n",
        f"minimum lambda_m target ratio = {float(np.nanmin(lambda_ratio_vals)):.8f}\n",
        f"maximum lambda_m target ratio = {float(np.nanmax(lambda_ratio_vals)):.8f}\n",
        f"effect remains large away from delta=0 = {effect_away}\n",
        f"estimated runtime for a {FULL_GRID_RMASS}x{FULL_GRID_LAMBDA_H}x{FULL_GRID_DELTA} full grid at the pilot average cost = {est_runtime_hours:.2f} h\n\n",
    ]
    summary_lines.append("Per-delta uhat_im ratio ranges\n")
    summary_lines.append("-----------------------------\n")
    for delta in deltas:
        vals = per_delta[delta]
        if vals.size == 0:
            summary_lines.append(f"delta={delta:+.2f}: no successful allowed points\n")
        else:
            summary_lines.append(f"delta={delta:+.2f}: ratio in [{float(np.nanmin(vals)):.8f}, {float(np.nanmax(vals)):.8f}]\n")
    summary_lines.append("\nRepresentative matching check\n")
    summary_lines.append("-----------------------------\n")
    representative = min(
        success,
        key=lambda row: (
            abs(float(row["Rmass"]) - 100.0),
            abs(float(row["delta"]) - 0.0),
            abs(float(row["lambda_h"]) - 1.0),
        ),
    )
    summary_lines.append(
        f"uhat_re matched - formula = {float(representative['uhat_re_formula_diff']):.8e}\n"
    )
    summary_lines.append("\nStop point\n")
    summary_lines.append("----------\n")
    summary_lines.append("Pilot completed; branch structure checked. Full scan intentionally not run yet.\n")

    summary_path = CONTOUR_DIR / "model_relic_contours_pilot_summary.txt"
    summary_path.write_text("".join(summary_lines), encoding="utf-8")
    print("".join(summary_lines))
    print(f"wrote {RESONANCE_DIR / 'resonance_band_Rmass_gkappa.csv'}")
    print(f"wrote {RESONANCE_DIR / 'resonance_band_Rmass_gkappa.pdf'}")
    print(f"wrote {CONTOUR_DIR / 'model_relic_contours_pilot.csv'}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()

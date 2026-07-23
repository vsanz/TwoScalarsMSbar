#!/usr/bin/env python3
"""Root-find relic-target contours near the third Yukawa resonance."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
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

import numpy as np
from scipy.optimize import brentq

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.parameters import ModelParams
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "relic_contours"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0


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
    parser.add_argument("--pilot", action="store_true", help="Run the pilot root-finding scan.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--production-settings-yaml", type=Path, default=PRODUCTION_SETTINGS_YAML)
    parser.add_argument("--sqrt-gstar-table", type=Path, default=DEFAULT_GSTAR_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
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


def doubled_thermal_config(config: SolverConfig) -> SolverConfig:
    return SolverConfig(
        x_initial=config.x_initial,
        x_final=config.x_final,
        n_x_points=(2 * (config.n_x_points - 1)) + 1,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes,
        rtol=config.rtol,
        atol=config.atol,
        sqrt_gstar_table=config.sqrt_gstar_table,
        use_table_heff_for_yeq=config.use_table_heff_for_yeq,
    )


def tighter_ode_config(config: SolverConfig) -> SolverConfig:
    return SolverConfig(
        x_initial=config.x_initial,
        x_final=config.x_final,
        n_x_points=config.n_x_points,
        y_max=config.y_max,
        n_y_nodes=config.n_y_nodes,
        rtol=config.rtol / 10.0,
        atol=config.atol / 10.0,
        sqrt_gstar_table=config.sqrt_gstar_table,
        use_table_heff_for_yeq=config.use_table_heff_for_yeq,
    )


def larger_velocity_config(config: SolverConfig) -> SolverConfig:
    return SolverConfig(
        x_initial=config.x_initial,
        x_final=config.x_final,
        n_x_points=config.n_x_points,
        y_max=config.y_max,
        n_y_nodes=max(config.n_y_nodes + 4, 12),
        rtol=config.rtol,
        atol=config.atol,
        sqrt_gstar_table=config.sqrt_gstar_table,
        use_table_heff_for_yeq=config.use_table_heff_for_yeq,
    )


def x_grid(config: SolverConfig) -> np.ndarray:
    return np.logspace(np.log10(config.x_initial), np.log10(config.x_final), config.n_x_points)


def build_params(alpha: float, metadata: dict[str, Any]) -> ModelParams:
    mass = float(metadata["M"])
    return ModelParams(
        M=mass,
        mphi=float(metadata["mphi"]),
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.1,
        lambda_m=1.0,
        lambda_3=0.0,
        mu=float(metadata["mu"]),
    )


def alpha_grid(metadata: dict[str, Any], pilot: bool) -> np.ndarray:
    alpha_left = float(metadata["alpha_left"])
    alpha_peak = float(metadata["alpha_peak"])
    alpha_right = float(metadata["alpha_right"])
    if pilot:
        base = np.linspace(alpha_left - 0.0003, alpha_right + 0.0003, 11)
    else:
        coarse = np.linspace(alpha_left - 0.00035, alpha_right + 0.00035, 23)
        left_dense = np.linspace(alpha_left - 0.00005, alpha_left + 0.0002, 9)
        peak_dense = np.linspace(alpha_peak - 0.00035, alpha_peak + 0.00035, 19)
        right_dense = np.linspace(alpha_right - 0.0002, alpha_right + 0.00005, 9)
        post_peak = np.linspace(alpha_peak + 0.0002, alpha_peak + 0.0008, 9)
        base = np.unique(np.concatenate([coarse, left_dense, peak_dense, right_dense, post_peak]))
    return np.unique(np.concatenate([base, np.array([alpha_left, alpha_peak, alpha_right])]))


def coarse_re_u_grid(metadata: dict[str, Any], pilot: bool) -> np.ndarray:
    benchmark = float(metadata["uhat_re"])
    if pilot:
        base = np.linspace(-20.0, 20.0, 21)
    else:
        coarse = np.linspace(-20.0, 20.0, 41)
        around_zero = np.linspace(-2.0, 2.0, 17)
        around_benchmark = np.linspace(benchmark - 2.0, benchmark + 2.0, 17)
        base = np.unique(np.concatenate([coarse, around_zero, around_benchmark]))
    return np.unique(np.concatenate([base, np.array([0.0, benchmark])]))


def refined_re_u_grid(metadata: dict[str, Any], coarse_rows: list[dict[str, Any]]) -> np.ndarray:
    benchmark = float(metadata["uhat_re"])
    coarse = np.asarray([float(row["uhat_re"]) for row in coarse_rows], dtype=float)
    ratio = np.asarray([float(row["ratio_full_to_standard"]) for row in coarse_rows], dtype=float)
    ratio_min_index = int(np.nanargmin(ratio))
    ratio_min_u = float(coarse[ratio_min_index])
    dense_sets = [
        coarse,
        np.linspace(-20.0, 20.0, 81),
        np.linspace(-14.0, -6.0, 33),
        np.linspace(-2.0, 2.0, 33),
        np.linspace(benchmark - 1.5, benchmark + 1.5, 25),
        np.linspace(ratio_min_u - 2.5, ratio_min_u + 2.5, 25),
    ]
    cross = crossing_u(coarse_rows, target=1.0)
    if math.isfinite(cross):
        dense_sets.append(np.linspace(cross - 1.0, cross + 1.0, 21))
    above_two = [float(row["uhat_re"]) for row in coarse_rows if float(row["ratio_full_to_standard"]) > 2.0]
    if above_two:
        first = min(above_two)
        dense_sets.append(np.linspace(first - 2.0, 20.0, 33))
    return np.unique(np.concatenate([np.asarray(arr, dtype=float) for arr in dense_sets]))


class RelicTargetSolver:
    def __init__(self, params: ModelParams, re_u: float, config: SolverConfig) -> None:
        self.params = params
        self.re_u = float(re_u)
        self.config = config
        self.xvals = x_grid(config)
        self.cache = build_long_distance_thermal_cache(
            params,
            self.xvals,
            y_max=config.y_max,
            n_y_nodes=config.n_y_nodes,
        )
        self._standard_cache: dict[float, float] = {}
        self._full_cache: dict[float, float] = {}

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

    def omega_full(self, uhat_im: float) -> float:
        key = float(uhat_im)
        if key not in self._full_cache:
            sigma_tree = 4.0 * key / (self.params.M**2)
            u_override = complex(self.re_u, -key / (self.params.M**2))
            sigma_grid = full_sigma_grids_from_u_values(self.cache, np.array([u_override], dtype=complex), sigma_tree)[0]
            self._full_cache[key] = self._solve(sigma_grid)
        return self._full_cache[key]


def bracket_and_root(
    omega_of_uhat_im: Callable[[float], float],
    *,
    low: float = ROOT_LOW,
    high: float = ROOT_HIGH,
    target: float = TARGET_OMEGA,
) -> RootResult:
    grid = np.logspace(np.log10(low), np.log10(high), 19)
    residuals: list[tuple[float, float]] = []
    for point in grid:
        try:
            residuals.append((float(point), float(omega_of_uhat_im(float(point))) - target))
        except Exception as exc:
            return RootResult(math.nan, math.nan, low, high, math.inf, f"failed_eval: {exc}")

    for (left, f_left), (right, f_right) in zip(residuals[:-1], residuals[1:]):
        if not (np.isfinite(f_left) and np.isfinite(f_right)):
            continue
        if f_left == 0.0:
            omega = omega_of_uhat_im(left)
            return RootResult(left, omega, left, left, abs(omega / target - 1.0), "ok")
        if f_left * f_right > 0.0:
            continue

        def residual(log10_uhat_im: float) -> float:
            return omega_of_uhat_im(10.0 ** log10_uhat_im) - target

        try:
            root_log = brentq(residual, np.log10(left), np.log10(right), xtol=1.0e-6, rtol=1.0e-6, maxiter=100)
        except Exception as exc:
            return RootResult(math.nan, math.nan, left, right, math.inf, f"failed_root: {exc}")
        root = 10.0 ** root_log
        omega = omega_of_uhat_im(root)
        residual_rel = abs(omega / target - 1.0)
        status = "ok" if residual_rel <= 5.0e-3 else "residual_too_large"
        return RootResult(root, omega, left, right, residual_rel, status)

    return RootResult(math.nan, math.nan, low, high, math.inf, "no_bracket")


def alpha_result_dict(alpha: float, metadata: dict[str, Any], standard_root: RootResult, full_root: RootResult, omega_full_at_standard: float, omega_standard_at_full: float) -> dict[str, Any]:
    ratio = (
        float(full_root.uhat_im_target) / float(standard_root.uhat_im_target)
        if np.isfinite(full_root.uhat_im_target) and np.isfinite(standard_root.uhat_im_target) and standard_root.uhat_im_target > 0.0
        else math.nan
    )
    return {
        "alpha": float(alpha),
        "eta": float(alpha) / float(metadata["rho"]),
        "uhat_im_standard_target": float(standard_root.uhat_im_target),
        "uhat_im_full_target": float(full_root.uhat_im_target),
        "ratio_full_to_standard": ratio,
        "omega_full_at_standard_target": float(omega_full_at_standard),
        "omega_standard_at_full_target": float(omega_standard_at_full),
        "status_standard": standard_root.status,
        "status_full": full_root.status,
    }


def re_u_result_dict(uhat_re: float, standard_root: RootResult, full_root: RootResult) -> dict[str, Any]:
    ratio = (
        float(full_root.uhat_im_target) / float(standard_root.uhat_im_target)
        if np.isfinite(full_root.uhat_im_target) and np.isfinite(standard_root.uhat_im_target) and standard_root.uhat_im_target > 0.0
        else math.nan
    )
    return {
        "uhat_re": float(uhat_re),
        "uhat_im_standard_target": float(standard_root.uhat_im_target),
        "uhat_im_full_target": float(full_root.uhat_im_target),
        "ratio_full_to_standard": ratio,
        "status_standard": standard_root.status,
        "status_full": full_root.status,
    }


def solve_alpha_point(alpha: float, metadata: dict[str, Any], config: SolverConfig) -> dict[str, Any]:
    params = build_params(alpha, metadata)
    solver = RelicTargetSolver(params, float(metadata["Re_u"]), config)
    standard_root = bracket_and_root(solver.omega_standard)
    full_root = bracket_and_root(solver.omega_full)
    omega_full_at_standard = solver.omega_full(float(standard_root.uhat_im_target)) if np.isfinite(standard_root.uhat_im_target) else math.nan
    omega_standard_at_full = solver.omega_standard(float(full_root.uhat_im_target)) if np.isfinite(full_root.uhat_im_target) else math.nan
    return alpha_result_dict(alpha, metadata, standard_root, full_root, omega_full_at_standard, omega_standard_at_full)


def solve_alpha_task(args: tuple[float, dict[str, Any], SolverConfig]) -> dict[str, Any]:
    return solve_alpha_point(*args)


def solve_re_u_point(uhat_re: float, metadata: dict[str, Any], config: SolverConfig, standard_root: RootResult | None = None) -> dict[str, Any]:
    alpha_peak = float(metadata["alpha_peak"])
    params = build_params(alpha_peak, metadata)
    re_u = float(uhat_re) / (float(metadata["M"]) ** 2)
    solver = RelicTargetSolver(params, re_u, config)
    baseline = standard_root if standard_root is not None else bracket_and_root(solver.omega_standard)
    full_root = bracket_and_root(solver.omega_full)
    return re_u_result_dict(uhat_re, baseline, full_root)


def solve_re_u_task(args: tuple[float, dict[str, Any], SolverConfig, RootResult]) -> dict[str, Any]:
    uhat_re, metadata, config, standard_root = args
    return solve_re_u_point(uhat_re, metadata, config, standard_root=standard_root)


def crossing_u(rows: list[dict[str, Any]], *, target: float) -> float:
    xs = [float(row["uhat_re"]) for row in rows]
    ys = [float(row["ratio_full_to_standard"]) for row in rows]
    for x1, y1, x2, y2 in zip(xs[:-1], ys[:-1], xs[1:], ys[1:]):
        if not (np.isfinite(y1) and np.isfinite(y2)):
            continue
        if (y1 - target) == 0.0:
            return x1
        if (y1 - target) * (y2 - target) > 0.0:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if slope == 0.0:
            return x1
        return x1 + (target - y1) / slope
    return math.nan


def summarize_bracketing(rows: list[dict[str, Any]], *, label: str, x_field: str) -> str:
    ok_standard = sum(str(row["status_standard"]) == "ok" for row in rows)
    ok_full = sum(str(row["status_full"]) == "ok" for row in rows)
    unavailable = [
        f"{x_field}={float(row[x_field]):.8e}: standard={row['status_standard']}, full={row['status_full']}"
        for row in rows
        if str(row["status_standard"]) != "ok" or str(row["status_full"]) != "ok"
    ]
    lines = [
        f"{label}\n",
        f"  points: {len(rows)}\n",
        f"  standard roots bracketed/solved: {ok_standard}/{len(rows)}\n",
        f"  full roots bracketed/solved: {ok_full}/{len(rows)}\n",
    ]
    for line in unavailable[:10]:
        lines.append(f"  {line}\n")
    return "".join(lines)


def rel_change(new: float, old: float) -> float:
    return abs(new - old) / abs(new) if new != 0.0 and np.isfinite(new) and np.isfinite(old) else math.nan


def validation_row(label: str, uhat_re: float, metadata: dict[str, Any], config: SolverConfig, baseline_standard: RootResult, baseline_full: RootResult, variant_name: str, variant_config: SolverConfig) -> dict[str, Any]:
    row = solve_re_u_point(uhat_re, metadata, variant_config, standard_root=None)
    ratio = float(row["ratio_full_to_standard"])
    base_ratio = float(baseline_full.uhat_im_target / baseline_standard.uhat_im_target)
    return {
        "label": label,
        "uhat_re": float(uhat_re),
        "variant": variant_name,
        "uhat_im_standard": float(row["uhat_im_standard_target"]),
        "uhat_im_full": float(row["uhat_im_full_target"]),
        "ratio": ratio,
        "delta_standard": rel_change(float(row["uhat_im_standard_target"]), float(baseline_standard.uhat_im_target)),
        "delta_full": rel_change(float(row["uhat_im_full_target"]), float(baseline_full.uhat_im_target)),
        "delta_ratio": rel_change(ratio, base_ratio),
        "status_standard": row["status_standard"],
        "status_full": row["status_full"],
        "n_x_points": variant_config.n_x_points,
        "n_y_nodes": variant_config.n_y_nodes,
        "rtol": variant_config.rtol,
        "atol": variant_config.atol,
    }


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    production = load_simple_yaml(args.production_settings_yaml)
    config = build_solver_config(production, args.sqrt_gstar_table)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mode_suffix = "" if args.pilot else "_full"
    alpha_csv = args.output_dir / f"relic_target_vs_alpha{mode_suffix}.csv"
    re_u_csv = args.output_dir / f"relic_target_vs_re_u{mode_suffix}.csv"
    summary_txt = args.output_dir / ("pilot_bracketing_summary.txt" if args.pilot else "relic_target_full_summary.txt")
    validation_csv = args.output_dir / "relic_target_vs_re_u_validation.csv"

    print("Solving alpha contour...", flush=True)
    alpha_values = alpha_grid(metadata, args.pilot)
    alpha_tasks = [(float(alpha), metadata, config) for alpha in alpha_values]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        alpha_rows = list(pool.map(solve_alpha_task, alpha_tasks))
    alpha_rows.sort(key=lambda row: float(row["alpha"]))

    print("Calibrating standard target at alpha_peak...", flush=True)
    alpha_peak_params = build_params(float(metadata["alpha_peak"]), metadata)
    standard_solver = RelicTargetSolver(alpha_peak_params, 0.0, config)
    standard_root_peak = bracket_and_root(standard_solver.omega_standard)

    print("Solving coarse Re_u contour...", flush=True)
    coarse_values = coarse_re_u_grid(metadata, args.pilot)
    coarse_tasks = [(float(uhat_re), metadata, config, standard_root_peak) for uhat_re in coarse_values]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        coarse_rows = list(pool.map(solve_re_u_task, coarse_tasks))
    coarse_rows.sort(key=lambda row: float(row["uhat_re"]))

    if args.pilot:
        re_u_rows = coarse_rows
    else:
        print("Refining Re_u contour adaptively...", flush=True)
        fine_values = refined_re_u_grid(metadata, coarse_rows)
        fine_tasks = [(float(uhat_re), metadata, config, standard_root_peak) for uhat_re in fine_values]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            re_u_rows = list(pool.map(solve_re_u_task, fine_tasks))
        re_u_rows.sort(key=lambda row: float(row["uhat_re"]))

    save_csv(
        alpha_csv,
        [
            "alpha",
            "eta",
            "uhat_im_standard_target",
            "uhat_im_full_target",
            "ratio_full_to_standard",
            "omega_full_at_standard_target",
            "omega_standard_at_full_target",
            "status_standard",
            "status_full",
        ],
        alpha_rows,
    )
    save_csv(
        re_u_csv,
        [
            "uhat_re",
            "uhat_im_standard_target",
            "uhat_im_full_target",
            "ratio_full_to_standard",
            "status_standard",
            "status_full",
        ],
        re_u_rows,
    )

    lines = []
    if args.pilot:
        lines.extend(
            [
                "Pilot relic-target bracketing summary\n",
                "====================================\n\n",
            ]
        )
    else:
        lines.extend(
            [
                "Full relic-target contour summary\n",
                "================================\n\n",
            ]
        )
    lines.append(f"Root bracket range in uhat_im: [{ROOT_LOW:.1e}, {ROOT_HIGH:.1e}]\n")
    lines.append(f"Target relic abundance: Omega h^2 = {TARGET_OMEGA:.3f}\n")
    lines.append(
        f"Production solver settings: x_final={config.x_final:.1e}, n_x={config.n_x_points}, n_y={config.n_y_nodes}, rtol={config.rtol:.1e}, atol={config.atol:.1e}\n\n"
    )
    lines.append(summarize_bracketing(alpha_rows, label="Alpha scan", x_field="alpha"))
    lines.append("\n")
    lines.append(summarize_bracketing(re_u_rows, label="Re_u scan", x_field="uhat_re"))

    if not args.pilot:
        ratios = np.asarray([float(row["ratio_full_to_standard"]) for row in re_u_rows], dtype=float)
        uvals = np.asarray([float(row["uhat_re"]) for row in re_u_rows], dtype=float)
        finite = np.isfinite(ratios)
        min_index = int(np.nanargmin(ratios))
        max_index = int(np.nanargmax(ratios))
        cross = crossing_u(re_u_rows, target=1.0)
        benchmark_row = min(re_u_rows, key=lambda row: abs(float(row["uhat_re"]) - float(metadata["uhat_re"])))
        lines.append("\nMain Re_u result\n")
        lines.append("----------------\n")
        lines.append(f"minimum ratio = {ratios[min_index]:.8f} at uhat_re = {uvals[min_index]:.8f}\n")
        lines.append(f"maximum ratio = {ratios[max_index]:.8f} at uhat_re = {uvals[max_index]:.8f}\n")
        lines.append(f"ratio=1 crossing near uhat_re = {cross:.8f}\n")
        lines.append(
            f"benchmark ratio at uhat_re = {float(metadata['uhat_re']):.8f} is {float(benchmark_row['ratio_full_to_standard']):.8f}\n"
        )

        print("Running validation refinements...", flush=True)
        validation_targets = {
            "minus20": -20.0,
            "ratio_min": float(uvals[min_index]),
            "zero": 0.0,
            "benchmark": float(metadata["uhat_re"]),
            "plus10": 10.0,
            "plus20": 20.0,
        }
        base_rows_by_u = {float(row["uhat_re"]): row for row in re_u_rows}
        validation_rows: list[dict[str, Any]] = []
        max_variation = 0.0
        for label, uhat_re in validation_targets.items():
            base_row = min(re_u_rows, key=lambda row: abs(float(row["uhat_re"]) - uhat_re))
            baseline_standard = RootResult(
                uhat_im_target=float(base_row["uhat_im_standard_target"]),
                omega_at_target=math.nan,
                bracket_low=math.nan,
                bracket_high=math.nan,
                residual_rel=math.nan,
                status=str(base_row["status_standard"]),
            )
            baseline_full = RootResult(
                uhat_im_target=float(base_row["uhat_im_full_target"]),
                omega_at_target=math.nan,
                bracket_low=math.nan,
                bracket_high=math.nan,
                residual_rel=math.nan,
                status=str(base_row["status_full"]),
            )
            for variant_name, variant_config in (
                ("double_thermal_x", doubled_thermal_config(config)),
                ("tight_ode", tighter_ode_config(config)),
                ("larger_velocity_nodes", larger_velocity_config(config)),
            ):
                result = validation_row(label, float(base_row["uhat_re"]), metadata, config, baseline_standard, baseline_full, variant_name, variant_config)
                validation_rows.append(result)
                for key in ("delta_standard", "delta_full", "delta_ratio"):
                    if np.isfinite(float(result[key])):
                        max_variation = max(max_variation, float(result[key]))
        save_csv(
            validation_csv,
            [
                "label",
                "uhat_re",
                "variant",
                "uhat_im_standard",
                "uhat_im_full",
                "ratio",
                "delta_standard",
                "delta_full",
                "delta_ratio",
                "status_standard",
                "status_full",
                "n_x_points",
                "n_y_nodes",
                "rtol",
                "atol",
            ],
            validation_rows,
        )
        failed = [
            row
            for row in re_u_rows
            if str(row["status_standard"]) != "ok" or str(row["status_full"]) != "ok"
        ]
        lines.append(f"failed_or_marginal_roots = {len(failed)}\n")
        lines.append(f"maximum numerical variation under refinement = {max_variation:.8f}\n")
        lines.append(f"validation details written to {validation_csv}\n")

    summary = "".join(lines)
    summary_txt.write_text(summary, encoding="utf-8")

    print(summary)
    print(f"wrote {alpha_csv}")
    print(f"wrote {re_u_csv}")
    print(f"wrote {summary_txt}")
    if not args.pilot:
        print(f"wrote {validation_csv}")


if __name__ == "__main__":
    main()

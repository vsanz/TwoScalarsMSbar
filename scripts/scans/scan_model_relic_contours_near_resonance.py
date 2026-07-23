#!/usr/bin/env python3
"""Near-third-resonance model relic contours in the (kappa, lambda_m) plane."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import permutations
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
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
OUTPUT_DIR = REPO_ROOT / "outputs" / "model_resonance"
PILOT_CSV = OUTPUT_DIR / "relic_contours_lambda_m_kappa_pilot.csv"
FINAL_CSV = OUTPUT_DIR / "relic_contours_lambda_m_kappa.csv"
PILOT_SUMMARY = OUTPUT_DIR / "relic_contours_lambda_m_kappa_pilot_summary.txt"
FINAL_SUMMARY = OUTPUT_DIR / "relic_contours_lambda_m_kappa_summary.txt"

TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0
LAMBDA_M_BOUND = 4.0 * math.pi
MPHI = 10.0
LAMBDA_H = 4.0
LAMBDA_3 = 0.0
MASS_VALUES = (300.0, 500.0, 1000.0, 3000.0)
PILOT_POINTS = 17
FINAL_POINTS = 61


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
    parser.add_argument("--pilot", action="store_true", help="Run the requested 15-21 point pilot first.")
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
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)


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


def eta_markers(metadata: dict[str, Any]) -> dict[str, float]:
    rho_ref = float(metadata["rho"])
    return {
        "eta_left": float(metadata["alpha_left"]) / rho_ref,
        "eta_peak": float(metadata["alpha_peak"]) / rho_ref,
        "eta_right": float(metadata["alpha_right"]) / rho_ref,
    }


def kappa_from_eta(M: float, eta: float) -> float:
    return math.sqrt(4.0 * math.pi * eta * M * MPHI)


def compute_mass_window(M: float, markers: dict[str, float]) -> dict[str, float]:
    k_left = kappa_from_eta(M, float(markers["eta_left"]))
    k_peak = kappa_from_eta(M, float(markers["eta_peak"]))
    k_right = kappa_from_eta(M, float(markers["eta_right"]))
    width = k_right - k_left
    return {
        "M_GeV": float(M),
        "mphi_GeV": MPHI,
        "rho": MPHI / float(M),
        "kappa_left": k_left,
        "kappa_peak": k_peak,
        "kappa_right": k_right,
        "kappa_min": k_left - 0.15 * width,
        "kappa_max": k_right + 0.15 * width,
        "eta_left": float(markers["eta_left"]),
        "eta_peak": float(markers["eta_peak"]),
        "eta_right": float(markers["eta_right"]),
    }


def kappa_grid(window: dict[str, float], n_points: int) -> np.ndarray:
    kmin = float(window["kappa_min"])
    kmax = float(window["kappa_max"])
    kleft = float(window["kappa_left"])
    kpeak = float(window["kappa_peak"])
    kright = float(window["kappa_right"])
    coarse = np.linspace(kmin, kmax, n_points)
    refined_peak = np.linspace(kpeak - 0.25 * (kright - kleft), kpeak + 0.25 * (kright - kleft), max(9, n_points // 2))
    refined_band = np.linspace(kleft, kright, max(11, n_points // 2 + 2))
    return np.unique(np.concatenate([coarse, refined_peak, refined_band, np.array([kleft, kpeak, kright])]))


def build_params(M: float, kappa: float, lambda_h: float, lambda_m: float) -> ModelParams:
    return ModelParams(
        M=float(M),
        mphi=MPHI,
        kappa=float(kappa),
        lambda_h=float(lambda_h),
        lambda_m=float(lambda_m),
        lambda_3=LAMBDA_3,
        mu=float(M),
    )


def eta_from_M_kappa(M: float, kappa: float) -> float:
    rho = MPHI / float(M)
    alpha = float(kappa) ** 2 / (4.0 * math.pi * float(M) ** 2)
    return alpha / rho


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


def exact_sigma_quadratic_coefficients(M: float, kappa: float, lambda_h: float) -> tuple[float, float, float]:
    sigma_minus = sigma_ann_v_tree(build_params(M, kappa, lambda_h, -1.0))
    sigma_zero = sigma_ann_v_tree(build_params(M, kappa, lambda_h, 0.0))
    sigma_plus = sigma_ann_v_tree(build_params(M, kappa, lambda_h, 1.0))
    c_coeff = float(sigma_zero)
    a_coeff = 0.5 * float(sigma_plus + sigma_minus) - c_coeff
    b_coeff = 0.5 * float(sigma_plus - sigma_minus)
    return float(a_coeff), float(b_coeff), float(c_coeff)


def solve_lambda_m_branches(M: float, kappa: float, lambda_h: float, uhat_im_target: float) -> list[float]:
    target_sigma = 4.0 * float(uhat_im_target) / (float(M) ** 2)
    a_coeff, b_coeff, c_coeff = exact_sigma_quadratic_coefficients(M, kappa, lambda_h)
    discriminant = b_coeff**2 - 4.0 * a_coeff * (c_coeff - target_sigma)
    if discriminant < -1.0e-18:
        return []
    discriminant = max(discriminant, 0.0)
    if abs(a_coeff) < 1.0e-18:
        if abs(b_coeff) < 1.0e-18:
            return []
        root = -(c_coeff - target_sigma) / b_coeff
        return [float(root)] if abs(root) <= LAMBDA_M_BOUND else []
    sqrt_disc = math.sqrt(discriminant)
    roots = sorted([(-b_coeff - sqrt_disc) / (2.0 * a_coeff), (-b_coeff + sqrt_disc) / (2.0 * a_coeff)])
    unique: list[float] = []
    for root in roots:
        if abs(root) > LAMBDA_M_BOUND:
            continue
        if not unique or not math.isclose(root, unique[-1], rel_tol=0.0, abs_tol=1.0e-12):
            unique.append(float(root))
    return unique


def solve_kappa_task(args: tuple[float, float, float, float, float, SolverConfig]) -> dict[str, Any]:
    M, kappa, eta_left, eta_peak, eta_right, config = args
    rho = MPHI / float(M)
    eta = eta_from_M_kappa(M, kappa)
    alpha = float(kappa) ** 2 / (4.0 * math.pi * float(M) ** 2)
    params_zero = build_params(M, kappa, 0.0, 0.0)
    solver = SliceTargetSolver(params_zero, config)
    standard_root = bracket_and_root(solver.omega_standard)
    params_full = build_params(M, kappa, LAMBDA_H, 0.0)
    uhat_re = float((float(M) ** 2) * contact_coupling_u_msbar(params_full).real)
    full_root = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re, uhat_im))
    standard_branches = solve_lambda_m_branches(M, kappa, LAMBDA_H, standard_root.uhat_im_target) if standard_root.status == "ok" else []
    full_branches = solve_lambda_m_branches(M, kappa, LAMBDA_H, full_root.uhat_im_target) if full_root.status == "ok" else []
    validity = "ok"
    if LAMBDA_H <= 0.0:
        validity = "stability_failed"
    elif abs(LAMBDA_H) > LAMBDA_M_BOUND or alpha >= 1.0:
        validity = "nonperturbative"
    elif standard_root.status != "ok":
        validity = f"standard_{standard_root.status}"
    elif full_root.status != "ok":
        validity = f"full_{full_root.status}"
    elif not standard_branches:
        validity = "standard_no_lambda_m_root"
    elif not full_branches:
        validity = "full_no_lambda_m_root"
    return {
        "M_GeV": float(M),
        "mphi_GeV": MPHI,
        "rho": rho,
        "kappa_GeV": float(kappa),
        "kappa_over_M": float(kappa / M),
        "alpha": alpha,
        "eta": eta,
        "delta_num": float(eta / eta_peak - 1.0),
        "kappa_left": float(kappa_from_eta(M, eta_left)),
        "kappa_peak": float(kappa_from_eta(M, eta_peak)),
        "kappa_right": float(kappa_from_eta(M, eta_right)),
        "lambda_h": LAMBDA_H,
        "lambda_3": LAMBDA_3,
        "uhat_re": uhat_re,
        "uhat_im_standard": float(standard_root.uhat_im_target),
        "uhat_im_full": float(full_root.uhat_im_target),
        "omega_standard_at_root": float(standard_root.omega_at_target),
        "omega_full_at_root": float(full_root.omega_at_target),
        "root_status_standard": str(standard_root.status),
        "root_status_full": str(full_root.status),
        "residual_rel_standard": float(standard_root.residual_rel),
        "residual_rel_full": float(full_root.residual_rel),
        "root_count_standard": len(standard_branches),
        "root_count_full": len(full_branches),
        "lambda_m_branches_standard": standard_branches,
        "lambda_m_branches_full": full_branches,
        "validity_status": validity,
    }


def track_continuous_branches(entries: list[dict[str, Any]], field: str) -> list[dict[int, float]]:
    branch_maps: list[dict[int, float]] = []
    active: dict[int, float] = {}
    next_branch_id = 0
    for entry in entries:
        roots = sorted(float(value) for value in entry[field])
        current: dict[int, float] = {}
        if not roots:
            branch_maps.append(current)
            active = {}
            continue
        active_ids = list(active)
        best_assignment: tuple[tuple[int, ...], tuple[int, ...], float] | None = None
        for chosen_ids in permutations(active_ids, min(len(active_ids), len(roots))):
            for chosen_roots in permutations(range(len(roots)), min(len(active_ids), len(roots))):
                cost = sum(abs(active[branch_id] - roots[root_index]) for branch_id, root_index in zip(chosen_ids, chosen_roots))
                candidate = (chosen_ids, chosen_roots, cost)
                if best_assignment is None or cost < best_assignment[2]:
                    best_assignment = candidate
        used_roots: set[int] = set()
        if best_assignment is not None:
            chosen_ids, chosen_roots, _ = best_assignment
            for branch_id, root_index in zip(chosen_ids, chosen_roots):
                current[int(branch_id)] = float(roots[root_index])
                used_roots.add(int(root_index))
        for root_index, root in enumerate(roots):
            if root_index in used_roots:
                continue
            current[next_branch_id] = float(root)
            next_branch_id += 1
        branch_maps.append(current)
        active = dict(sorted(current.items(), key=lambda item: item[0]))
    return branch_maps


def combine_branch_rows(base_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    standard_maps = track_continuous_branches(base_entries, "lambda_m_branches_standard")
    full_maps = track_continuous_branches(base_entries, "lambda_m_branches_full")
    rows: list[dict[str, Any]] = []
    for entry, std_map, full_map in zip(base_entries, standard_maps, full_maps):
        branch_ids = sorted(set(std_map) | set(full_map))
        if not branch_ids:
            rows.append(
                {
                    **entry,
                    "branch_standard": "",
                    "branch_full": "",
                    "lambda_m_standard": math.nan,
                    "lambda_m_full": math.nan,
                    "convergence_variation": math.nan,
                }
            )
            continue
        for branch_id in branch_ids:
            lambda_m_standard = std_map.get(branch_id, math.nan)
            lambda_m_full = full_map.get(branch_id, math.nan)
            validity = str(entry["validity_status"])
            if validity == "ok" and not (np.isfinite(lambda_m_standard) and np.isfinite(lambda_m_full)):
                validity = "branch_mismatch"
            rows.append(
                {
                    **entry,
                    "branch_standard": f"b{branch_id}" if branch_id in std_map else "",
                    "branch_full": f"b{branch_id}" if branch_id in full_map else "",
                    "lambda_m_standard": float(lambda_m_standard),
                    "lambda_m_full": float(lambda_m_full),
                    "validity_status": validity,
                    "convergence_variation": math.nan,
                }
            )
    return rows


def relative_change(value: float, baseline: float) -> float:
    if not (np.isfinite(value) and np.isfinite(baseline)):
        return math.inf
    if baseline == 0.0:
        return abs(value - baseline)
    return abs(value / baseline - 1.0)


def solve_single_point(M: float, kappa: float, config: SolverConfig, eta_peak: float) -> dict[str, Any]:
    entry = solve_kappa_task((M, kappa, eta_peak * 0.0, eta_peak, eta_peak * 0.0, config))
    return entry


def apply_refinement(rows: list[dict[str, Any]], config: SolverConfig, markers: dict[str, float]) -> tuple[list[dict[str, Any]], float]:
    valid = [
        row for row in rows
        if row["validity_status"] == "ok"
        and np.isfinite(float(row["lambda_m_standard"]))
        and np.isfinite(float(row["lambda_m_full"]))
    ]
    if not valid:
        return rows, math.nan
    target = max(valid, key=lambda row: abs(float(row["lambda_m_full"]) - float(row["lambda_m_standard"])))
    variants = [
        replace(config, n_x_points=2 * config.n_x_points - 1),
        replace(config, n_y_nodes=max(config.n_y_nodes + 4, 12)),
        replace(config, rtol=min(config.rtol, 1.0e-7), atol=min(config.atol, 1.0e-13)),
    ]
    base = solve_kappa_task((float(target["M_GeV"]), float(target["kappa_GeV"]), markers["eta_left"], markers["eta_peak"], markers["eta_right"], config))
    base_rows = combine_branch_rows([base])
    base_row = next(
        row for row in base_rows
        if row["branch_standard"] == target["branch_standard"] and row["branch_full"] == target["branch_full"]
    )
    max_variation = 0.0
    for variant in variants:
        varied = solve_kappa_task((float(target["M_GeV"]), float(target["kappa_GeV"]), markers["eta_left"], markers["eta_peak"], markers["eta_right"], variant))
        varied_rows = combine_branch_rows([varied])
        match = next(
            row for row in varied_rows
            if row["branch_standard"] == target["branch_standard"] and row["branch_full"] == target["branch_full"]
        )
        point_variation = max(
            relative_change(float(match["lambda_m_standard"]), float(base_row["lambda_m_standard"])),
            relative_change(float(match["lambda_m_full"]), float(base_row["lambda_m_full"])),
        )
        max_variation = max(max_variation, point_variation)
    for row in rows:
        if (
            math.isclose(float(row["M_GeV"]), float(target["M_GeV"]))
            and math.isclose(float(row["kappa_GeV"]), float(target["kappa_GeV"]))
            and row["branch_standard"] == target["branch_standard"]
            and row["branch_full"] == target["branch_full"]
        ):
            row["convergence_variation"] = float(max_variation)
            if max_variation > 1.0e-2 and row["validity_status"] == "ok":
                row["validity_status"] = "convergence_failed"
    return rows, max_variation


def summarize(
    rows: list[dict[str, Any]],
    markers: dict[str, float],
    windows: list[dict[str, float]],
    max_variation: float,
    output_csv: Path,
) -> str:
    valid = [
        row for row in rows
        if row["validity_status"] == "ok"
        and np.isfinite(float(row["lambda_m_standard"]))
        and np.isfinite(float(row["lambda_m_full"]))
    ]
    success = [row for row in rows if str(row["root_status_standard"]) == "ok" and str(row["root_status_full"]) == "ok"]
    multi = [row for row in rows if int(row["root_count_standard"]) > 1 or int(row["root_count_full"]) > 1]
    max_sep_row = max(valid, key=lambda row: abs(float(row["lambda_m_full"]) - float(row["lambda_m_standard"]))) if valid else None
    lines = [
        "Near-third-resonance lambda_m-kappa contour summary\n",
        "==================================================\n\n",
        f"numerical eta3_num used = {markers['eta_peak']:.12f}\n",
        f"eta_left = {markers['eta_left']:.12f}\n",
        f"eta_peak = {markers['eta_peak']:.12f}\n",
        f"eta_right = {markers['eta_right']:.12f}\n\n",
        "Resonance windows by mass\n",
        "-------------------------\n",
    ]
    for window in windows:
        lines.append(
            f"M={float(window['M_GeV']):.0f} GeV: kappa_left={float(window['kappa_left']):.8f}, "
            f"kappa_peak={float(window['kappa_peak']):.8f}, kappa_right={float(window['kappa_right']):.8f}\n"
        )
    lines.append("\n")
    lines.append(f"root-success fraction = {len(success)}/{len(rows)} = {len(success)/len(rows) if rows else math.nan:.6f}\n")
    lines.append(f"number of multiple-root points = {len(multi)}\n")
    if max_sep_row is not None:
        lines.append(
            f"maximum separation |lambda_m_full-lambda_m_standard| = "
            f"{abs(float(max_sep_row['lambda_m_full']) - float(max_sep_row['lambda_m_standard'])):.8f} "
            f"at M={float(max_sep_row['M_GeV']):.0f} GeV, kappa={float(max_sep_row['kappa_GeV']):.8f}, "
            f"branch={max_sep_row['branch_standard'] or max_sep_row['branch_full']}\n"
        )
    lines.append(f"maximum numerical refinement variation = {max_variation:.8e}\n")
    lines.append(f"output CSV = {output_csv}\n")
    return "".join(lines)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    production = load_simple_yaml(args.production_settings_yaml)
    config = build_solver_config(production, args.sqrt_gstar_table)
    markers = eta_markers(metadata)
    windows = [compute_mass_window(M, markers) for M in MASS_VALUES]
    n_points = PILOT_POINTS if args.pilot else FINAL_POINTS
    tasks = []
    for window in windows:
        for kappa in kappa_grid(window, n_points):
            tasks.append(
                (
                    float(window["M_GeV"]),
                    float(kappa),
                    markers["eta_left"],
                    markers["eta_peak"],
                    markers["eta_right"],
                    config,
                )
            )
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        base_entries = list(pool.map(solve_kappa_task, tasks))
    base_entries.sort(key=lambda row: (float(row["M_GeV"]), float(row["kappa_GeV"])))

    rows: list[dict[str, Any]] = []
    for M in MASS_VALUES:
        mass_entries = [entry for entry in base_entries if math.isclose(float(entry["M_GeV"]), float(M))]
        rows.extend(combine_branch_rows(mass_entries))
    rows.sort(key=lambda row: (float(row["M_GeV"]), float(row["kappa_GeV"]), str(row["branch_standard"]), str(row["branch_full"])))
    rows, max_variation = apply_refinement(rows, config, markers)

    fieldnames = [
        "M_GeV",
        "mphi_GeV",
        "rho",
        "kappa_GeV",
        "kappa_over_M",
        "eta",
        "delta_num",
        "lambda_h",
        "lambda_3",
        "lambda_m_standard",
        "lambda_m_full",
        "omega_standard_at_root",
        "omega_full_at_root",
        "branch_standard",
        "branch_full",
        "root_count_standard",
        "root_count_full",
        "validity_status",
        "convergence_variation",
        "root_status_standard",
        "root_status_full",
        "residual_rel_standard",
        "residual_rel_full",
        "kappa_left",
        "kappa_peak",
        "kappa_right",
        "alpha",
        "uhat_re",
        "uhat_im_standard",
        "uhat_im_full",
    ]
    output_csv = PILOT_CSV if args.pilot else FINAL_CSV
    output_summary = PILOT_SUMMARY if args.pilot else FINAL_SUMMARY
    write_csv(output_csv, fieldnames, rows)
    summary = summarize(rows, markers, windows, max_variation, output_csv)
    output_summary.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

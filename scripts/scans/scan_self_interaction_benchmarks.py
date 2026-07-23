#!/usr/bin/env python3
"""Targeted relic-viable self-interaction benchmark scan near the third resonance."""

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
from scipy.optimize import brentq

from simp.boltzmann import solve_boltzmann_from_sigma_grid
from simp.contact_elastic import (
    elastic_unitarity_bound_identical,
    s_matrix_contact_resummed,
    sigma_elastic_swave_identical_from_smatrix,
    sigma_over_mass_cm2_per_g,
)
from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
OUTPUT_DIR = REPO_ROOT / "outputs" / "self_interactions"
FIG_DIR = REPO_ROOT / "figures"
SCAN_CSV = OUTPUT_DIR / "self_interaction_benchmark_scan.csv"
RANK_DWARF = OUTPUT_DIR / "self_interaction_ranked_dwarf.txt"
RANK_SIDM = OUTPUT_DIR / "self_interaction_ranked_sidm.txt"
RANK_CONTACT = OUTPUT_DIR / "self_interaction_ranked_contact_effect.txt"
SUMMARY_TXT = OUTPUT_DIR / "self_interaction_benchmark_summary.txt"
ABS_FIG_BASE = FIG_DIR / "self_interaction_scan_dwarf_absolute"
RATIO_FIG_BASE = FIG_DIR / "self_interaction_scan_dwarf_ratio"

TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0
MASS = 1000.0
MU = MASS
LAMBDA_3 = 0.0
LAMBDA_BOUND = 4.0 * math.pi
RMASS_VALUES = (30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0)
DELTA_VALUES = (-0.02, 0.0, 0.02)
LAMBDA_H_VALUES = (1.0, 2.0, 3.0, 4.0)
VELOCITIES = (1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2)
DWARF_VELOCITIES = {1.0e-5, 3.0e-5, 1.0e-4}
RATIO_FLOOR = 1.0e-6
TOP_N = 10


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
    residual_rel: float
    bracket_count: int
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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


def eta3_num(metadata: dict[str, Any]) -> float:
    return float(metadata["alpha_peak"]) / float(metadata["rho"])


def model_coords(M_over_mphi: float, eta: float) -> tuple[float, float, float, float]:
    rho = 1.0 / float(M_over_mphi)
    alpha = float(eta) * rho
    gkappa = math.sqrt(4.0 * math.pi * alpha)
    return rho, alpha, gkappa, MASS * rho


def build_params(M_over_mphi: float, gkappa: float, lambda_h: float, lambda_m: float) -> ModelParams:
    return ModelParams(
        M=MASS,
        mphi=MASS / float(M_over_mphi),
        kappa=MASS * float(gkappa),
        lambda_h=float(lambda_h),
        lambda_m=float(lambda_m),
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

    def omega_full(self, uhat_re: float, uhat_im: float) -> float:
        key = (float(uhat_re), float(uhat_im))
        if key not in self._full_cache:
            sigma_tree = 4.0 * float(uhat_im) / (self.params.M**2)
            u_override = complex(float(uhat_re) / (self.params.M**2), -float(uhat_im) / (self.params.M**2))
            sigma_grid = full_sigma_grids_from_u_values(self.cache, np.array([u_override], dtype=complex), sigma_tree)[0]
            self._full_cache[key] = self._solve(sigma_grid)
        return self._full_cache[key]


def bracket_and_root(omega_of_uhat_im: Callable[[float], float]) -> RootResult:
    grid = np.logspace(np.log10(ROOT_LOW), np.log10(ROOT_HIGH), 33)
    residuals: list[tuple[float, float]] = []
    try:
        for point in grid:
            residuals.append((float(point), float(omega_of_uhat_im(float(point))) - TARGET_OMEGA))
    except Exception as exc:
        return RootResult(math.nan, math.nan, math.inf, 0, f"failed_eval: {exc}")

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
        return RootResult(math.nan, math.nan, math.inf, 0, "no_bracket")
    if bracket_count > 1:
        return RootResult(math.nan, math.nan, math.inf, bracket_count, "multiple_brackets")

    left, right, f_left, _ = sign_change_pairs[0]
    if left == right and f_left == 0.0:
        omega = omega_of_uhat_im(left)
        return RootResult(left, omega, abs(omega / TARGET_OMEGA - 1.0), 1, "ok")

    def residual(log10_uhat_im: float) -> float:
        return omega_of_uhat_im(10.0**log10_uhat_im) - TARGET_OMEGA

    root_log = brentq(residual, np.log10(left), np.log10(right), xtol=1.0e-6, rtol=1.0e-6, maxiter=100)
    root = 10.0**root_log
    omega = omega_of_uhat_im(root)
    residual_rel = abs(omega / TARGET_OMEGA - 1.0)
    return RootResult(root, omega, residual_rel, 1, "ok" if residual_rel <= 5.0e-3 else "residual_too_large")


def exact_sigma_quadratic_coefficients(M_over_mphi: float, gkappa: float, lambda_h: float) -> tuple[float, float, float]:
    sigma_minus = sigma_ann_v_tree(build_params(M_over_mphi, gkappa, lambda_h, -1.0))
    sigma_zero = sigma_ann_v_tree(build_params(M_over_mphi, gkappa, lambda_h, 0.0))
    sigma_plus = sigma_ann_v_tree(build_params(M_over_mphi, gkappa, lambda_h, 1.0))
    c_coeff = float(sigma_zero)
    a_coeff = 0.5 * float(sigma_plus + sigma_minus) - c_coeff
    b_coeff = 0.5 * float(sigma_plus - sigma_minus)
    return float(a_coeff), float(b_coeff), float(c_coeff)


def solve_lambda_m_branches(M_over_mphi: float, gkappa: float, lambda_h: float, uhat_im_target: float) -> list[float]:
    target_sigma = 4.0 * float(uhat_im_target) / (MASS**2)
    a_coeff, b_coeff, c_coeff = exact_sigma_quadratic_coefficients(M_over_mphi, gkappa, lambda_h)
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
    positive = [root for root in roots if root > 0.0 and abs(root) <= LAMBDA_BOUND]
    if not positive:
        return math.nan, 0, "no_positive_branch"
    chosen = min(positive)
    status = "ok" if len(positive) == 1 else "multiple_positive_branches"
    return float(chosen), len(positive), status


def perturbativity_status(lambda_h: float, lambda_m: float, alpha: float) -> str:
    return "ok" if abs(lambda_h) <= LAMBDA_BOUND and abs(lambda_m) <= LAMBDA_BOUND and alpha < 1.0 else "failed"


def stability_status(lambda_h: float) -> str:
    return "ok" if lambda_h > 0.0 else "failed"


def benchmark_validity(root_full: RootResult, alpha: float, lambda_h: float, lambda_m_full: float) -> str:
    if stability_status(lambda_h) != "ok":
        return "stability_failed"
    if perturbativity_status(lambda_h, lambda_m_full, alpha) != "ok":
        return "nonperturbative"
    if root_full.status != "ok":
        return f"full_{root_full.status}"
    return "ok"


def evaluate_elastic_point(params: ModelParams, v: float) -> dict[str, float | str]:
    u_full = contact_coupling_u_msbar(params)
    u_ref = complex(0.0, u_full.imag)
    matrices_full = s_matrix_contact_resummed(params, v, u_override=u_full)
    matrices_ref = s_matrix_contact_resummed(params, v, u_override=u_ref)
    sigma_full = sigma_elastic_swave_identical_from_smatrix(matrices_full.S0_full, params, v)
    sigma_ref = sigma_elastic_swave_identical_from_smatrix(matrices_ref.S0_full, params, v)
    unitarity = elastic_unitarity_bound_identical(params, v)
    sigma_full_cm2g = sigma_over_mass_cm2_per_g(sigma_full, params.M)
    sigma_ref_cm2g = sigma_over_mass_cm2_per_g(sigma_ref, params.M)
    ratio = sigma_full / sigma_ref if sigma_ref > 0.0 else math.nan
    u_fraction = sigma_full / unitarity if unitarity > 0.0 else math.nan
    return {
        "sigma_el_full_GeV_minus2": float(sigma_full),
        "sigma_el_Reu0_GeV_minus2": float(sigma_ref),
        "sigma_el_full_over_M_cm2_per_g": float(sigma_full_cm2g),
        "sigma_el_Reu0_over_M_cm2_per_g": float(sigma_ref_cm2g),
        "ratio_full_to_Reu0": float(ratio),
        "elastic_unitarity_bound": float(unitarity),
        "elastic_unitarity_fraction": float(u_fraction),
        "validity_status": "ok" if sigma_full <= unitarity * (1.0 + 1.0e-12) else "elastic_unitarity_failed",
    }


def solve_slice_task(args: tuple[float, float, dict[str, Any], SolverConfig]) -> list[dict[str, Any]]:
    M_over_mphi, delta, metadata, config = args
    eta = eta3_num(metadata) * (1.0 + float(delta))
    rho, alpha, gkappa, mphi = model_coords(M_over_mphi, eta)
    solver = SliceTargetSolver(build_params(M_over_mphi, gkappa, 0.0, 0.0), config)
    rows: list[dict[str, Any]] = []

    for lambda_h in LAMBDA_H_VALUES:
        params_zero_lambda = build_params(M_over_mphi, gkappa, lambda_h, 0.0)
        uhat_re = float((MASS**2) * contact_coupling_u_msbar(params_zero_lambda).real)
        root_full = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re, uhat_im))
        lambda_m_roots = solve_lambda_m_branches(M_over_mphi, gkappa, lambda_h, root_full.uhat_im_target) if root_full.status == "ok" else []
        lambda_m_full, branch_count, branch_status = choose_positive_branch(lambda_m_roots)
        branch_id = "positive_min" if np.isfinite(lambda_m_full) else ""
        point_validity = benchmark_validity(root_full, alpha, lambda_h, lambda_m_full if np.isfinite(lambda_m_full) else 0.0)
        perturbative = perturbativity_status(lambda_h, lambda_m_full if np.isfinite(lambda_m_full) else 0.0, alpha)
        stability = stability_status(lambda_h)
        base = {
            "M_GeV": MASS,
            "mphi_GeV": float(mphi),
            "M_over_mphi": float(M_over_mphi),
            "delta": float(delta),
            "eta": float(eta),
            "alpha": float(alpha),
            "kappa_GeV": float(gkappa * MASS),
            "lambda_h": float(lambda_h),
            "lambda_m_full_target": float(lambda_m_full),
            "uhat_re": float(uhat_re),
            "uhat_im": float(root_full.uhat_im_target),
            "relic_residual": float(root_full.residual_rel),
            "branch_id": branch_id,
            "branch_count": int(branch_count),
            "branch_status": branch_status,
            "root_status_full": str(root_full.status),
            "perturbativity_status": perturbative,
            "stability_status": stability,
            "convergence_variation": math.nan,
            "validity_status": point_validity,
        }
        for v in VELOCITIES:
            row = {
                **base,
                "v": float(v),
                "v_rel": float(2.0 * v),
                "Mv_over_mphi": float(M_over_mphi * v),
            }
            if point_validity == "ok":
                params = build_params(M_over_mphi, gkappa, lambda_h, lambda_m_full)
                try:
                    elastic = evaluate_elastic_point(params, float(v))
                    validity = elastic["validity_status"]
                    row.update(elastic)
                    row["validity_status"] = str(validity)
                except Exception as exc:
                    row.update(
                        {
                            "sigma_el_full_GeV_minus2": math.nan,
                            "sigma_el_Reu0_GeV_minus2": math.nan,
                            "sigma_el_full_over_M_cm2_per_g": math.nan,
                            "sigma_el_Reu0_over_M_cm2_per_g": math.nan,
                            "ratio_full_to_Reu0": math.nan,
                            "elastic_unitarity_bound": math.nan,
                            "elastic_unitarity_fraction": math.nan,
                            "validity_status": f"elastic_failed: {exc}",
                        }
                    )
            else:
                row.update(
                    {
                        "sigma_el_full_GeV_minus2": math.nan,
                        "sigma_el_Reu0_GeV_minus2": math.nan,
                        "sigma_el_full_over_M_cm2_per_g": math.nan,
                        "sigma_el_Reu0_over_M_cm2_per_g": math.nan,
                        "ratio_full_to_Reu0": math.nan,
                        "elastic_unitarity_bound": math.nan,
                        "elastic_unitarity_fraction": math.nan,
                    }
                )
            rows.append(row)
    return rows


def benchmark_key(row: dict[str, Any]) -> tuple[float, float, float]:
    return (float(row["M_over_mphi"]), float(row["delta"]), float(row["lambda_h"]))


def select_candidate_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    valid = [row for row in rows if row["validity_status"] == "ok"]
    dwarf = [row for row in valid if float(row["v"]) in DWARF_VELOCITIES]
    contact = [row for row in valid if float(row["sigma_el_Reu0_over_M_cm2_per_g"]) >= RATIO_FLOOR and np.isfinite(float(row["ratio_full_to_Reu0"]))]
    candidates: dict[str, dict[str, Any]] = {}
    if dwarf:
        candidates["largest_sigma"] = max(dwarf, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"]))
        candidates["closest_sidm"] = min(
            dwarf,
            key=lambda row: abs(math.log10(max(float(row["sigma_el_full_over_M_cm2_per_g"]), 1.0e-300) / 0.1)),
        )
    if contact:
        candidates["largest_contact"] = max(contact, key=lambda row: float(row["ratio_full_to_Reu0"]))
    if valid:
        candidates["largest_unitarity"] = max(valid, key=lambda row: float(row["elastic_unitarity_fraction"]))
    return candidates


def recompute_single_benchmark(
    M_over_mphi: float,
    delta: float,
    lambda_h: float,
    v: float,
    metadata: dict[str, Any],
    config: SolverConfig,
    elastic_kwargs: dict[str, Any],
) -> dict[str, Any]:
    eta = eta3_num(metadata) * (1.0 + float(delta))
    rho, alpha, gkappa, mphi = model_coords(M_over_mphi, eta)
    solver = SliceTargetSolver(build_params(M_over_mphi, gkappa, 0.0, 0.0), config)
    params_zero_lambda = build_params(M_over_mphi, gkappa, lambda_h, 0.0)
    uhat_re = float((MASS**2) * contact_coupling_u_msbar(params_zero_lambda).real)
    root_full = bracket_and_root(lambda uhat_im: solver.omega_full(uhat_re, uhat_im))
    lambda_m_roots = solve_lambda_m_branches(M_over_mphi, gkappa, lambda_h, root_full.uhat_im_target) if root_full.status == "ok" else []
    lambda_m_full, branch_count, branch_status = choose_positive_branch(lambda_m_roots)
    validity = benchmark_validity(root_full, alpha, lambda_h, lambda_m_full if np.isfinite(lambda_m_full) else 0.0)
    result = {
        "lambda_m_full_target": float(lambda_m_full),
        "uhat_im": float(root_full.uhat_im_target),
        "relic_residual": float(root_full.residual_rel),
        "branch_count": int(branch_count),
        "branch_status": branch_status,
        "validity_status": validity,
    }
    if validity != "ok":
        return result
    params = build_params(M_over_mphi, gkappa, lambda_h, lambda_m_full)
    u_full = contact_coupling_u_msbar(params)
    u_ref = complex(0.0, u_full.imag)
    matrices_full = s_matrix_contact_resummed(params, v, u_override=u_full, **elastic_kwargs)
    matrices_ref = s_matrix_contact_resummed(params, v, u_override=u_ref, **elastic_kwargs)
    sigma_full = sigma_elastic_swave_identical_from_smatrix(matrices_full.S0_full, params, v)
    sigma_ref = sigma_elastic_swave_identical_from_smatrix(matrices_ref.S0_full, params, v)
    unitarity = elastic_unitarity_bound_identical(params, v)
    result.update(
        {
            "sigma_el_full_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(sigma_full, params.M),
            "sigma_el_Reu0_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(sigma_ref, params.M),
            "ratio_full_to_Reu0": sigma_full / sigma_ref if sigma_ref > 0.0 else math.nan,
            "elastic_unitarity_fraction": sigma_full / unitarity if unitarity > 0.0 else math.nan,
        }
    )
    return result


def relative_change(value: float, baseline: float) -> float:
    if not (np.isfinite(value) and np.isfinite(baseline)):
        return math.inf
    if baseline == 0.0:
        return abs(value - baseline)
    return abs(value / baseline - 1.0)


def apply_refinement(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    config: SolverConfig,
    candidates: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], float, dict[str, float]]:
    if not candidates:
        return rows, math.nan, {}
    variations_by_key: dict[tuple[float, float, float], float] = {}
    report: dict[str, float] = {}
    config_variants = [
        (
            "tight_relic",
            replace(
                config,
                n_x_points=2 * config.n_x_points - 1,
                n_y_nodes=max(12, config.n_y_nodes + 4),
                rtol=min(config.rtol, 1.0e-7),
                atol=min(config.atol, 1.0e-13),
            ),
        ),
    ]
    elastic_variants = [
        {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11},
    ]
    max_variation = 0.0
    for label, candidate in candidates.items():
        key = benchmark_key(candidate)
        baseline_sigma = float(candidate["sigma_el_full_over_M_cm2_per_g"])
        baseline_ratio = float(candidate["ratio_full_to_Reu0"])
        local_max = 0.0
        for _, cfg in config_variants:
            refined = recompute_single_benchmark(
                float(candidate["M_over_mphi"]),
                float(candidate["delta"]),
                float(candidate["lambda_h"]),
                float(candidate["v"]),
                metadata,
                cfg,
                {},
            )
            local_max = max(
                local_max,
                relative_change(float(refined.get("sigma_el_full_over_M_cm2_per_g", math.nan)), baseline_sigma),
                relative_change(float(refined.get("ratio_full_to_Reu0", math.nan)), baseline_ratio),
            )
        for kwargs in elastic_variants:
            refined = recompute_single_benchmark(
                float(candidate["M_over_mphi"]),
                float(candidate["delta"]),
                float(candidate["lambda_h"]),
                float(candidate["v"]),
                metadata,
                config,
                kwargs,
            )
            local_max = max(
                local_max,
                relative_change(float(refined.get("sigma_el_full_over_M_cm2_per_g", math.nan)), baseline_sigma),
                relative_change(float(refined.get("ratio_full_to_Reu0", math.nan)), baseline_ratio),
            )
        params = build_params(
            float(candidate["M_over_mphi"]),
            math.sqrt(4.0 * math.pi * float(candidate["alpha"])),
            float(candidate["lambda_h"]),
            float(candidate["lambda_m_full_target"]),
        )
        for local_v in (0.9 * float(candidate["v"]), 0.95 * float(candidate["v"]), 1.05 * float(candidate["v"]), 1.1 * float(candidate["v"])):
            if local_v <= 0.0:
                continue
            try:
                evaluate_elastic_point(params, local_v)
            except Exception:
                continue
        max_variation = max(max_variation, local_max)
        variations_by_key[key] = max(local_max, variations_by_key.get(key, 0.0))
        report[label] = local_max
    for row in rows:
        key = benchmark_key(row)
        if key in variations_by_key:
            row["convergence_variation"] = float(variations_by_key[key])
            if row["validity_status"] == "ok" and float(variations_by_key[key]) > 1.0e-2:
                row["validity_status"] = "refinement_failed"
    return rows, max_variation, report


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def format_ranked_entries(title: str, rows: list[dict[str, Any]]) -> str:
    lines = [title + "\n", "=" * len(title) + "\n\n"]
    if not rows:
        lines.append("No qualifying points.\n")
        return "".join(lines)
    for idx, row in enumerate(rows, start=1):
        lines.extend(
            [
                f"{idx}. M/m_phi={float(row['M_over_mphi']):.6g}, M={float(row['M_GeV']):.6g} GeV, m_phi={float(row['mphi_GeV']):.6g} GeV, "
                f"delta={float(row['delta']):+.3f}, lambda_h={float(row['lambda_h']):.6g}, kappa={float(row['kappa_GeV']):.8g} GeV\n",
                f"   lambda_m_full_target={float(row['lambda_m_full_target']):.8g}, uhat_re={float(row['uhat_re']):.8g}, "
                f"uhat_im={float(row['uhat_im']):.8g}, branch={row['branch_id']}, residual={float(row['relic_residual']):.3e}\n",
                f"   v={float(row['v']):.3e}, sigma_full/M={float(row['sigma_el_full_over_M_cm2_per_g']):.8e} cm^2/g, "
                f"sigma_Reu0/M={float(row['sigma_el_Reu0_over_M_cm2_per_g']):.8e} cm^2/g, R_el={float(row['ratio_full_to_Reu0']):.8e}\n",
                f"   U_el={float(row['elastic_unitarity_fraction']):.8e}, z=Mv/m_phi={float(row['Mv_over_mphi']):.8e}, "
                f"conv_var={float(row['convergence_variation']) if np.isfinite(float(row['convergence_variation'])) else math.nan:.3e}\n\n",
            ]
        )
    return "".join(lines)


def create_rankings(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    valid = [row for row in rows if row["validity_status"] == "ok"]
    dwarf = [row for row in valid if float(row["v"]) in DWARF_VELOCITIES]
    table_a = sorted(dwarf, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"]), reverse=True)[:TOP_N]
    table_b = sorted(
        dwarf,
        key=lambda row: abs(math.log10(max(float(row["sigma_el_full_over_M_cm2_per_g"]), 1.0e-300) / 0.1)),
    )[:TOP_N]
    table_c = sorted(
        [row for row in valid if float(row["sigma_el_Reu0_over_M_cm2_per_g"]) >= RATIO_FLOOR and np.isfinite(float(row["ratio_full_to_Reu0"]))],
        key=lambda row: float(row["ratio_full_to_Reu0"]),
        reverse=True,
    )[:TOP_N]
    return table_a, table_b, table_c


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
            "lines.linewidth": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_heatmaps(rows: list[dict[str, Any]]) -> tuple[int, int]:
    configure_matplotlib()
    v_target = 1.0e-4
    subset = [row for row in rows if math.isclose(float(row["v"]), v_target) and row["validity_status"] == "ok"]
    rmass_values = sorted({float(row["M_over_mphi"]) for row in subset})
    lambda_h_values = sorted({float(row["lambda_h"]) for row in subset})
    masked_ratio = 0
    invalid_cells = 0

    def build_matrix(field: str, *, mask_ratio_floor: bool = False) -> list[np.ndarray]:
        nonlocal masked_ratio, invalid_cells
        mats: list[np.ndarray] = []
        for delta in DELTA_VALUES:
            mat = np.full((len(lambda_h_values), len(rmass_values)), np.nan, dtype=float)
            for i, lambda_h in enumerate(lambda_h_values):
                for j, rmass in enumerate(rmass_values):
                    match = next(
                        (
                            row
                            for row in subset
                            if math.isclose(float(row["delta"]), float(delta))
                            and math.isclose(float(row["lambda_h"]), lambda_h)
                            and math.isclose(float(row["M_over_mphi"]), rmass)
                        ),
                        None,
                    )
                    if match is None:
                        invalid_cells += 1
                        continue
                    if mask_ratio_floor and float(match["sigma_el_Reu0_over_M_cm2_per_g"]) < RATIO_FLOOR:
                        masked_ratio += 1
                        continue
                    value = float(match[field])
                    if value > 0.0 and np.isfinite(value):
                        mat[i, j] = math.log10(value)
                    else:
                        invalid_cells += 1
            mats.append(mat)
        return mats

    abs_mats = build_matrix("sigma_el_full_over_M_cm2_per_g")
    ratio_mats = build_matrix("ratio_full_to_Reu0", mask_ratio_floor=True)

    def draw(mats: list[np.ndarray], out_base: Path, colorbar_label: str, contour_levels: list[float] | None = None) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), sharey=True, constrained_layout=True)
        all_vals = np.concatenate([mat[np.isfinite(mat)] for mat in mats if np.any(np.isfinite(mat))]) if mats else np.asarray([])
        vmin = float(np.nanmin(all_vals)) if all_vals.size else -6.0
        vmax = float(np.nanmax(all_vals)) if all_vals.size else 1.0
        image = None
        for ax, delta, mat in zip(axes, DELTA_VALUES, mats):
            image = ax.imshow(
                mat,
                origin="lower",
                aspect="auto",
                extent=(min(rmass_values), max(rmass_values), min(lambda_h_values), max(lambda_h_values)),
                vmin=vmin,
                vmax=vmax,
                cmap="viridis",
            )
            if contour_levels:
                linear = np.where(np.isfinite(mat), 10.0**mat, np.nan)
                xs = np.asarray(rmass_values, dtype=float)
                ys = np.asarray(lambda_h_values, dtype=float)
                if np.any(np.isfinite(linear)):
                    ax.contour(xs, ys, linear, levels=contour_levels, colors="white", linewidths=0.8, linestyles="--")
            ax.set_title(rf"$\delta={delta:+.2f}$")
            ax.set_xlabel(r"$M/m_\phi$")
            ax.set_xticks(rmass_values)
            ax.set_xticklabels([f"{value:g}" for value in rmass_values], rotation=35, ha="right")
            ax.grid(False)
        axes[0].set_ylabel(r"$\lambda_h$")
        cbar = fig.colorbar(image, ax=axes, shrink=0.92)
        cbar.set_label(colorbar_label)
        fig.savefig(out_base.with_suffix(".pdf"), dpi=220, bbox_inches="tight")
        fig.savefig(out_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
        plt.close(fig)

    draw(abs_mats, ABS_FIG_BASE, r"$\log_{10}[\sigma_{\rm el}^{(s)}/M\ ({\rm cm}^2\,{\rm g}^{-1})]$", contour_levels=[0.01, 0.1, 1.0])
    draw(ratio_mats, RATIO_FIG_BASE, r"$\log_{10} R_{\rm el}$")
    return masked_ratio, invalid_cells


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    config = build_solver_config(load_simple_yaml(args.production_settings_yaml), args.sqrt_gstar_table)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [(float(rmass), float(delta), metadata, config) for rmass in RMASS_VALUES for delta in DELTA_VALUES]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        batches = list(pool.map(solve_slice_task, tasks))
    rows = [row for batch in batches for row in batch]
    rows.sort(key=lambda row: (float(row["delta"]), float(row["lambda_h"]), float(row["M_over_mphi"]), float(row["v"])))

    candidates = select_candidate_rows(rows)
    rows, max_refinement_variation, refinement_report = apply_refinement(rows, metadata, config, candidates)

    fieldnames = [
        "M_GeV",
        "mphi_GeV",
        "M_over_mphi",
        "delta",
        "eta",
        "alpha",
        "kappa_GeV",
        "lambda_h",
        "lambda_m_full_target",
        "uhat_re",
        "uhat_im",
        "relic_residual",
        "branch_id",
        "v",
        "v_rel",
        "Mv_over_mphi",
        "sigma_el_full_GeV_minus2",
        "sigma_el_Reu0_GeV_minus2",
        "sigma_el_full_over_M_cm2_per_g",
        "sigma_el_Reu0_over_M_cm2_per_g",
        "ratio_full_to_Reu0",
        "elastic_unitarity_bound",
        "elastic_unitarity_fraction",
        "perturbativity_status",
        "stability_status",
        "convergence_variation",
        "validity_status",
    ]
    write_csv(SCAN_CSV, rows, fieldnames)

    table_a, table_b, table_c = create_rankings(rows)
    RANK_DWARF.write_text(format_ranked_entries("Table A: largest dwarf-scale absolute cross sections", table_a), encoding="utf-8")
    RANK_SIDM.write_text(format_ranked_entries("Table B: points closest to sigma/M = 0.1 cm^2/g", table_b), encoding="utf-8")
    RANK_CONTACT.write_text(format_ranked_entries("Table C: largest genuine contact effects", table_c), encoding="utf-8")

    masked_ratio, invalid_cells = plot_heatmaps(rows)

    valid = [row for row in rows if row["validity_status"] == "ok"]
    dwarf_valid = [row for row in valid if float(row["v"]) in DWARF_VELOCITIES]
    contact_valid = [row for row in valid if float(row["sigma_el_Reu0_over_M_cm2_per_g"]) >= RATIO_FLOOR and np.isfinite(float(row["ratio_full_to_Reu0"]))]
    max_sigma = max(valid, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"])) if valid else None
    sidm_rows = [row for row in dwarf_valid if 0.1 <= float(row["sigma_el_full_over_M_cm2_per_g"]) <= 1.0]
    max_ratio = max(contact_valid, key=lambda row: float(row["ratio_full_to_Reu0"])) if contact_valid else None
    max_unitarity = max(valid, key=lambda row: float(row["elastic_unitarity_fraction"])) if valid else None
    invalid_count = sum(1 for row in rows if row["validity_status"] != "ok")
    near_unitarity = [row for row in valid if float(row["elastic_unitarity_fraction"]) > 0.95]

    lines = [
        "Targeted self-interaction benchmark scan summary\n",
        "===============================================\n\n",
        f"eta3_num = {eta3_num(metadata):.12f}\n",
        f"Grid = {len(RMASS_VALUES)} mass ratios x {len(DELTA_VALUES)} delta slices x {len(LAMBDA_H_VALUES)} lambda_h values x {len(VELOCITIES)} velocities = {len(rows)} rows\n",
        f"Root/branch convention follows the completed model scan: choose the smallest positive perturbative lambda_m branch when multiple positive branches exist.\n",
        f"Production Boltzmann settings reused: x_final={config.x_final:.1e}, n_x={config.n_x_points}, n_y={config.n_y_nodes}, rtol={config.rtol:.1e}, atol={config.atol:.1e}\n\n",
    ]
    if max_sigma is not None:
        lines.append(
            f"maximum sigma_el^(s)/M = {float(max_sigma['sigma_el_full_over_M_cm2_per_g']):.8e} cm^2/g "
            f"at M/m_phi={float(max_sigma['M_over_mphi']):.6g}, delta={float(max_sigma['delta']):+.3f}, lambda_h={float(max_sigma['lambda_h']):.6g}, "
            f"v={float(max_sigma['v']):.3e}\n"
        )
        lines.append(
            f"  lambda_m_full_target={float(max_sigma['lambda_m_full_target']):.8g}, uhat_re={float(max_sigma['uhat_re']):.8g}, "
            f"uhat_im={float(max_sigma['uhat_im']):.8g}, U_el={float(max_sigma['elastic_unitarity_fraction']):.8e}, z={float(max_sigma['Mv_over_mphi']):.8e}\n\n"
        )
    lines.append(
        f"valid dwarf-scale points entering 0.1--1 cm^2/g = {len(sidm_rows)}\n"
    )
    if sidm_rows:
        example = min(sidm_rows, key=lambda row: abs(math.log10(float(row['sigma_el_full_over_M_cm2_per_g']) / 0.1)))
        lines.append(
            f"  closest example: sigma/M={float(example['sigma_el_full_over_M_cm2_per_g']):.8e} at "
            f"M/m_phi={float(example['M_over_mphi']):.6g}, delta={float(example['delta']):+.3f}, lambda_h={float(example['lambda_h']):.6g}, v={float(example['v']):.3e}\n"
        )
    if max_ratio is not None:
        lines.append(
            f"largest contact-induced ratio after the Re u = 0 floor cut = {float(max_ratio['ratio_full_to_Reu0']):.8e} "
            f"at M/m_phi={float(max_ratio['M_over_mphi']):.6g}, delta={float(max_ratio['delta']):+.3f}, lambda_h={float(max_ratio['lambda_h']):.6g}, "
            f"v={float(max_ratio['v']):.3e}\n"
        )
    if max_unitarity is not None:
        lines.append(
            f"largest elastic unitarity fraction = {float(max_unitarity['elastic_unitarity_fraction']):.8e} "
            f"at M/m_phi={float(max_unitarity['M_over_mphi']):.6g}, delta={float(max_unitarity['delta']):+.3f}, lambda_h={float(max_unitarity['lambda_h']):.6g}, "
            f"v={float(max_unitarity['v']):.3e}\n"
        )
    lines.extend(
        [
            f"points with U_el > 0.95 = {len(near_unitarity)}\n",
            f"maximum refinement variation = {max_refinement_variation:.8e}\n",
            f"invalid rows after refinement = {invalid_count}\n",
            f"masked ratio-heatmap cells at v=1e-4 from the reference floor = {masked_ratio}\n",
            f"missing/invalid heatmap cells at v=1e-4 = {invalid_cells}\n\n",
            "Refinement checkpoints\n",
            "----------------------\n",
        ]
    )
    if refinement_report:
        for key, value in refinement_report.items():
            lines.append(f"{key}: variation={value:.8e}\n")
    else:
        lines.append("No refinement candidates were available.\n")
    lines.extend(
        [
            "\nRecommended benchmarks for a final publication figure\n",
            "--------------------------------------------\n",
        ]
    )
    refined_candidates = select_candidate_rows(rows)
    recommendations = []
    for label in ("largest_sigma", "closest_sidm", "largest_contact", "largest_unitarity"):
        if label in refined_candidates:
            row = refined_candidates[label]
            recommendations.append(
                f"{label}: M/m_phi={float(row['M_over_mphi']):.6g}, delta={float(row['delta']):+.3f}, "
                f"lambda_h={float(row['lambda_h']):.6g}, v={float(row['v']):.3e}, "
                f"sigma/M={float(row['sigma_el_full_over_M_cm2_per_g']):.8e}, R_el={float(row['ratio_full_to_Reu0']):.8e}, "
                f"U_el={float(row['elastic_unitarity_fraction']):.8e}, z={float(row['Mv_over_mphi']):.8e}\n"
            )
    lines.extend(recommendations or ["No recommended benchmarks available.\n"])
    lines.append("\nOutput files\n")
    lines.append("------------\n")
    lines.append(f"scan CSV = {SCAN_CSV}\n")
    lines.append(f"ranked dwarf table = {RANK_DWARF}\n")
    lines.append(f"ranked SIDM table = {RANK_SIDM}\n")
    lines.append(f"ranked contact table = {RANK_CONTACT}\n")
    lines.append(f"absolute heat map = {ABS_FIG_BASE.with_suffix('.pdf')}\n")
    lines.append(f"ratio heat map = {RATIO_FIG_BASE.with_suffix('.pdf')}\n")
    SUMMARY_TXT.write_text("".join(lines), encoding="utf-8")
    print("".join(lines))


if __name__ == "__main__":
    main()

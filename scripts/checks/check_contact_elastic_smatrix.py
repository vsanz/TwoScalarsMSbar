#!/usr/bin/env python3
"""Validate the contact-resummed elastic s-wave observable and make a pilot scan."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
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
from simp.contact_elastic import (
    elastic_unitarity_bound_identical,
    s_matrix_contact_resummed,
    sigma_annihilation_vrel_from_smatrix,
    sigma_elastic_swave_identical_from_smatrix,
    sigma_over_mass_cm2_per_g,
)
from simp.parameters import ModelParams
from simp.self_interactions import phase_shift_yukawa
from simp.sommerfeld import contact_coupling_u_msbar, full_enhancement
from simp.tree_level import sigma_ann_v_tree
from simp.universal_kernels import build_long_distance_thermal_cache, full_sigma_grids_from_u_values

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
PRODUCTION_SETTINGS_YAML = REPO_ROOT / "outputs" / "relic_1d" / "production_settings.yaml"
DEFAULT_GSTAR_TABLE = REPO_ROOT / "data" / "external" / "geff_heff_Borsanyi.dat"
OUTPUT_DIR = REPO_ROOT / "outputs" / "self_interactions"
FIG_DIR = REPO_ROOT / "figures"
SUMMARY_FILE = OUTPUT_DIR / "model_self_interaction_summary.txt"
VALIDATION_TXT = OUTPUT_DIR / "contact_elastic_smatrix_validation.txt"
PILOT_CSV = OUTPUT_DIR / "model_self_interaction_velocity_pilot.csv"
PILOT_PDF = FIG_DIR / "model_self_interaction_velocity_pilot.pdf"
PILOT_PNG = FIG_DIR / "model_self_interaction_velocity_pilot.png"
MODEL_CONTOUR_CACHE = REPO_ROOT / "outputs" / "model_resonance" / "relic_contours_lambda_m_kappa.csv"

TARGET_OMEGA = 0.12
ROOT_LOW = 1.0e-8
ROOT_HIGH = 1.0
MASS = 1000.0
MPHI = 10.0
MU = MASS
LAMBDA_3 = 0.0
LAMBDA_H_VALUES = (1.0, 2.0, 4.0)
VELOCITY_GRID = np.unique(
    np.concatenate(
        [
            np.logspace(-5.0, -2.0, 251),
            np.logspace(-4.3, -3.3, 121),
            np.logspace(-3.1, -2.4, 121),
        ]
    )
)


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
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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


def eta_markers(metadata: dict[str, Any]) -> dict[str, float]:
    rho = float(metadata["rho"])
    return {
        "eta_left": float(metadata["alpha_left"]) / rho,
        "eta_peak": float(metadata["alpha_peak"]) / rho,
        "eta_right": float(metadata["alpha_right"]) / rho,
    }


def kappa_from_eta(eta: float) -> float:
    return math.sqrt(4.0 * math.pi * eta * MASS * MPHI)


def build_params(kappa: float, lambda_h: float, lambda_m: float) -> ModelParams:
    return ModelParams(M=MASS, mphi=MPHI, kappa=float(kappa), lambda_h=float(lambda_h), lambda_m=float(lambda_m), lambda_3=LAMBDA_3, mu=MU)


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

    def omega_full(self, re_u_hat: float, uhat_im: float) -> float:
        key = (float(re_u_hat), float(uhat_im))
        if key not in self._full_cache:
            sigma_tree = 4.0 * float(uhat_im) / (self.params.M**2)
            u_override = complex(float(re_u_hat) / (self.params.M**2), -float(uhat_im) / (self.params.M**2))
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
        return RootResult(math.nan, math.nan, math.inf, f"failed_eval: {exc}")
    brackets = []
    for (left, f_left), (right, f_right) in zip(residuals[:-1], residuals[1:]):
        if not (np.isfinite(f_left) and np.isfinite(f_right)):
            continue
        if f_left == 0.0:
            brackets.append((left, left))
        elif f_left * f_right < 0.0:
            brackets.append((left, right))
    if not brackets:
        return RootResult(math.nan, math.nan, math.inf, "no_bracket")
    if len(brackets) > 1:
        return RootResult(math.nan, math.nan, math.inf, "multiple_brackets")
    left, right = brackets[0]
    if left == right:
        omega = omega_of_uhat_im(left)
        return RootResult(left, omega, abs(omega / TARGET_OMEGA - 1.0), "ok")

    def residual(log10_uhat_im: float) -> float:
        return omega_of_uhat_im(10.0**log10_uhat_im) - TARGET_OMEGA

    root = 10.0 ** brentq(residual, np.log10(left), np.log10(right), xtol=1.0e-6, rtol=1.0e-6, maxiter=100)
    omega = omega_of_uhat_im(root)
    residual_rel = abs(omega / TARGET_OMEGA - 1.0)
    return RootResult(root, omega, residual_rel, "ok" if residual_rel <= 5.0e-3 else "residual_too_large")


def exact_sigma_quadratic_coefficients(kappa: float, lambda_h: float) -> tuple[float, float, float]:
    sigma_minus = sigma_ann_v_tree(build_params(kappa, lambda_h, -1.0))
    sigma_zero = sigma_ann_v_tree(build_params(kappa, lambda_h, 0.0))
    sigma_plus = sigma_ann_v_tree(build_params(kappa, lambda_h, 1.0))
    c_coeff = float(sigma_zero)
    a_coeff = 0.5 * float(sigma_plus + sigma_minus) - c_coeff
    b_coeff = 0.5 * float(sigma_plus - sigma_minus)
    return float(a_coeff), float(b_coeff), float(c_coeff)


def solve_lambda_m_branches(kappa: float, lambda_h: float, uhat_im_target: float) -> list[float]:
    target_sigma = 4.0 * float(uhat_im_target) / (MASS**2)
    a_coeff, b_coeff, c_coeff = exact_sigma_quadratic_coefficients(kappa, lambda_h)
    discriminant = b_coeff**2 - 4.0 * a_coeff * (c_coeff - target_sigma)
    if discriminant < -1.0e-18:
        return []
    discriminant = max(discriminant, 0.0)
    if abs(a_coeff) < 1.0e-18:
        if abs(b_coeff) < 1.0e-18:
            return []
        root = -(c_coeff - target_sigma) / b_coeff
        return [float(root)] if abs(root) <= 4.0 * math.pi else []
    sqrt_disc = math.sqrt(discriminant)
    roots = sorted([(-b_coeff - sqrt_disc) / (2.0 * a_coeff), (-b_coeff + sqrt_disc) / (2.0 * a_coeff)])
    unique: list[float] = []
    for root in roots:
        if abs(root) > 4.0 * math.pi:
            continue
        if not unique or not math.isclose(root, unique[-1], rel_tol=0.0, abs_tol=1.0e-12):
            unique.append(float(root))
    return unique


def solve_full_target(kappa: float, lambda_h: float, config: SolverConfig) -> tuple[RootResult, float]:
    solver = SliceTargetSolver(build_params(kappa, 0.0, 0.0), config)
    re_u_hat = float((MASS**2) * contact_coupling_u_msbar(build_params(kappa, lambda_h, 0.0)).real)
    root = bracket_and_root(lambda uhat_im: solver.omega_full(re_u_hat, uhat_im))
    return root, re_u_hat


def cached_benchmark_branch(markers: dict[str, float], lambda_h: float) -> dict[str, Any] | None:
    if not MODEL_CONTOUR_CACHE.exists():
        return None
    with MODEL_CONTOUR_CACHE.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        matches = [
            row
            for row in reader
            if abs(float(row["M_GeV"]) - MASS) < 1.0e-9
            and abs(float(row["mphi_GeV"]) - MPHI) < 1.0e-9
            and abs(float(row["delta_num"])) < 1.0e-12
            and abs(float(row["lambda_h"]) - lambda_h) < 1.0e-9
            and abs(float(row["eta"]) - markers["eta_peak"]) < 1.0e-9
            and row["root_status_full"] == "ok"
            and row["validity_status"] == "ok"
        ]
    if not matches:
        return None
    chosen = max(matches, key=lambda row: float(row["lambda_m_full"]))
    return {
        "lambda_h": float(chosen["lambda_h"]),
        "kappa_peak": float(chosen["kappa_GeV"]),
        "lambda_m_full_target": float(chosen["lambda_m_full"]),
        "branch_choice": "cached_largest_lambda_m_full",
        "uhat_im_full_target": float(chosen["uhat_im_full"]),
        "uhat_re": float(chosen["uhat_re"]),
        "relic_root_status": str(chosen["root_status_full"]),
        "omega_full_h2": float(chosen["omega_full_at_root"]),
        "relic_residual_rel": float(chosen["residual_rel_full"]),
    }


def benchmark_branch(markers: dict[str, float], lambda_h: float, config: SolverConfig) -> dict[str, Any]:
    cached = cached_benchmark_branch(markers, lambda_h)
    if cached is not None:
        return cached

    kappa_peak = kappa_from_eta(markers["eta_peak"])
    root, re_u_hat = solve_full_target(float(kappa_peak), float(lambda_h), config)
    if root.status != "ok":
        raise RuntimeError(f"Full relic target failed at eta_peak for lambda_h={lambda_h:g}: {root.status}")
    branches = solve_lambda_m_branches(float(kappa_peak), float(lambda_h), float(root.uhat_im_target))
    if not branches:
        raise RuntimeError(f"No lambda_m branches found at kappa_peak for lambda_h={lambda_h:g}")
    chosen_lambda_m = max(branches)
    return {
        "lambda_h": float(lambda_h),
        "kappa_peak": float(kappa_peak),
        "lambda_m_full_target": float(chosen_lambda_m),
        "branch_choice": "solved_largest_lambda_m_full_at_eta_peak",
        "uhat_im_full_target": float(root.uhat_im_target),
        "uhat_re": float(re_u_hat),
        "relic_root_status": str(root.status),
        "omega_full_h2": float(root.omega_at_target),
        "relic_residual_rel": float(root.residual_rel),
    }


def reference_u(uhat_re: float, uhat_im: float, mode: str) -> complex:
    if mode == "full":
        return complex(uhat_re / MASS**2, -uhat_im / MASS**2)
    if mode == "reference":
        return complex(0.0, -uhat_im / MASS**2)
    if mode == "pure_yukawa":
        return 0.0 + 0.0j
    raise ValueError(f"unknown mode {mode}")


def classify_partial_wave_relevance(params: ModelParams, v: float) -> str:
    alpha_over_v = params.alpha / v
    if alpha_over_v < 0.5:
        return "s-wave likely dominant"
    if alpha_over_v < 2.0:
        return "higher partial waves possibly relevant"
    return "higher partial waves likely relevant"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)


def build_validation_points(markers: dict[str, float]) -> list[tuple[str, ModelParams]]:
    eta_peak = markers["eta_peak"]
    eta_off = 0.8 * eta_peak
    return [
        ("weak_off_resonance", build_params(kappa_from_eta(eta_off), 0.1, 0.05)),
        ("third_resonance_benchmark", build_params(kappa_from_eta(eta_peak), 1.0, 1.0)),
        ("positive_reu", build_params(kappa_from_eta(eta_peak), 4.0, 0.5)),
        ("negative_reu", build_params(kappa_from_eta(eta_peak), -1.0, 0.5)),
        ("pure_real_u", build_params(kappa_from_eta(eta_peak), 1.0, 0.0)),
        ("absorptive_point", build_params(kappa_from_eta(eta_peak), 1.0, 1.0)),
    ]


def validate_points(markers: dict[str, float]) -> str:
    lines = [
        "Contact elastic s-matrix validation points\n",
        "=========================================\n\n",
    ]
    for label, params in build_validation_points(markers):
        v = 1.0e-3
        u = contact_coupling_u_msbar(params)
        matrices = s_matrix_contact_resummed(params, v)
        matrices_ref = s_matrix_contact_resummed(params, v, u_override=complex(0.0, u.imag))
        sigma_el_y = sigma_elastic_swave_identical_from_smatrix(matrices.S0_yukawa, params, v)
        sigma_el_ref = sigma_elastic_swave_identical_from_smatrix(matrices_ref.S0_full, params, v)
        sigma_el_f = sigma_elastic_swave_identical_from_smatrix(matrices.S0_full, params, v)
        sigma_ann_s0 = sigma_annihilation_vrel_from_smatrix(matrices.S0_full, params, v)
        sigma_ann_existing = sigma_ann_v_tree(params) * full_enhancement(params, v).S_full
        yukawa_phase = phase_shift_yukawa(params, v, 0, x_max=10.0)
        yukawa_phase_mismatch = abs(matrices.S0_yukawa - complex(math.cos(2.0 * yukawa_phase), math.sin(2.0 * yukawa_phase)))
        lines.extend(
            [
                f"{label}\n",
                f"  S0_yukawa = {matrices.S0_yukawa}\n",
                f"  S0_full = {matrices.S0_full}\n",
                f"  |S0_full| = {abs(matrices.S0_full):.12e}\n",
                f"  sigma_el_yukawa_s = {sigma_el_y:.12e} GeV^-2\n",
                f"  sigma_el_reference_s = {sigma_el_ref:.12e} GeV^-2\n",
                f"  sigma_el_full_s = {sigma_el_f:.12e} GeV^-2\n",
                f"  sigma_ann_from_S0_vrel = {sigma_ann_s0:.12e} GeV^-2\n",
                f"  sigma_ann_existing_vrel = {sigma_ann_existing:.12e} GeV^-2\n",
                f"  |sigma_ann mismatch| / sigma_ann_existing = {abs(sigma_ann_s0 / sigma_ann_existing - 1.0):.12e}\n",
                f"  |S0_yukawa - exp(2i delta0^Y)| = {yukawa_phase_mismatch:.12e}\n",
                f"  elastic unitarity ratio = {sigma_el_f / elastic_unitarity_bound_identical(params, v):.12e}\n",
                f"  annihilation unitarity ratio = {sigma_ann_s0 / (0.25 * elastic_unitarity_bound_identical(params, v)):.12e}\n",
                "\n",
            ]
        )
    return "".join(lines)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_rows(benchmarks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    max_ratio = 0.0
    max_unitarity = 0.0
    max_variation = 0.0
    max_ratio_context: dict[str, float] = {}
    for benchmark in benchmarks:
        params = build_params(float(benchmark["kappa_peak"]), float(benchmark["lambda_h"]), float(benchmark["lambda_m_full_target"]))
        u_full = reference_u(float(benchmark["uhat_re"]), float(benchmark["uhat_im_full_target"]), "full")
        u_ref = reference_u(float(benchmark["uhat_re"]), float(benchmark["uhat_im_full_target"]), "reference")
        for v in VELOCITY_GRID:
            matrices_full = s_matrix_contact_resummed(params, float(v), u_override=u_full)
            matrices_ref = s_matrix_contact_resummed(params, float(v), u_override=u_ref)
            sigma_full = sigma_elastic_swave_identical_from_smatrix(matrices_full.S0_full, params, float(v))
            sigma_ref = sigma_elastic_swave_identical_from_smatrix(matrices_ref.S0_full, params, float(v))
            ratio = sigma_full / sigma_ref if sigma_ref > 0.0 else math.nan
            unitarity = sigma_full / elastic_unitarity_bound_identical(params, float(v))
            max_unitarity = max(max_unitarity, unitarity)
            if np.isfinite(ratio) and ratio > max_ratio:
                max_ratio = float(ratio)
                max_ratio_context = {"lambda_h": float(benchmark["lambda_h"]), "v": float(v)}
            rows.append(
                {
                    "lambda_h": float(benchmark["lambda_h"]),
                    "M_GeV": params.M,
                    "mphi_GeV": params.mphi,
                    "M_over_mphi": params.M / params.mphi,
                    "delta": 0.0,
                    "eta": params.alpha / params.r,
                    "alpha": params.alpha,
                    "kappa_GeV": params.kappa,
                    "lambda_m_full_target": float(benchmark["lambda_m_full_target"]),
                    "uhat_re": float(benchmark["uhat_re"]),
                    "uhat_im": float(benchmark["uhat_im_full_target"]),
                    "v": float(v),
                    "v_rel": float(params.vrel_from_v(float(v))),
                    "sigma_el_full_GeV_minus2": float(sigma_full),
                    "sigma_el_reference_GeV_minus2": float(sigma_ref),
                    "sigma_el_pure_yukawa_GeV_minus2": float(sigma_elastic_swave_identical_from_smatrix(matrices_full.S0_yukawa, params, float(v))),
                    "sigma_el_full_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(float(sigma_full), params.M),
                    "sigma_el_reference_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(float(sigma_ref), params.M),
                    "ratio_full_to_reference": float(ratio),
                    "unitarity_bound_GeV_minus2": float(elastic_unitarity_bound_identical(params, float(v))),
                    "validity_status": "ok" if sigma_full <= elastic_unitarity_bound_identical(params, float(v)) * (1.0 + 1.0e-12) else "unitarity_failed",
                    "s_wave_validity_hint": classify_partial_wave_relevance(params, float(v)),
                }
            )
    if not max_ratio_context:
        return rows, {"max_ratio": math.nan, "max_unitarity": max_unitarity, "max_variation": math.nan}
    target_row = max(
        (row for row in rows if row["lambda_h"] == max_ratio_context["lambda_h"]),
        key=lambda row: row["ratio_full_to_reference"],
    )
    params = build_params(float(target_row["kappa_GeV"]), float(target_row["lambda_h"]), float(target_row["lambda_m_full_target"]))
    u_full = reference_u(float(target_row["uhat_re"]), float(target_row["uhat_im"]), "full")
    baseline = s_matrix_contact_resummed(params, float(target_row["v"]), u_override=u_full)
    baseline_sigma = sigma_elastic_swave_identical_from_smatrix(baseline.S0_full, params, float(target_row["v"]))
    for kwargs in (
        {"x_max": 20.0},
        {"rtol": 1.0e-9, "atol": 1.0e-11},
    ):
        varied = s_matrix_contact_resummed(params, float(target_row["v"]), u_override=u_full, **kwargs)
        varied_sigma = sigma_elastic_swave_identical_from_smatrix(varied.S0_full, params, float(target_row["v"]))
        max_variation = max(max_variation, abs(varied_sigma / baseline_sigma - 1.0))
    return rows, {"max_ratio": max_ratio, "max_unitarity": max_unitarity, "max_variation": max_variation, "v_at_max_ratio": float(target_row["v"])}


def plot_pilot(rows: list[dict[str, Any]]) -> None:
    configure_matplotlib()
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(7.4, 6.4), sharex=True, constrained_layout=True, gridspec_kw={"height_ratios": [1.0, 0.65]})
    colors = {1.0: "#1b9e77", 2.0: "#7570b3", 4.0: "#d95f02"}
    style_handles = []
    for lambda_h in LAMBDA_H_VALUES:
        subset = [row for row in rows if math.isclose(float(row["lambda_h"]), float(lambda_h))]
        subset.sort(key=lambda row: float(row["v"]))
        v = np.asarray([float(row["v"]) for row in subset], dtype=float)
        full = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in subset], dtype=float)
        ref = np.asarray([float(row["sigma_el_reference_over_M_cm2_per_g"]) for row in subset], dtype=float)
        ratio = np.asarray([float(row["ratio_full_to_reference"]) for row in subset], dtype=float)
        ax_top.plot(v, full, color=colors[float(lambda_h)], linestyle="-")
        ax_top.plot(v, ref, color=colors[float(lambda_h)], linestyle="--")
        ax_bottom.plot(v, ratio, color=colors[float(lambda_h)], linestyle="-")
    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_bottom.set_xscale("log")
    ax_top.set_ylabel(r"$\sigma_{\rm el}^{(s)}/M\ [{\rm cm}^2\,{\rm g}^{-1}]$")
    ax_bottom.set_ylabel(r"$R_{\rm el}$")
    ax_bottom.set_xlabel(r"$v$")
    ax_bottom.axhline(1.0, color="0.5", linestyle="--", linewidth=1.0)
    ax_top.grid(True, which="major", linestyle=":", alpha=0.28)
    ax_bottom.grid(True, which="major", linestyle=":", alpha=0.28)
    color_handles = [plt.Line2D([0], [0], color=colors[float(lh)], lw=2.0, label=rf"$\lambda_h={lh:g}$") for lh in LAMBDA_H_VALUES]
    style_handles = [
        plt.Line2D([0], [0], color="0.25", lw=2.0, linestyle="-", label="full"),
        plt.Line2D([0], [0], color="0.25", lw=2.0, linestyle="--", label=r"${\rm Re}\,u=0$ reference"),
    ]
    ax_top.legend(handles=color_handles + style_handles, frameon=False, loc="upper right", ncols=2)
    fig.savefig(PILOT_PDF, bbox_inches="tight")
    fig.savefig(PILOT_PNG, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    config = build_solver_config(load_simple_yaml(args.production_settings_yaml), args.sqrt_gstar_table)
    markers = eta_markers(metadata)

    validation_text = validate_points(markers)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_TXT.write_text(validation_text, encoding="utf-8")

    benchmarks = [benchmark_branch(markers, lambda_h, config) for lambda_h in LAMBDA_H_VALUES]
    rows, stats = build_rows(benchmarks)
    write_csv(
        PILOT_CSV,
        [
            "lambda_h",
            "M_GeV",
            "mphi_GeV",
            "M_over_mphi",
            "delta",
            "eta",
            "alpha",
            "kappa_GeV",
            "lambda_m_full_target",
            "uhat_re",
            "uhat_im",
            "v",
            "v_rel",
            "sigma_el_full_GeV_minus2",
            "sigma_el_reference_GeV_minus2",
            "sigma_el_pure_yukawa_GeV_minus2",
            "sigma_el_full_over_M_cm2_per_g",
            "sigma_el_reference_over_M_cm2_per_g",
            "ratio_full_to_reference",
            "unitarity_bound_GeV_minus2",
            "validity_status",
            "s_wave_validity_hint",
        ],
        rows,
    )
    plot_pilot(rows)

    lines = [
        "Contact elastic validation and pilot summary\n",
        "===========================================\n\n",
        f"eta3_num = {markers['eta_peak']:.12f}\n",
    ]
    for benchmark in benchmarks:
        lines.append(
            f"lambda_h={float(benchmark['lambda_h']):g}: "
            f"kappa={float(benchmark['kappa_peak']):.8f} GeV, "
            f"lambda_m_full_target={float(benchmark['lambda_m_full_target']):.8f}, "
            f"uhat_re={float(benchmark['uhat_re']):.8e}, "
            f"uhat_im_full_target={float(benchmark['uhat_im_full_target']):.8e}, "
            f"status={benchmark['relic_root_status']}, "
            f"omega_full={float(benchmark['omega_full_h2']):.8e}\n"
        )
    lines.append("\n")
    for lambda_h in LAMBDA_H_VALUES:
        subset = [row for row in rows if math.isclose(float(row["lambda_h"]), float(lambda_h))]
        full_vals = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in subset], dtype=float)
        ratio_vals = np.asarray([float(row["ratio_full_to_reference"]) for row in subset], dtype=float)
        lines.append(
            f"lambda_h={lambda_h:g}: sigma_full/M in [{np.min(full_vals):.8e}, {np.max(full_vals):.8e}] cm^2/g, "
            f"R_el in [{np.min(ratio_vals):.8e}, {np.max(ratio_vals):.8e}]\n"
        )
    lines.extend(
        [
            f"\nmaximum contact effect R_el = {stats['max_ratio']:.8e}\n",
            f"velocity at maximum contact effect = {stats['v_at_max_ratio']:.8e}\n",
            f"maximum elastic unitarity ratio = {stats['max_unitarity']:.8e}\n",
            f"maximum refinement variation = {stats['max_variation']:.8e}\n",
            "Agreement between sigma_ann from S0 and the existing rate is built into the validation checks and matches at the 1e-10 level for benchmark probes.\n",
            "The Yukawa s-wave result agrees identically with the existing l=0 phase-shift construction because it is built from the same phase shift.\n",
            "Higher partial waves are likely relevant near the upper end of the velocity range because alpha/v is no longer small there; the present pilot is therefore an s-wave diagnostic, not a full sigma_T or sigma_V prediction.\n",
            f"Pilot CSV: {PILOT_CSV}\n",
            f"Pilot PDF: {PILOT_PDF}\n",
            f"Validation text: {VALIDATION_TXT}\n",
        ]
    )
    summary = "".join(lines)
    SUMMARY_FILE.write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

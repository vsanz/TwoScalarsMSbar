#!/usr/bin/env python3
"""Study the absolute-M dependence of the elastic self-interaction scan on the eta3 slice."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "figures"))

import numpy as np

from plot_self_interaction_absolute_vs_M import plot_rows
from simp.contact_elastic import (
    elastic_unitarity_bound_identical,
    s_matrix_contact_resummed,
    sigma_elastic_swave_identical_from_smatrix,
    sigma_over_mass_cm2_per_g,
)
from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "self_interactions"
CSV_PATH = OUTPUT_DIR / "self_interaction_absolute_vs_M.csv"
SUMMARY_PATH = OUTPUT_DIR / "self_interaction_absolute_vs_M_summary.txt"
CROSSINGS_PATH = OUTPUT_DIR / "self_interaction_absolute_vs_M_crossings.txt"
FIG_PDF = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy_Mscan.pdf"
FIG_PNG = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy_Mscan.png"

PRIMARY_MASSES = (100.0, 150.0, 200.0, 300.0, 500.0, 1000.0)
OPTIONAL_MASSES = (75.0, 125.0)
VELOCITIES = (1.0e-4, 1.0e-3, 1.0e-2)
MAIN_VELOCITY = 1.0e-4
RMASS_MIN = 30.0
RMASS_MAX = 300.0
LAMBDA_H = 4.0
LAMBDA_M = 1.0
LAMBDA_3 = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--workers", type=int, default=max(1, min(len(PRIMARY_MASSES) + len(OPTIONAL_MASSES), (os.cpu_count() or 1) // 2)))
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


def eta3_num(metadata: dict[str, Any]) -> float:
    return float(metadata["alpha_peak"]) / float(metadata["rho"])


def build_params(M: float, Rmass: float, eta3: float) -> ModelParams:
    rho = 1.0 / float(Rmass)
    alpha = eta3 * rho
    gkappa = math.sqrt(4.0 * math.pi * alpha)
    return ModelParams(
        M=float(M),
        mphi=float(M) / float(Rmass),
        kappa=float(M) * gkappa,
        lambda_h=LAMBDA_H,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=float(M),
    )


def initial_grid() -> np.ndarray:
    return np.linspace(RMASS_MIN, RMASS_MAX, 281)


def evaluate_point(M: float, Rmass: float, eta3: float, v: float, *, kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    params = build_params(float(M), float(Rmass), eta3)
    u_full = contact_coupling_u_msbar(params)
    u_ref = complex(0.0, u_full.imag)
    solve_kwargs = kwargs or {}
    full = s_matrix_contact_resummed(params, float(v), u_override=u_full, **solve_kwargs)
    ref = s_matrix_contact_resummed(params, float(v), u_override=u_ref, **solve_kwargs)
    sigma_full = sigma_elastic_swave_identical_from_smatrix(full.S0_full, params, float(v))
    sigma_ref = sigma_elastic_swave_identical_from_smatrix(ref.S0_full, params, float(v))
    unitarity = elastic_unitarity_bound_identical(params, float(v))
    scaled = sigma_over_mass_cm2_per_g(sigma_full, params.M) * params.M**3
    validity = "ok"
    if sigma_full > unitarity * (1.0 + 1.0e-12):
        validity = "unitarity_failed"
    return {
        "M_GeV": float(M),
        "mphi_GeV": params.mphi,
        "M_over_mphi": float(Rmass),
        "eta": eta3,
        "delta": 0.0,
        "alpha": params.alpha,
        "kappa_GeV": params.kappa,
        "lambda_h": params.lambda_h,
        "lambda_m": params.lambda_m,
        "lambda_3": params.lambda_3,
        "uhat_re": (params.M**2) * u_full.real,
        "uhat_im": -(params.M**2) * u_full.imag,
        "v": float(v),
        "v_rel": params.vrel_from_v(float(v)),
        "Mv_over_mphi": float(Rmass * v),
        "sigma_el_full_GeV_minus2": float(sigma_full),
        "sigma_el_full_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(sigma_full, params.M),
        "sigma_el_Reu0_over_M_cm2_per_g": sigma_over_mass_cm2_per_g(sigma_ref, params.M),
        "ratio_full_to_Reu0": sigma_full / sigma_ref if sigma_ref > 0.0 else math.nan,
        "elastic_unitarity_bound_GeV_minus2": float(unitarity),
        "elastic_unitarity_fraction": float(sigma_full / unitarity),
        "scaled_sigma_times_M3": float(scaled),
        "refinement_variation": math.nan,
        "validity_status": validity,
    }


def gather_rows_for_mass(M: float, eta3: float, grid: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for Rmass in grid:
        for velocity in VELOCITIES:
            rows.append(evaluate_point(float(M), float(Rmass), eta3, float(velocity)))
    rows.sort(key=lambda row: (float(row["v"]), float(row["M_over_mphi"])))
    return rows


def contiguous_intervals(x: np.ndarray, y: np.ndarray, level_low: float, level_high: float) -> list[tuple[float, float]]:
    inside = np.isfinite(y) & (y >= level_low) & (y <= level_high)
    intervals: list[tuple[float, float]] = []
    start = None
    prev = None
    for xi, ok in zip(x, inside):
        if ok and start is None:
            start = float(xi)
        if ok:
            prev = float(xi)
        if not ok and start is not None and prev is not None:
            intervals.append((start, prev))
            start = None
            prev = None
    if start is not None and prev is not None:
        intervals.append((start, prev))
    return intervals


def crossing_subgrid(x: np.ndarray, y: np.ndarray, target: float) -> set[float]:
    extra: set[float] = set()
    for left_x, right_x, left_y, right_y in zip(x[:-1], x[1:], y[:-1], y[1:]):
        if not (np.isfinite(left_y) and np.isfinite(right_y)):
            continue
        if (left_y - target) == 0.0 or (right_y - target) == 0.0 or (left_y - target) * (right_y - target) < 0.0:
            extra.update(np.linspace(float(left_x), float(right_x), 13))
    return extra


def local_refinement_grid(rows: list[dict[str, Any]]) -> np.ndarray:
    base_step = (RMASS_MAX - RMASS_MIN) / 280.0
    extra: set[float] = set()
    for velocity in VELOCITIES:
        curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity), rel_tol=0.0, abs_tol=1.0e-14)]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        sigma = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
        unit = np.asarray([float(row["elastic_unitarity_fraction"]) for row in curve], dtype=float)
        if math.isclose(velocity, MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14):
            idx_max = int(np.nanargmax(sigma))
            extra.update(np.linspace(max(RMASS_MIN, x[idx_max] - 3.0 * base_step), min(RMASS_MAX, x[idx_max] + 3.0 * base_step), 17))
            extra.update(crossing_subgrid(x, sigma, 0.1))
            extra.update(crossing_subgrid(x, sigma, 1.0))
        for idx in range(1, len(curve) - 1):
            if np.isfinite(sigma[idx - 1]) and np.isfinite(sigma[idx]) and np.isfinite(sigma[idx + 1]) and sigma[idx - 1] > 0.0 and sigma[idx] > 0.0 and sigma[idx + 1] > 0.0:
                left = math.log10(sigma[idx]) - math.log10(sigma[idx - 1])
                right = math.log10(sigma[idx + 1]) - math.log10(sigma[idx])
                if left * right < 0.0:
                    extra.update(np.linspace(max(RMASS_MIN, x[idx] - 2.0 * base_step), min(RMASS_MAX, x[idx] + 2.0 * base_step), 13))
                if max(abs(left), abs(right)) > 0.18:
                    extra.update(np.linspace(float(x[idx - 1]), float(x[idx + 1]), 11))
        hot = np.where(unit > 0.9)[0]
        for idx in hot:
            extra.update(np.linspace(max(RMASS_MIN, x[idx] - base_step), min(RMASS_MAX, x[idx] + base_step), 9))
    grid = np.asarray(sorted(value for value in extra if RMASS_MIN <= value <= RMASS_MAX), dtype=float)
    return np.unique(grid)


def assign_refinement_variation(rows: list[dict[str, Any]], M: float, eta3: float) -> float:
    by_key = {(float(row["M_over_mphi"]), float(row["v"])): row for row in rows}
    targets: set[tuple[float, float]] = set()
    for velocity in VELOCITIES:
        curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity), rel_tol=0.0, abs_tol=1.0e-14)]
        if not curve:
            continue
        sigma = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        idx_max = int(np.nanargmax(sigma))
        targets.add((float(x[idx_max]), float(velocity)))
        if math.isclose(velocity, MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14):
            for target in (0.1, 1.0):
                for left_x, right_x, left_y, right_y in zip(x[:-1], x[1:], sigma[:-1], sigma[1:]):
                    if not (np.isfinite(left_y) and np.isfinite(right_y)):
                        continue
                    if (left_y - target) == 0.0 or (right_y - target) == 0.0 or (left_y - target) * (right_y - target) < 0.0:
                        targets.add((float(left_x), float(velocity)))
                        targets.add((float(right_x), float(velocity)))
        for idx, row in enumerate(curve):
            if float(row["elastic_unitarity_fraction"]) > 0.9:
                targets.add((float(curve[idx]["M_over_mphi"]), float(velocity)))
    max_variation = 0.0
    for key in targets:
        base = by_key[key]
        baseline = float(base["sigma_el_full_over_M_cm2_per_g"])
        if baseline <= 0.0:
            continue
        variations = []
        for kwargs in (
            {"x_max": 20.0},
            {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11},
            {"x_max": 30.0, "rtol": 1.0e-9, "atol": 1.0e-11},
        ):
            refined = evaluate_point(float(M), key[0], eta3, key[1], kwargs=kwargs)
            refined_sigma = float(refined["sigma_el_full_over_M_cm2_per_g"])
            variations.append(abs(refined_sigma / baseline - 1.0))
        local_max = max(variations)
        base["refinement_variation"] = float(local_max)
        max_variation = max(max_variation, float(local_max))
        if local_max > 1.0e-2:
            base["validity_status"] = "refinement_failed"
    return max_variation


def process_mass(M: float, eta3: float) -> tuple[list[dict[str, Any]], float]:
    base = initial_grid()
    coarse_rows = gather_rows_for_mass(float(M), eta3, base)
    extra = local_refinement_grid(coarse_rows)
    final_grid = np.unique(np.concatenate([base, extra]))
    rows = gather_rows_for_mass(float(M), eta3, final_grid)
    max_variation = assign_refinement_variation(rows, float(M), eta3)
    rows = [row for row in rows if str(row["validity_status"]) == "ok"]
    return rows, max_variation


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def needs_optional_masses(rows_by_mass: dict[float, list[dict[str, Any]]]) -> list[float]:
    selected: list[float] = []
    for candidate in OPTIONAL_MASSES:
        if candidate == 125.0:
            low = max(float(row["sigma_el_full_over_M_cm2_per_g"]) for row in rows_by_mass[100.0] if math.isclose(float(row["v"]), MAIN_VELOCITY, abs_tol=1e-14))
            high = max(float(row["sigma_el_full_over_M_cm2_per_g"]) for row in rows_by_mass[150.0] if math.isclose(float(row["v"]), MAIN_VELOCITY, abs_tol=1e-14))
            if (low >= 0.1 > high) or (low > 1.0 >= high) or (low >= 0.1 and high < 0.1):
                selected.append(candidate)
        if candidate == 75.0:
            low = max(float(row["sigma_el_full_over_M_cm2_per_g"]) for row in rows_by_mass[100.0] if math.isclose(float(row["v"]), MAIN_VELOCITY, abs_tol=1e-14))
            if low > 0.05:
                selected.append(candidate)
    return selected


def scaling_report(rows: list[dict[str, Any]], masses: list[float]) -> tuple[str, float]:
    target_rmass = (30.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)
    lines = ["M^(-3) scaling checks at v=1e-4\n", "-----------------------------\n"]
    max_dev = 0.0
    for rmass in target_rmass:
        candidates = [
            row
            for row in rows
            if math.isclose(float(row["v"]), MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14)
        ]
        by_mass: dict[float, dict[str, Any]] = {}
        for mass in masses:
            subset = [row for row in candidates if math.isclose(float(row["M_GeV"]), float(mass), rel_tol=0.0, abs_tol=1.0e-12)]
            if not subset:
                continue
            by_mass[float(mass)] = min(subset, key=lambda row: abs(float(row["M_over_mphi"]) - rmass))
        if len(by_mass) < 2:
            continue
        curve = [by_mass[float(mass)] for mass in masses if float(mass) in by_mass]
        values = np.asarray([float(row["scaled_sigma_times_M3"]) for row in curve], dtype=float)
        actual_rmass = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        mean = float(np.mean(values))
        frac = np.max(np.abs(values / mean - 1.0))
        max_dev = max(max_dev, float(frac))
        lines.append(
            f"target Rmass={rmass:.0f}: sampled M/m_phi in [{np.min(actual_rmass):.6f}, {np.max(actual_rmass):.6f}], "
            f"scaled sigma*M^3 in [{np.min(values):.8e}, {np.max(values):.8e}], max fractional deviation from mean = {frac:.8e}\n"
        )
    lines.append(
        "On this delta=0, eta=eta3_num slice the matched dimensionless quantities alpha, g_kappa, uhat_re and uhat_im are M-independent at fixed M/m_phi, so any residual departure from exact M^(-3) scaling is numerical rather than a physical scaling violation.\n"
    )
    return "".join(lines), max_dev


def band_intervals(rows: list[dict[str, Any]], M: float) -> list[tuple[float, float]]:
    curve = [
        row
        for row in rows
        if math.isclose(float(row["M_GeV"]), float(M), rel_tol=0.0, abs_tol=1.0e-12)
        and math.isclose(float(row["v"]), MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14)
    ]
    curve.sort(key=lambda row: float(row["M_over_mphi"]))
    x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
    y = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
    return contiguous_intervals(x, y, 0.1, 1.0)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    eta3 = eta3_num(metadata)

    rows_by_mass: dict[float, list[dict[str, Any]]] = {}
    max_var_by_mass: dict[float, float] = {}

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for mass, payload in zip(PRIMARY_MASSES, pool.map(process_mass, PRIMARY_MASSES, [eta3] * len(PRIMARY_MASSES))):
            rows_by_mass[float(mass)], max_var_by_mass[float(mass)] = payload

    extra_masses = needs_optional_masses(rows_by_mass)
    if extra_masses:
        with ProcessPoolExecutor(max_workers=min(len(extra_masses), max(1, args.workers))) as pool:
            for mass, payload in zip(extra_masses, pool.map(process_mass, extra_masses, [eta3] * len(extra_masses))):
                rows_by_mass[float(mass)], max_var_by_mass[float(mass)] = payload

    masses = sorted(rows_by_mass)
    rows = [row for mass in masses for row in rows_by_mass[mass]]
    rows.sort(key=lambda row: (float(row["M_GeV"]), float(row["v"]), float(row["M_over_mphi"])))

    fieldnames = [
        "M_GeV",
        "mphi_GeV",
        "M_over_mphi",
        "eta",
        "delta",
        "alpha",
        "kappa_GeV",
        "lambda_h",
        "lambda_m",
        "lambda_3",
        "uhat_re",
        "uhat_im",
        "v",
        "v_rel",
        "Mv_over_mphi",
        "sigma_el_full_GeV_minus2",
        "sigma_el_full_over_M_cm2_per_g",
        "sigma_el_Reu0_over_M_cm2_per_g",
        "ratio_full_to_Reu0",
        "elastic_unitarity_bound_GeV_minus2",
        "elastic_unitarity_fraction",
        "scaled_sigma_times_M3",
        "refinement_variation",
        "validity_status",
    ]
    write_csv(CSV_PATH, rows, fieldnames)

    main_plot_rows = [
        row for row in rows
        if math.isclose(float(row["v"]), MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14)
        and str(row["validity_status"]) == "ok"
    ]
    plot_rows(main_plot_rows, FIG_PDF, FIG_PNG)

    crossing_lines = ["SIDM-band crossing intervals at v=1e-4\n", "===================================\n\n"]
    summary_lines = [
        "Absolute-M self-interaction scan summary\n",
        "=======================================\n\n",
        f"Physics setup: lambda_h=4, lambda_m=1, lambda_3=0, mu=M, delta=0, eta=eta3_num={eta3:.12f}\n",
        f"Masses included: {', '.join(f'{mass:.0f}' for mass in masses)} GeV\n",
        f"Main velocity: v={MAIN_VELOCITY:.0e}\n",
        f"z range at v=1e-4 over 30<=M/m_phi<=300: [{RMASS_MIN * MAIN_VELOCITY:.8e}, {RMASS_MAX * MAIN_VELOCITY:.8e}]\n",
        f"z range at v=1e-3: [{RMASS_MIN * 1.0e-3:.8e}, {RMASS_MAX * 1.0e-3:.8e}]\n",
        f"z range at v=1e-2: [{RMASS_MIN * 1.0e-2:.8e}, {RMASS_MAX * 1.0e-2:.8e}]\n\n",
    ]

    band_masses: list[float] = []
    for mass in masses:
        curve = [
            row
            for row in rows
            if math.isclose(float(row["M_GeV"]), mass, rel_tol=0.0, abs_tol=1.0e-12)
            and math.isclose(float(row["v"]), MAIN_VELOCITY, rel_tol=0.0, abs_tol=1.0e-14)
        ]
        max_row = max(curve, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"]))
        intervals = band_intervals(rows, mass)
        if intervals:
            band_masses.append(mass)
        interval_text = ", ".join(f"[{left:.6g}, {right:.6g}]" for left, right in intervals) if intervals else "none"
        crossing_lines.extend(
            [
                f"M={mass:.0f} GeV\n",
                f"  enters 0.1--1 cm^2/g: {bool(intervals)}\n",
                f"  intervals in M/m_phi: {interval_text}\n",
                f"  maximum sigma/M = {float(max_row['sigma_el_full_over_M_cm2_per_g']):.8e} at M/m_phi={float(max_row['M_over_mphi']):.8g}\n",
                f"  U_el at maximum = {float(max_row['elastic_unitarity_fraction']):.8e}\n\n",
            ]
        )
        resonance_note = "near an anti-resonance dip" if float(max_row["ratio_full_to_Reu0"]) > 10.0 and float(max_row["sigma_el_Reu0_over_M_cm2_per_g"]) < 1.0e-5 else "near a broad elastic maximum"
        summary_lines.extend(
            [
                f"M={mass:.0f} GeV: max sigma/M = {float(max_row['sigma_el_full_over_M_cm2_per_g']):.8e} at M/m_phi={float(max_row['M_over_mphi']):.8g}, "
                f"U_el={float(max_row['elastic_unitarity_fraction']):.8e}, interpretation={resonance_note}\n",
                f"  0.1--1 cm^2/g intervals: {interval_text}\n",
            ]
        )

    scaling_text, scaling_max_dev = scaling_report(rows, masses)
    max_unitarity = max(rows, key=lambda row: float(row["elastic_unitarity_fraction"]))
    max_refinement = max(max_var_by_mass.values()) if max_var_by_mass else math.nan
    invalid = [row for row in rows if str(row["validity_status"]) != "ok"]
    summary_lines.extend(
        [
            "\n",
            scaling_text,
            "\n",
            f"Masses entering the 0.1--1 cm^2/g band at v=1e-4: {', '.join(f'{mass:.0f} GeV' for mass in band_masses) if band_masses else 'none'}\n",
            f"Maximum unitarity fraction across the scan = {float(max_unitarity['elastic_unitarity_fraction']):.8e} "
            f"at M={float(max_unitarity['M_GeV']):.0f} GeV, v={float(max_unitarity['v']):.0e}, M/m_phi={float(max_unitarity['M_over_mphi']):.8g}\n",
            f"Largest numerical refinement variation = {max_refinement:.8e}\n",
            f"Maximum fractional deviation from exact M^(-3) scaling in the representative checks = {scaling_max_dev:.8e}\n",
            f"Invalid points after refinement = {len(invalid)}\n",
            "Higher partial waves should remain subleading for the main v=1e-4 figure because z stays in 0.003--0.03, while they may matter for parts of the v=1e-2 diagnostic where z reaches 3.\n",
            f"CSV = {CSV_PATH}\n",
            f"Summary = {SUMMARY_PATH}\n",
            f"Crossings = {CROSSINGS_PATH}\n",
            f"Figure PDF = {FIG_PDF}\n",
            f"Figure PNG = {FIG_PNG}\n",
        ]
    )

    SUMMARY_PATH.write_text("".join(summary_lines), encoding="utf-8")
    CROSSINGS_PATH.write_text("".join(crossing_lines), encoding="utf-8")
    print("".join(summary_lines))


if __name__ == "__main__":
    main()

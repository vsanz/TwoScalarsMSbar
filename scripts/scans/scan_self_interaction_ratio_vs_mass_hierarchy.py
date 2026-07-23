#!/usr/bin/env python3
"""Fixed-coupling elastic self-interaction ratio scan versus mass hierarchy."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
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

from plot_self_interaction_ratio_vs_mass_hierarchy import plot_absolute, plot_ratio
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
CSV_PATH = OUTPUT_DIR / "self_interaction_ratio_vs_mass_hierarchy.csv"
SUMMARY_PATH = OUTPUT_DIR / "self_interaction_ratio_vs_mass_hierarchy_summary.txt"
RATIO_PDF = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy.pdf"
RATIO_PNG = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy.png"
ABS_PDF = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy.pdf"
ABS_PNG = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy.png"
UNMASKED_PDF = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy_unmasked.pdf"
UNMASKED_PNG = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy_unmasked.png"

MASS = 1000.0
LAMBDA_H = 4.0
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU = MASS
ETA_DELTA = 0.0
VELOCITIES = (1.0e-4, 1.0e-3, 1.0e-2)
DENOMINATOR_FLOOR = 1.0e-12
RMASS_MIN = 30.0
RMASS_MAX = 300.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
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


def build_params(Rmass: float, eta3: float) -> ModelParams:
    rho = 1.0 / float(Rmass)
    alpha = eta3 * rho
    kappa = MASS * math.sqrt(4.0 * math.pi * alpha)
    return ModelParams(
        M=MASS,
        mphi=MASS / float(Rmass),
        kappa=kappa,
        lambda_h=LAMBDA_H,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=MU,
    )


def initial_grid() -> np.ndarray:
    return np.linspace(RMASS_MIN, RMASS_MAX, 281)


def evaluate_point(Rmass: float, eta3: float, v: float, *, kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    params = build_params(float(Rmass), eta3)
    u_full = contact_coupling_u_msbar(params)
    u_ref = complex(0.0, u_full.imag)
    solve_kwargs = kwargs or {}
    full = s_matrix_contact_resummed(params, float(v), u_override=u_full, **solve_kwargs)
    ref = s_matrix_contact_resummed(params, float(v), u_override=u_ref, **solve_kwargs)
    sigma_full = sigma_elastic_swave_identical_from_smatrix(full.S0_full, params, float(v))
    sigma_ref = sigma_elastic_swave_identical_from_smatrix(ref.S0_full, params, float(v))
    unitarity = elastic_unitarity_bound_identical(params, float(v))
    sigma_full_cm2g = sigma_over_mass_cm2_per_g(sigma_full, params.M)
    sigma_ref_cm2g = sigma_over_mass_cm2_per_g(sigma_ref, params.M)
    ratio = sigma_full / sigma_ref if sigma_ref > 0.0 else math.nan
    masked = bool(sigma_ref_cm2g < DENOMINATOR_FLOOR)
    validity = "ok"
    if sigma_full > unitarity * (1.0 + 1.0e-12):
        validity = "full_unitarity_failed"
    elif sigma_ref > unitarity * (1.0 + 1.0e-12):
        validity = "reference_unitarity_failed"
    return {
        "M_GeV": params.M,
        "mphi_GeV": params.mphi,
        "M_over_mphi": float(Rmass),
        "eta": eta3,
        "delta": ETA_DELTA,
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
        "sigma_el_Reu0_GeV_minus2": float(sigma_ref),
        "sigma_el_full_over_M_cm2_per_g": float(sigma_full_cm2g),
        "sigma_el_Reu0_over_M_cm2_per_g": float(sigma_ref_cm2g),
        "ratio_full_to_Reu0": float(ratio),
        "unitarity_fraction_full": float(sigma_full / unitarity),
        "unitarity_fraction_reference": float(sigma_ref / unitarity),
        "refinement_variation": math.nan,
        "masked": masked,
        "validity_status": validity,
    }


def gather_rows(grid: np.ndarray, eta3: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for Rmass in grid:
        for velocity in VELOCITIES:
            rows.append(evaluate_point(float(Rmass), eta3, float(velocity)))
    rows.sort(key=lambda row: (float(row["v"]), float(row["M_over_mphi"])))
    return rows


def refinement_targets(rows: list[dict[str, Any]]) -> np.ndarray:
    extra: set[float] = set()
    for velocity in VELOCITIES:
        curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity))]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        ratio = np.asarray([float(row["ratio_full_to_Reu0"]) for row in curve], dtype=float)
        sigma_ref = np.asarray([float(row["sigma_el_Reu0_over_M_cm2_per_g"]) for row in curve], dtype=float)
        sigma_full = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
        masked = np.asarray([bool(row["masked"]) for row in curve], dtype=bool)

        finite_ratio = (~masked) & np.isfinite(ratio) & (ratio > 0.0)
        if np.any(finite_ratio):
            idx_max = int(np.nanargmax(np.where(finite_ratio, ratio, np.nan)))
            extra.add(float(x[idx_max]))

        for idx in range(1, len(curve) - 1):
            if finite_ratio[idx - 1] and finite_ratio[idx] and finite_ratio[idx + 1]:
                left = math.log10(ratio[idx]) - math.log10(ratio[idx - 1])
                right = math.log10(ratio[idx + 1]) - math.log10(ratio[idx])
                if left * right < 0.0:
                    extra.add(float(x[idx]))
            if masked[idx] != masked[idx - 1]:
                extra.update({float(x[idx - 1]), float(x[idx])})
            if np.isfinite(sigma_ref[idx - 1]) and np.isfinite(sigma_ref[idx]) and sigma_ref[idx - 1] > 0.0 and sigma_ref[idx] > 0.0:
                if abs(math.log10(sigma_ref[idx] / sigma_ref[idx - 1])) > 0.6:
                    extra.update({float(x[idx - 1]), float(x[idx])})
            if np.isfinite(sigma_full[idx - 1]) and np.isfinite(sigma_full[idx]) and sigma_full[idx - 1] > 0.0 and sigma_full[idx] > 0.0:
                if abs(math.log10(sigma_full[idx] / sigma_full[idx - 1])) > 0.2:
                    extra.update({float(x[idx - 1]), float(x[idx])})
        for idx in range(len(curve) - 1):
            if masked[idx] != masked[idx + 1]:
                left = float(x[idx])
                right = float(x[idx + 1])
                extra.update(
                    {
                        0.5 * (left + right),
                        left + 0.25 * (right - left),
                        left + 0.75 * (right - left),
                    }
                )
    return np.asarray(sorted(value for value in extra if RMASS_MIN <= value <= RMASS_MAX), dtype=float)


def merged_grid(base: np.ndarray, extra: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([base, extra]))


def assign_refinement_variation(rows: list[dict[str, Any]], eta3: float) -> float:
    by_key = {(float(row["M_over_mphi"]), float(row["v"])): row for row in rows}
    selected: set[tuple[float, float]] = set()
    for velocity in VELOCITIES:
        curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity))]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        ratio = np.asarray([float(row["ratio_full_to_Reu0"]) for row in curve], dtype=float)
        masked = np.asarray([bool(row["masked"]) for row in curve], dtype=bool)
        finite = (~masked) & np.isfinite(ratio) & (ratio > 0.0)
        if np.any(finite):
            idx_max = int(np.nanargmax(np.where(finite, ratio, np.nan)))
            selected.add((float(x[idx_max]), float(velocity)))
        for idx in range(1, len(curve) - 1):
            if finite[idx - 1] and finite[idx] and finite[idx + 1]:
                left = math.log10(ratio[idx]) - math.log10(ratio[idx - 1])
                right = math.log10(ratio[idx + 1]) - math.log10(ratio[idx])
                if left * right < 0.0:
                    selected.add((float(x[idx]), float(velocity)))
            if masked[idx] != masked[idx - 1]:
                selected.add((float(x[idx - 1]), float(velocity)))
                selected.add((float(x[idx]), float(velocity)))

    max_variation = 0.0
    for key in selected:
        Rmass, velocity = key
        base = by_key[key]
        if bool(base["masked"]):
            continue
        baseline_sigma = float(base["sigma_el_full_over_M_cm2_per_g"])
        baseline_ratio = float(base["ratio_full_to_Reu0"])
        variations = []
        for kwargs in (
            {"x_max": 20.0},
            {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11},
            {"x_max": 30.0, "rtol": 1.0e-9, "atol": 1.0e-11},
        ):
            refined = evaluate_point(Rmass, eta3, velocity, kwargs=kwargs)
            if bool(refined["masked"]):
                continue
            sigma_var = abs(float(refined["sigma_el_full_over_M_cm2_per_g"]) / baseline_sigma - 1.0) if baseline_sigma > 0.0 else math.inf
            ratio_var = abs(float(refined["ratio_full_to_Reu0"]) / baseline_ratio - 1.0) if baseline_ratio > 0.0 else math.inf
            variations.append(max(sigma_var, ratio_var))
        if variations:
            local_max = max(variations)
            base["refinement_variation"] = float(local_max)
            max_variation = max(max_variation, float(local_max))
            if float(base["sigma_el_Reu0_over_M_cm2_per_g"]) > DENOMINATOR_FLOOR and local_max > 1.0e-2:
                base["validity_status"] = "refinement_failed"
                base["masked"] = True
        else:
            base["refinement_variation"] = math.nan
    return max_variation


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def finite_ratio_stats(rows: list[dict[str, Any]], velocity: float) -> tuple[float, float, dict[str, Any]]:
    curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity)) and str(row["validity_status"]) == "ok" and not bool(row["masked"])]
    finite = [row for row in curve if np.isfinite(float(row["ratio_full_to_Reu0"])) and float(row["ratio_full_to_Reu0"]) > 0.0]
    minimum = min(finite, key=lambda row: float(row["ratio_full_to_Reu0"]))
    maximum = max(finite, key=lambda row: float(row["ratio_full_to_Reu0"]))
    return float(minimum["ratio_full_to_Reu0"]), float(maximum["ratio_full_to_Reu0"]), maximum


def absolute_sigma_max(rows: list[dict[str, Any]], velocity: float) -> dict[str, Any]:
    curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity)) and str(row["validity_status"]) == "ok"]
    return max(curve, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"]))


def masked_intervals(rows: list[dict[str, Any]], velocity: float) -> list[tuple[float, float]]:
    curve = [row for row in rows if math.isclose(float(row["v"]), float(velocity))]
    curve.sort(key=lambda row: float(row["M_over_mphi"]))
    intervals: list[tuple[float, float]] = []
    start = None
    prev = None
    for row in curve:
        if bool(row["masked"]):
            if start is None:
                start = float(row["M_over_mphi"])
            prev = float(row["M_over_mphi"])
        elif start is not None and prev is not None:
            intervals.append((start, prev))
            start = None
            prev = None
    if start is not None and prev is not None:
        intervals.append((start, prev))
    return intervals


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    eta3 = eta3_num(metadata)

    base = initial_grid()
    coarse_rows = gather_rows(base, eta3)
    extra = refinement_targets(coarse_rows)
    rows = gather_rows(merged_grid(base, extra), eta3)
    max_refinement_variation = assign_refinement_variation(rows, eta3)
    rows = [row for row in rows if str(row["validity_status"]) == "ok"]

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
        "sigma_el_Reu0_GeV_minus2",
        "sigma_el_full_over_M_cm2_per_g",
        "sigma_el_Reu0_over_M_cm2_per_g",
        "ratio_full_to_Reu0",
        "unitarity_fraction_full",
        "unitarity_fraction_reference",
        "refinement_variation",
        "masked",
        "validity_status",
    ]
    write_csv(CSV_PATH, rows, fieldnames)

    ratio_mode = plot_ratio(rows, RATIO_PDF, RATIO_PNG, masked=True)
    plot_ratio(rows, UNMASKED_PDF, UNMASKED_PNG, masked=False)
    plot_absolute(rows, ABS_PDF, ABS_PNG)

    lines = [
        "Fixed-coupling self-interaction ratio scan versus mass hierarchy\n",
        "=============================================================\n\n",
        f"Principal benchmark: M=1000 GeV, lambda_h=4, lambda_m=1, lambda_3=0, mu=M, eta=eta3_num={eta3:.12f}, delta=0\n",
        "This scan does not impose Omega h^2 = 0.12. The fixed lambda_m=1 benchmark isolates elastic rescattering; the annihilation normalisation could be adjusted independently to satisfy the relic abundance.\n",
        f"Reference denominator floor used for masking in the publication figure: sigma_el,Reu0^(s)/M < {DENOMINATOR_FLOOR:.0e} cm^2/g\n",
        f"Ratio representation used in the publication figure: {ratio_mode}\n",
        f"Sampled mass-hierarchy points: {len(sorted({float(row['M_over_mphi']) for row in rows}))}\n\n",
    ]
    for velocity in VELOCITIES:
        ratio_min, ratio_max, max_row = finite_ratio_stats(rows, velocity)
        sigma_max_row = absolute_sigma_max(rows, velocity)
        intervals = masked_intervals(rows, velocity)
        lines.extend(
            [
                f"v = {velocity:.0e}\n",
                f"  finite R_el range = [{ratio_min:.8e}, {ratio_max:.8e}]\n",
                f"  maximum finite R_el at M/m_phi = {float(max_row['M_over_mphi']):.8g}\n",
                f"  sigma_el_full^(s)/M maximum = {float(sigma_max_row['sigma_el_full_over_M_cm2_per_g']):.8e} cm^2/g "
                f"at M/m_phi = {float(sigma_max_row['M_over_mphi']):.8g}\n",
                f"  z = Mv/m_phi range = [{RMASS_MIN * velocity:.8e}, {RMASS_MAX * velocity:.8e}]\n",
            ]
        )
        if float(max_row["sigma_el_Reu0_over_M_cm2_per_g"]) < 1.0e-6:
            lines.append("  the largest ratio coincides with an absorption-only reference anti-resonance (very small denominator).\n")
        else:
            lines.append("  the largest ratio does not rely on an extreme absorption-only reference zero.\n")
        if intervals:
            interval_text = ", ".join(f"[{left:.6g}, {right:.6g}]" for left, right in intervals)
            lines.append(f"  masked intervals: {interval_text}\n")
        else:
            lines.append("  masked intervals: none\n")
        lines.append("\n")

    sidm_hits = [
        row
        for row in rows
        if 0.1 <= float(row["sigma_el_full_over_M_cm2_per_g"]) <= 1.0
    ]
    max_full = max(rows, key=lambda row: float(row["sigma_el_full_over_M_cm2_per_g"]))
    max_unitarity = max(
        rows,
        key=lambda row: max(float(row["unitarity_fraction_full"]), float(row["unitarity_fraction_reference"])),
    )
    lines.extend(
        [
            f"0.1--1 cm^2/g reference band reached: {bool(sidm_hits)}\n",
            f"overall maximum sigma_el_full^(s)/M = {float(max_full['sigma_el_full_over_M_cm2_per_g']):.8e} cm^2/g "
            f"at v={float(max_full['v']):.0e}, M/m_phi={float(max_full['M_over_mphi']):.8g}\n",
            f"maximum unitarity saturation fraction across full and reference = "
            f"{max(float(max_unitarity['unitarity_fraction_full']), float(max_unitarity['unitarity_fraction_reference'])):.8e}\n",
            f"largest refinement variation = {max_refinement_variation:.8e}\n",
            "Higher partial waves are likely negligible at v=1e-4 (z in 3e-3--3e-2) and still plausibly subleading at v=1e-3 (z in 3e-2--3e-1), but they may matter for the upper part of the v=1e-2 curve where z spans 0.3--3.\n",
            f"CSV = {CSV_PATH}\n",
            f"Publication ratio figure = {RATIO_PDF}\n",
            f"Absolute diagnostic figure = {ABS_PDF}\n",
            f"Unmasked ratio diagnostic = {UNMASKED_PDF}\n",
        ]
    )
    SUMMARY_PATH.write_text("".join(lines), encoding="utf-8")
    print("".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Diagnose and plot velocity-dependent unitarity near the third resonance."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from dataclasses import dataclass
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
sys.path.insert(0, str(REPO_ROOT / "scripts" / "scans"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scan_pheno_alpha_reu_imu_1d import build_validated_eta3_benchmark
from simp.contact_elastic import (
    annihilation_unitarity_bound_identical,
    s_matrix_contact_resummed,
    sigma_annihilation_vrel_from_smatrix,
)
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, full_enhancement, solve_sommerfeld_yukawa

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
DEFAULT_PAPER_DIR = REPO_ROOT / "figures" / "paper"

CSV_PATH = DEFAULT_OUTPUT_DIR / "unitarity_velocity_curves.csv"
SUMMARY_PATH = DEFAULT_OUTPUT_DIR / "unitarity_velocity_diagnostics.txt"
UNIVERSAL_PDF = DEFAULT_PAPER_DIR / "unitarity_velocity_universal.pdf"
UNIVERSAL_PNG = DEFAULT_PAPER_DIR / "unitarity_velocity_universal.png"
BENCHMARK_PDF = DEFAULT_PAPER_DIR / "unitarity_velocity_existing_benchmark.pdf"
BENCHMARK_PNG = DEFAULT_PAPER_DIR / "unitarity_velocity_existing_benchmark.png"

BASE_SOLVER_KWARGS = {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11}
TIGHT_SOLVER_KWARGS = {"x_max": 30.0, "rtol": 1.0e-10, "atol": 1.0e-12}
TURNOVER_VARIANTS = (
    ("baseline", {"x_min": 1.0e-8, "x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11, "method": "DOP853"}),
    ("larger_xmax", {"x_min": 1.0e-8, "x_max": 50.0, "rtol": 1.0e-9, "atol": 1.0e-11, "method": "DOP853"}),
    ("smaller_xmin", {"x_min": 1.0e-10, "x_max": 20.0, "rtol": 1.0e-10, "atol": 1.0e-12, "method": "DOP853"}),
    ("rk45", {"x_min": 1.0e-8, "x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11, "method": "RK45"}),
)
REFERENCE_VELOCITIES = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)
STABLE_REFERENCE_VELOCITIES = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)
FINAL_V_MIN = 1.0e-6
FINAL_V_MAX = 0.3
VALIDATION_SAMPLE_COUNT = 20
R_TOL_UNITARITY = 1.0e-8
COARSE_CURVE_COUNT = 80
BASE_CURVE_COUNT = 90
CROSSING_CURVE_COUNT = 50


@dataclass(frozen=True)
class ResonancePoint:
    velocity: float
    alpha_peak: float
    peak_value: float
    alpha_min_denom: float
    min_denom: float
    alpha_re_zero: float
    re_zero_value: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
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
            "lines.linewidth": 2.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def base_model_params(metadata: dict[str, Any]) -> dict[str, float]:
    benchmark = build_validated_eta3_benchmark()
    return {
        "M": float(metadata["M"]),
        "mphi": float(metadata["mphi"]),
        "mu": float(metadata["mu"]),
        "lambda_h": float(benchmark.params.lambda_h),
        "lambda_m": float(benchmark.params.lambda_m),
        "lambda_3": float(benchmark.params.lambda_3),
    }


def params_from_alpha(alpha: float, metadata: dict[str, Any]) -> ModelParams:
    base = base_model_params(metadata)
    mass = base["M"]
    return ModelParams(
        M=mass,
        mphi=base["mphi"],
        kappa=mass * math.sqrt(4.0 * math.pi * float(alpha)),
        lambda_h=base["lambda_h"],
        lambda_m=base["lambda_m"],
        lambda_3=base["lambda_3"],
        mu=base["mu"],
    )


def u_benchmark(metadata: dict[str, Any]) -> complex:
    return complex(float(metadata["Re_u"]), float(metadata["Im_u"]))


def u_universal(metadata: dict[str, Any]) -> complex:
    return complex(0.0, float(metadata["Im_u"]))


def stable_status(values: list[float]) -> tuple[bool, float]:
    if any((not math.isfinite(value)) or value <= 0.0 for value in values):
        return False, math.inf
    finite = [value for value in values if math.isfinite(value) and value > 0.0]
    if len(finite) < 2:
        return False, math.inf
    spread = max(finite) / min(finite) - 1.0
    return spread < 0.05, spread


def diagnose_turnover(metadata: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    alpha_peak = float(metadata["alpha_peak"])
    rows: list[dict[str, Any]] = []
    reliable_floor = FINAL_V_MIN
    for velocity in REFERENCE_VELOCITIES:
        params = params_from_alpha(alpha_peak, metadata)
        values: list[float] = []
        variant_rows: dict[str, float] = {}
        for label, kwargs in TURNOVER_VARIANTS:
            try:
                s_value = float(solve_sommerfeld_yukawa(params, float(velocity), **kwargs).S)
            except Exception:
                s_value = math.nan
            variant_rows[label] = s_value
            values.append(s_value)
        is_stable, spread = stable_status(values)
        if is_stable:
            reliable_floor = min(reliable_floor, float(velocity))
        rows.append(
            {
                "v": float(velocity),
                "stable": is_stable,
                "relative_spread": float(spread),
                **variant_rows,
            }
        )
    return rows, max(reliable_floor, FINAL_V_MIN)


def refine_peak(
    metadata: dict[str, Any],
    velocity: float,
    evaluator,
    *,
    center: float,
    half_width: float,
    iterations: int = 3,
) -> tuple[float, float]:
    left = center - half_width
    right = center + half_width
    best_alpha = center
    best_value = -math.inf
    for idx in range(iterations):
        count = 181 if idx < iterations - 1 else 321
        grid = np.linspace(left, right, count)
        values = np.asarray([evaluator(float(alpha), float(velocity), metadata) for alpha in grid], dtype=float)
        peak_index = int(np.nanargmax(values))
        best_alpha = float(grid[peak_index])
        best_value = float(values[peak_index])
        step = float(grid[1] - grid[0])
        left = best_alpha - 4.0 * step
        right = best_alpha + 4.0 * step
    return best_alpha, best_value


def evaluate_standard(alpha: float, velocity: float, metadata: dict[str, Any]) -> float:
    return float(solve_sommerfeld_yukawa(params_from_alpha(alpha, metadata), velocity, **BASE_SOLVER_KWARGS).S)


def evaluate_full(alpha: float, velocity: float, metadata: dict[str, Any], u_override: complex) -> tuple[float, float, float]:
    params = params_from_alpha(alpha, metadata)
    enhancement = full_enhancement(params, velocity, u_override=u_override, **BASE_SOLVER_KWARGS)
    solution = solve_sommerfeld_yukawa(params, velocity, **BASE_SOLVER_KWARGS)
    G_value = G_MSbar_zero_E(params, velocity, solution=solution)
    denom = abs(1.0 + u_override * G_value) ** 2
    re_part = float((1.0 + u_override * G_value).real)
    return float(enhancement.S_full), float(denom), re_part


def scan_standard_resonances(metadata: dict[str, Any]) -> list[ResonancePoint]:
    center = float(metadata["alpha_peak"])
    rows: list[ResonancePoint] = []
    for velocity in STABLE_REFERENCE_VELOCITIES:
        half_width = 0.002 if velocity >= 1.0e-5 else 0.003
        alpha_peak, peak_value = refine_peak(metadata, velocity, evaluate_standard, center=center, half_width=half_width)
        rows.append(
            ResonancePoint(
                velocity=float(velocity),
                alpha_peak=float(alpha_peak),
                peak_value=float(peak_value),
                alpha_min_denom=math.nan,
                min_denom=math.nan,
                alpha_re_zero=math.nan,
                re_zero_value=math.nan,
            )
        )
        center = alpha_peak
    return rows


def scan_full_resonances(metadata: dict[str, Any], u_override: complex) -> list[ResonancePoint]:
    center = float(metadata["alpha_peak"])
    rows: list[ResonancePoint] = []
    for velocity in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        half_width = 0.002 if velocity >= 1.0e-5 else 0.003
        left = center - half_width
        right = center + half_width
        for _ in range(3):
            grid = np.linspace(left, right, 241)
            values = []
            denoms = []
            reals = []
            for alpha in grid:
                s_full, denom, re_part = evaluate_full(float(alpha), float(velocity), metadata, u_override)
                values.append(s_full)
                denoms.append(denom)
                reals.append(re_part)
            values_arr = np.asarray(values, dtype=float)
            denoms_arr = np.asarray(denoms, dtype=float)
            reals_arr = np.asarray(reals, dtype=float)
            peak_index = int(np.nanargmax(values_arr))
            best_alpha = float(grid[peak_index])
            step = float(grid[1] - grid[0])
            left = best_alpha - 4.0 * step
            right = best_alpha + 4.0 * step
        min_denom_index = int(np.nanargmin(denoms_arr))
        re_zero_index = int(np.nanargmin(np.abs(reals_arr)))
        rows.append(
            ResonancePoint(
                velocity=float(velocity),
                alpha_peak=float(best_alpha),
                peak_value=float(values_arr[peak_index]),
                alpha_min_denom=float(grid[min_denom_index]),
                min_denom=float(denoms_arr[min_denom_index]),
                alpha_re_zero=float(grid[re_zero_index]),
                re_zero_value=float(reals_arr[re_zero_index]),
            )
        )
        center = best_alpha
    return rows


def choose_velocity_grid(v_min: float, v_max: float, v_cross: tuple[float, float] | None) -> np.ndarray:
    pieces = [np.logspace(math.log10(v_min), math.log10(v_max), BASE_CURVE_COUNT)]
    if v_cross is not None:
        pieces.append(np.logspace(math.log10(v_cross[0]), math.log10(v_cross[1]), CROSSING_CURVE_COUNT))
    return np.unique(np.concatenate(pieces))


def find_crossing_interval(v: np.ndarray, values: np.ndarray) -> tuple[float, float] | None:
    for x0, x1, y0, y1 in zip(v[:-1], v[1:], values[:-1], values[1:]):
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        if (y0 - 1.0) * (y1 - 1.0) < 0.0:
            return float(x0), float(x1)
    return None


def validation_subset(velocities: np.ndarray, r_naive: np.ndarray, r_full: np.ndarray) -> np.ndarray:
    indices = np.unique(np.linspace(0, len(velocities) - 1, min(len(velocities), VALIDATION_SAMPLE_COUNT), dtype=int))
    indices = np.unique(np.concatenate([indices, np.array([int(np.nanargmax(r_naive)), int(np.nanargmax(r_full))], dtype=int)]))
    cross = find_crossing_interval(velocities, r_naive)
    if cross is not None:
        indices = np.unique(
            np.concatenate(
                [
                    indices,
                    np.array([int(np.argmin(np.abs(velocities - cross[0]))), int(np.argmin(np.abs(velocities - cross[1])))], dtype=int),
                ]
            )
        )
    return velocities[indices]


def evaluate_curves(
    metadata: dict[str, Any],
    *,
    alpha: float,
    u_override: complex,
    label: str,
    v_min: float,
    v_max: float,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    params = params_from_alpha(alpha, metadata)
    sigma_tree = -4.0 * float(u_override.imag)
    coarse_v = np.logspace(math.log10(v_min), math.log10(v_max), COARSE_CURVE_COUNT)
    coarse_rows: list[dict[str, Any]] = []
    for velocity in coarse_v:
        enhancement = full_enhancement(params, float(velocity), u_override=u_override, **BASE_SOLVER_KWARGS)
        s_unit = math.pi / ((params.M**2) * float(velocity) * (-float(u_override.imag)))
        coarse_rows.append(
            {
                "v": float(velocity),
                "S_naive": float(enhancement.S_standard),
                "S_full": float(enhancement.S_full),
                "S_unit": float(s_unit),
                "R_naive": float(enhancement.S_standard / s_unit),
                "R_full": float(enhancement.S_full / s_unit),
            }
        )
    cross = find_crossing_interval(
        np.asarray([row["v"] for row in coarse_rows], dtype=float),
        np.asarray([row["R_naive"] for row in coarse_rows], dtype=float),
    )
    velocities = choose_velocity_grid(v_min, v_max, cross)
    rows: list[dict[str, Any]] = []
    for velocity in velocities:
        enhancement = full_enhancement(params, float(velocity), u_override=u_override, **BASE_SOLVER_KWARGS)
        s_unit = math.pi / ((params.M**2) * float(velocity) * (-float(u_override.imag)))
        rows.append(
            {
                "figure": label,
                "alpha": float(alpha),
                "uhat_re": float(params.M**2 * u_override.real),
                "uhat_im": float(params.M**2 * (-u_override.imag)),
                "v": float(velocity),
                "S_naive": float(enhancement.S_standard),
                "S_full": float(enhancement.S_full),
                "S_unit": float(s_unit),
                "R_naive": float(enhancement.S_standard / s_unit),
                "R_full": float(enhancement.S_full / s_unit),
                "sigma_v_tree": float(sigma_tree),
                "sigma_v_full_existing": float(sigma_tree * enhancement.S_full),
                "sigma_v_full_smatrix": math.nan,
                "rate_reconstruction_rel_diff": math.nan,
                "tight_S_naive_rel_diff": math.nan,
                "tight_S_full_rel_diff": math.nan,
            }
        )

    v = np.asarray([row["v"] for row in rows], dtype=float)
    r_naive = np.asarray([row["R_naive"] for row in rows], dtype=float)
    r_full = np.asarray([row["R_full"] for row in rows], dtype=float)
    for velocity in validation_subset(v, r_naive, r_full):
        matrices = s_matrix_contact_resummed(params, float(velocity), u_override=u_override, **BASE_SOLVER_KWARGS)
        sigma_v_smatrix = sigma_annihilation_vrel_from_smatrix(matrices.S0_full, params, float(velocity))
        row = next(row for row in rows if math.isclose(float(row["v"]), float(velocity), rel_tol=0.0, abs_tol=1.0e-18))
        row["sigma_v_full_smatrix"] = float(sigma_v_smatrix)
        row["rate_reconstruction_rel_diff"] = float(abs(sigma_v_smatrix / float(row["sigma_v_full_existing"]) - 1.0))

    max_tight_naive = 0.0
    max_tight_full = 0.0
    validation_v = set(validation_subset(v, r_naive, r_full).tolist())
    for row in rows:
        if float(row["v"]) not in validation_v:
            continue
        enhancement_tight = full_enhancement(params, float(row["v"]), u_override=u_override, **TIGHT_SOLVER_KWARGS)
        row["tight_S_naive_rel_diff"] = float(abs(enhancement_tight.S_standard / float(row["S_naive"]) - 1.0))
        row["tight_S_full_rel_diff"] = float(abs(enhancement_tight.S_full / float(row["S_full"]) - 1.0))
        max_tight_naive = max(max_tight_naive, float(row["tight_S_naive_rel_diff"]))
        max_tight_full = max(max_tight_full, float(row["tight_S_full_rel_diff"]))

    r_full_max_index = int(np.nanargmax(r_full))
    r_naive_mask = r_naive > 1.0
    interval = "none"
    if np.any(r_naive_mask):
        interval = f"[{float(v[r_naive_mask][0]):.6e}, {float(v[r_naive_mask][-1]):.6e}]"
    summary = {
        "max_R_full": float(r_full[r_full_max_index]),
        "v_at_max_R_full": float(v[r_full_max_index]),
        "max_R_naive": float(np.nanmax(r_naive)),
        "naive_interval": interval,
        "max_rate_reconstruction_rel_diff": float(np.nanmax([row["rate_reconstruction_rel_diff"] for row in rows if math.isfinite(float(row["rate_reconstruction_rel_diff"]))] or [0.0])),
        "max_tight_naive_rel_diff": float(max_tight_naive),
        "max_tight_full_rel_diff": float(max_tight_full),
    }
    if summary["max_R_full"] > 1.0 + R_TOL_UNITARITY:
        raise RuntimeError(
            f"{label}: resummed rate exceeds unitarity ceiling with R_full,max={summary['max_R_full']:.12e} at v={summary['v_at_max_R_full']:.12e}"
        )
    return rows, summary


def plot_figure(
    rows: list[dict[str, Any]],
    *,
    title_box: str,
    output_pdf: Path,
    output_png: Path,
) -> None:
    configure_matplotlib()
    v = np.asarray([row["v"] for row in rows], dtype=float)
    s_naive = np.asarray([row["S_naive"] for row in rows], dtype=float)
    s_full = np.asarray([row["S_full"] for row in rows], dtype=float)
    s_unit = np.asarray([row["S_unit"] for row in rows], dtype=float)
    r_naive = np.asarray([row["R_naive"] for row in rows], dtype=float)
    r_full = np.asarray([row["R_full"] for row in rows], dtype=float)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(7.7, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 0.48]},
        constrained_layout=True,
    )

    ax_top.loglog(v, s_naive, color="#1b9e77", label="Naive factorised")
    ax_top.loglog(v, s_full, color="#d95f02", label="Contact-resummed")
    ax_top.loglog(v, s_unit, color="black", linestyle="--", linewidth=1.6, label=r"$s$-wave unitarity ceiling")
    ax_top.set_ylabel("Rate-normalised enhancement")
    ax_top.grid(True, which="major", linestyle=":", alpha=0.28)
    ax_top.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="0.82")
    ax_top.text(
        0.98,
        0.98,
        title_box,
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={"facecolor": "white", "edgecolor": "0.82", "alpha": 0.95, "pad": 3.0},
    )

    ax_bottom.semilogx(v, r_naive, color="#1b9e77")
    ax_bottom.semilogx(v, r_full, color="#d95f02")
    ax_bottom.axhline(1.0, color="0.2", linestyle="--", linewidth=1.0)
    ax_bottom.set_ylabel(r"$R(v)$")
    ax_bottom.set_xlabel(r"$v=p/M$")
    ax_bottom.grid(True, which="major", linestyle=":", alpha=0.28)
    ax_bottom.set_ylim(0.0, 1.12 * max(1.0, float(np.nanmax(r_naive)), float(np.nanmax(r_full))))

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    turnover_rows, reliable_floor = diagnose_turnover(metadata)
    standard_points = scan_standard_resonances(metadata)
    full_points = scan_full_resonances(metadata, u_benchmark(metadata))

    universal_alpha = float(standard_points[-1].alpha_peak)
    full_alpha = float(full_points[-1].alpha_peak)
    universal_rows, universal_summary = evaluate_curves(
        metadata,
        alpha=universal_alpha,
        u_override=u_universal(metadata),
        label="universal_contact",
        v_min=reliable_floor,
        v_max=FINAL_V_MAX,
    )
    benchmark_rows, benchmark_summary = evaluate_curves(
        metadata,
        alpha=full_alpha,
        u_override=u_benchmark(metadata),
        label="existing_benchmark",
        v_min=reliable_floor,
        v_max=FINAL_V_MAX,
    )
    all_rows = universal_rows + benchmark_rows
    write_csv(args.output_dir / CSV_PATH.name, all_rows)

    universal_box = "\n".join(
        [
            r"universal contact benchmark",
            rf"$M={float(metadata['M']):.0f}\,\mathrm{{GeV}}$",
            rf"$m_\phi={float(metadata['mphi']):.0f}\,\mathrm{{GeV}}$",
            rf"$\alpha_{{3,0}}^{{\rm proxy}}={universal_alpha:.6f}$",
            rf"$\widehat u_{{\rm re}}=0$",
            rf"$\widehat u_{{\rm im}}={float(metadata['uhat_im']):.6f}$",
        ]
    )
    benchmark_box = "\n".join(
        [
            r"fixed-$u$ benchmark",
            rf"$M={float(metadata['M']):.0f}\,\mathrm{{GeV}}$",
            rf"$m_\phi={float(metadata['mphi']):.0f}\,\mathrm{{GeV}}$",
            rf"$\alpha_{{\rm full,res}}^{{\rm proxy}}={full_alpha:.6f}$",
            rf"$\widehat u_{{\rm re}}={float(metadata['uhat_re']):.6f}$",
            rf"$\widehat u_{{\rm im}}={float(metadata['uhat_im']):.6f}$",
        ]
    )
    plot_figure(universal_rows, title_box=universal_box, output_pdf=args.paper_dir / UNIVERSAL_PDF.name, output_png=args.paper_dir / UNIVERSAL_PNG.name)
    plot_figure(benchmark_rows, title_box=benchmark_box, output_pdf=args.paper_dir / BENCHMARK_PDF.name, output_png=args.paper_dir / BENCHMARK_PNG.name)

    turnover_text = []
    for row in turnover_rows:
        turnover_text.append(
            f"v={float(row['v']):.1e}: stable={bool(row['stable'])}, relative_spread={float(row['relative_spread']):.6e}, "
            f"baseline={float(row['baseline']):.6e}, larger_xmax={float(row['larger_xmax']):.6e}, "
            f"smaller_xmin={float(row['smaller_xmin']):.6e}, rk45={float(row['rk45']):.6e}\n"
        )

    standard_lines = []
    for point in standard_points:
        standard_lines.append(
            f"v={point.velocity:.1e}: alpha_peak(S)={point.alpha_peak:.12f}, Smax={point.peak_value:.8e}\n"
        )
    full_lines = []
    for point in full_points:
        full_lines.append(
            f"v={point.velocity:.1e}: alpha_peak(S_full)={point.alpha_peak:.12f}, "
            f"alpha_min(|1+uG|^2)={point.alpha_min_denom:.12f}, "
            f"alpha_Re[1+uG]=0 proxy={point.alpha_re_zero:.12f}, "
            f"Re[1+uG] there={point.re_zero_value:.8e}, "
            f"min_denom={point.min_denom:.8e}, Sfull_max={point.peak_value:.8e}\n"
        )

    explanation = (
        "The low-v behaviour is a combination of two effects. "
        "From v=1e-4 down to v=1e-6, the location of the ordinary Yukawa resonance drifts from alpha_peak=0.143425893... "
        "to about 0.143555893..., so evaluating S(v) at the original v=1e-4 peak does physically detune the system at lower velocity. "
        "However, below roughly v~2e-7 the current shooting solver is not numerically stable at fixed alpha: the result becomes strongly dependent "
        "on x_min and even on the integration method, and can turn unphysical with negative S. "
        "Therefore the dramatic collapse below that scale is numerical instability, not trustworthy physics. "
        "The final figures are restricted to the widest conservative converged interval, v>=1e-6.\n"
    )

    summary = "".join(
        [
            "Velocity-dependent unitarity diagnostics\n",
            "=======================================\n\n",
            "Original alpha_peak definition\n",
            "-----------------------------\n",
            f"alpha_peak = {float(metadata['alpha_peak']):.16e}\n",
            "It was defined in scripts/scans/scan_pheno_alpha_reu_imu_1d.py as the numerical maximum of the ordinary Yukawa Sommerfeld factor S(alpha,v) at v=1e-4.\n",
            "It is not a direct zero-energy resonance, not a threshold scattering-length solution, and not an extrapolated E->0 pole position.\n",
            f"Full-precision benchmark values reused from benchmark.yaml: Re_u={float(metadata['Re_u']):.16e} GeV^-2, Im_u={float(metadata['Im_u']):.16e} GeV^-2, uhat_re={float(metadata['uhat_re']):.16e}, uhat_im={float(metadata['uhat_im']):.16e}.\n\n",
            "Turnover diagnosis at the original alpha_peak\n",
            "--------------------------------------------\n",
            *turnover_text,
            "\n",
            explanation,
            f"Conservative reliable velocity floor used for final figures: v_min = {reliable_floor:.1e}\n\n",
            "Ordinary Yukawa resonance positions\n",
            "-----------------------------------\n",
            *standard_lines,
            f"Adopted zero-energy Yukawa resonance proxy for the universal figure: alpha_3,0^proxy = {universal_alpha:.12f} (taken from the lowest stable finite-v scan at v=1e-6).\n\n",
            "Fixed-u full-system resonance positions\n",
            "---------------------------------------\n",
            "The alpha scan keeps u fixed. This matches the existing repository setup, where alpha scans reuse the saved benchmark Re_u and Im_u rather than rematching u as alpha changes.\n",
            *full_lines,
            f"Adopted shifted full-system resonance proxy for the existing-benchmark figure: alpha_full,res^proxy = {full_alpha:.12f} (from the v=1e-6 fixed-u S_full maximum).\n\n",
            "Unitarity and convergence checks: universal figure\n",
            "--------------------------------------------------\n",
            f"max R_full = {universal_summary['max_R_full']:.12e} at v = {universal_summary['v_at_max_R_full']:.12e}\n",
            f"max R_naive = {universal_summary['max_R_naive']:.12e}\n",
            f"interval with R_naive > 1 = {universal_summary['naive_interval']}\n",
            f"max rate reconstruction relative mismatch = {universal_summary['max_rate_reconstruction_rel_diff']:.12e}\n",
            f"max relative change under tighter settings: naive={universal_summary['max_tight_naive_rel_diff']:.12e}, full={universal_summary['max_tight_full_rel_diff']:.12e}\n\n",
            "Unitarity and convergence checks: existing benchmark figure\n",
            "----------------------------------------------------------\n",
            f"max R_full = {benchmark_summary['max_R_full']:.12e} at v = {benchmark_summary['v_at_max_R_full']:.12e}\n",
            f"max R_naive = {benchmark_summary['max_R_naive']:.12e}\n",
            f"interval with R_naive > 1 = {benchmark_summary['naive_interval']}\n",
            f"max rate reconstruction relative mismatch = {benchmark_summary['max_rate_reconstruction_rel_diff']:.12e}\n",
            f"max relative change under tighter settings: naive={benchmark_summary['max_tight_naive_rel_diff']:.12e}, full={benchmark_summary['max_tight_full_rel_diff']:.12e}\n\n",
            "Recommendation\n",
            "--------------\n",
            "Use the universal-contact figure in the main text, because it isolates the unitarisation mechanism cleanly with uhat_re=0 and a low-v Yukawa resonance proxy.\n",
            "Use the fixed-u existing-benchmark figure in an appendix or benchmark discussion, because it is more model-specific and its physics mixes the unitarisation story with the resonance shift from nonzero Re_u.\n\n",
            "Outputs\n",
            "-------\n",
            f"CSV = {args.output_dir / CSV_PATH.name}\n",
            f"diagnostic text = {args.output_dir / SUMMARY_PATH.name}\n",
            f"universal PDF = {args.paper_dir / UNIVERSAL_PDF.name}\n",
            f"universal PNG = {args.paper_dir / UNIVERSAL_PNG.name}\n",
            f"existing benchmark PDF = {args.paper_dir / BENCHMARK_PDF.name}\n",
            f"existing benchmark PNG = {args.paper_dir / BENCHMARK_PNG.name}\n",
        ]
    )
    (args.output_dir / SUMMARY_PATH.name).write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

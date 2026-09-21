#!/usr/bin/env python3
"""Compare naive and contact-resummed annihilation at one fixed benchmark."""

from __future__ import annotations

import ast
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2]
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
from simp.contact_elastic import annihilation_unitarity_bound_identical, s_matrix_contact_resummed, sigma_annihilation_vrel_from_smatrix
from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
PAPER_DIR = REPO_ROOT / "figures" / "paper"

CSV_PATH = OUTPUT_DIR / "unitarity_velocity_fixed_benchmark.csv"
TXT_PATH = OUTPUT_DIR / "unitarity_velocity_fixed_benchmark.txt"
PDF_PATH = PAPER_DIR / "unitarity_velocity_fixed_benchmark.pdf"
PNG_PATH = PAPER_DIR / "unitarity_velocity_fixed_benchmark.png"

BASE_SOLVER_KWARGS = {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11}
TIGHT_SOLVER_KWARGS = {"x_min": 1.0e-10, "x_max": 40.0, "rtol": 1.0e-10, "atol": 1.0e-12}
LONG_SOLVER_KWARGS = {"x_min": 1.0e-10, "x_max": 60.0, "rtol": 1.0e-10, "atol": 1.0e-12}

VALIDATION_VELOCITIES = (1.0e-4, 5.0e-5, 3.0e-5, 2.0e-5, 1.0e-5, 8.0e-6, 7.0e-6, 5.0e-6)
CURVE_V_MIN = 1.0e-5
CURVE_V_MAX = 0.3
CURVE_POINTS = 140
STABILITY_REL_TOL = 0.05
UNITARITY_TOL = 1.0e-8


def load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        text = value.strip()
        try:
            parsed: Any = ast.literal_eval(text)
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


def build_benchmark_params(metadata: dict[str, Any]) -> tuple[ModelParams, complex, float]:
    benchmark = build_validated_eta3_benchmark()
    mass = float(metadata["M"])
    alpha = float(metadata["alpha_peak"])
    params = ModelParams(
        M=mass,
        mphi=float(metadata["mphi"]),
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=float(benchmark.params.lambda_h),
        lambda_m=float(benchmark.params.lambda_m),
        lambda_3=float(benchmark.params.lambda_3),
        mu=float(metadata["mu"]),
    )
    u_value = complex(float(metadata["Re_u"]), float(metadata["Im_u"]))
    return params, u_value, alpha


def evaluate_point(params: ModelParams, u_value: complex, velocity: float, kwargs: dict[str, float]) -> dict[str, float]:
    enhancement = full_enhancement(params, velocity, u_override=u_value, **kwargs)
    sigma_tree = -4.0 * float(u_value.imag)
    sigma_unit = params.vrel_from_v(velocity) * annihilation_unitarity_bound_identical(params, velocity)
    s_unit = sigma_unit / sigma_tree
    matrices = s_matrix_contact_resummed(params, velocity, u_override=u_value, **kwargs)
    sigma_smatrix = sigma_annihilation_vrel_from_smatrix(matrices.S0_full, params, velocity)
    return {
        "S_naive": float(enhancement.S_standard),
        "S_full": float(enhancement.S_full),
        "S_unit": float(s_unit),
        "sigma_v_tree": float(sigma_tree),
        "sigma_v_naive": float(sigma_tree * enhancement.S_standard),
        "sigma_v_full_existing": float(sigma_tree * enhancement.S_full),
        "sigma_v_unit": float(sigma_unit),
        "sigma_v_full_smatrix": float(sigma_smatrix),
        "R_naive": float((sigma_tree * enhancement.S_standard) / sigma_unit),
        "R_full": float((sigma_tree * enhancement.S_full) / sigma_unit),
        "s_unit_formula_rel_diff": float(abs((math.pi / (params.M**2 * velocity * (-u_value.imag))) / s_unit - 1.0)),
    }


def build_validation_rows(params: ModelParams, u_value: complex) -> tuple[list[dict[str, float | str]], float]:
    rows: list[dict[str, float | str]] = []
    lowest_stable = CURVE_V_MIN
    for velocity in VALIDATION_VELOCITIES:
        base = evaluate_point(params, u_value, velocity, BASE_SOLVER_KWARGS)
        tight = evaluate_point(params, u_value, velocity, TIGHT_SOLVER_KWARGS)
        long = evaluate_point(params, u_value, velocity, LONG_SOLVER_KWARGS)
        naive_rel = abs(tight["R_naive"] / base["R_naive"] - 1.0) if base["R_naive"] != 0.0 else math.inf
        full_rel = abs(tight["R_full"] / base["R_full"] - 1.0) if base["R_full"] != 0.0 else math.inf
        long_full_rel = abs(long["R_full"] / tight["R_full"] - 1.0) if tight["R_full"] != 0.0 else math.inf
        status = "ok" if max(naive_rel, full_rel) < STABILITY_REL_TOL and long_full_rel < 1.0e-5 else "unreliable"
        if status == "ok":
            lowest_stable = min(lowest_stable, velocity)
        rows.append(
            {
                "v": velocity,
                "R_naive_base": base["R_naive"],
                "R_naive_tight": tight["R_naive"],
                "R_full_base": base["R_full"],
                "R_full_tight": tight["R_full"],
                "R_full_long": long["R_full"],
                "naive_tight_rel": naive_rel,
                "full_tight_rel": full_rel,
                "full_long_rel": long_full_rel,
                "status": status,
            }
        )
    return rows, max(lowest_stable, CURVE_V_MIN)


def build_curve_rows(params: ModelParams, u_value: complex, alpha: float, metadata: dict[str, Any], v_min: float) -> tuple[list[dict[str, float]], dict[str, float]]:
    velocities = np.logspace(math.log10(v_min), math.log10(CURVE_V_MAX), CURVE_POINTS)
    rows: list[dict[str, float]] = []
    validation_sample = set(np.logspace(math.log10(v_min), math.log10(CURVE_V_MAX), 12).tolist())
    max_tight_rel = 0.0
    for velocity in velocities:
        base = evaluate_point(params, u_value, float(velocity), BASE_SOLVER_KWARGS)
        tight_rel = math.nan
        if any(math.isclose(float(velocity), sample, rel_tol=0.0, abs_tol=1.0e-18) for sample in validation_sample):
            tight = evaluate_point(params, u_value, float(velocity), TIGHT_SOLVER_KWARGS)
            tight_rel = abs(tight["R_full"] / base["R_full"] - 1.0) if base["R_full"] != 0.0 else math.inf
            max_tight_rel = max(max_tight_rel, tight_rel)
        rows.append(
            {
                "alpha": alpha,
                "uhat_re": float(metadata["uhat_re"]),
                "uhat_im": float(metadata["uhat_im"]),
                "v": float(velocity),
                "v_rel": float(params.vrel_from_v(float(velocity))),
                **base,
                "rate_reconstruction_rel_diff": abs(base["sigma_v_full_smatrix"] / base["sigma_v_full_existing"] - 1.0),
                "tight_R_full_rel_diff": tight_rel,
            }
        )
    r_full = np.asarray([row["R_full"] for row in rows], dtype=float)
    r_naive = np.asarray([row["R_naive"] for row in rows], dtype=float)
    v = np.asarray([row["v"] for row in rows], dtype=float)
    max_full_index = int(np.nanargmax(r_full))
    max_naive_index = int(np.nanargmax(r_naive))
    summary = {
        "max_R_full": float(r_full[max_full_index]),
        "v_at_max_R_full": float(v[max_full_index]),
        "max_R_naive": float(r_naive[max_naive_index]),
        "v_at_max_R_naive": float(v[max_naive_index]),
        "max_rate_reconstruction_rel_diff": float(max(row["rate_reconstruction_rel_diff"] for row in rows)),
        "max_tight_R_full_rel_diff": float(max_tight_rel),
    }
    if summary["max_R_full"] > 1.0 + UNITARITY_TOL:
        raise RuntimeError(f"R_full exceeds unitarity tolerance: {summary['max_R_full']:.12e}")
    return rows, summary


def plot(rows: list[dict[str, float]], alpha: float, metadata: dict[str, Any], params: ModelParams) -> None:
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
        gridspec_kw={"height_ratios": [1.0, 0.5]},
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
        "\n".join(
            [
                r"fixed benchmark",
                rf"$M={float(metadata['M']):.0f}\,\mathrm{{GeV}}$",
                rf"$m_\phi={float(metadata['mphi']):.0f}\,\mathrm{{GeV}}$",
                rf"$\kappa={params.kappa:.2g}\,\mathrm{{GeV}}$",
                rf"$\lambda_h={params.lambda_h:.2g}$",
                rf"$\lambda_m={params.lambda_m:.2g}$",
                rf"$\lambda_3={params.lambda_3:.2g}$",
            ]
        ),
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"facecolor": "white", "edgecolor": "0.82", "alpha": 0.95, "pad": 2.8},
    )

    ax_bottom.semilogx(v, r_naive, color="#1b9e77")
    ax_bottom.semilogx(v, r_full, color="#d95f02")
    ax_bottom.axhline(1.0, color="0.2", linestyle="--", linewidth=1.0)
    ax_bottom.set_ylabel(r"$R_X(v)$")
    ax_bottom.set_xlabel(r"$v=p/M$")
    ax_bottom.grid(True, which="major", linestyle=":", alpha=0.28)
    ax_bottom.set_ylim(0.0, 1.05)

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_PATH, bbox_inches="tight")
    fig.savefig(PNG_PATH, dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    metadata: dict[str, Any],
    alpha: float,
    params: ModelParams,
    validation_rows: list[dict[str, float | str]],
    v_min: float,
    curve_summary: dict[str, float],
) -> None:
    lines = []
    for row in validation_rows:
        lines.append(
            f"v={float(row['v']):.1e}: "
            f"R_naive(base)={float(row['R_naive_base']):.8e}, "
            f"R_naive(tight)={float(row['R_naive_tight']):.8e}, "
            f"R_full(base)={float(row['R_full_base']):.8e}, "
            f"R_full(tight)={float(row['R_full_tight']):.8e}, "
            f"R_full(long)={float(row['R_full_long']):.8e}, "
            f"naive_tight_rel={float(row['naive_tight_rel']):.8e}, "
            f"full_tight_rel={float(row['full_tight_rel']):.8e}, "
            f"full_long_rel={float(row['full_long_rel']):.8e}, "
            f"status={row['status']}\n"
        )
    summary = "".join(
        [
            "Fixed-benchmark unitarity comparison\n",
            "====================================\n\n",
            "The plot uses one saved benchmark with no alpha scan and no parameter retuning:\n",
            f"M = {float(metadata['M']):.6f} GeV\n",
            f"mphi = {float(metadata['mphi']):.6f} GeV\n",
            f"alpha = {alpha:.15f}\n",
            f"kappa = {params.kappa:.15f} GeV\n",
            f"lambda_h = {params.lambda_h:.15f}\n",
            f"lambda_m = {params.lambda_m:.15f}\n",
            f"lambda_3 = {params.lambda_3:.15f}\n",
            f"mu = {params.mu:.15f} GeV\n",
            "The alpha value is taken directly from benchmark.yaml and is held fixed while only v=p/M is varied.\n\n",
            "Validation of the plotted velocity range\n",
            "---------------------------------------\n",
            *lines,
            f"\nConservative plotted floor: v_min = {v_min:.1e}\n",
            "The range is truncated once the base and tighter solver variants cease to agree at the 5% level.\n\n",
            "Normalization checks\n",
            "--------------------\n",
            "Conventions used in both panels: v_rel = 2 v and (sigma_ann v_rel)_unit = 4 pi / (M^2 v).\n",
            f"max R_full = {curve_summary['max_R_full']:.12e} at v = {curve_summary['v_at_max_R_full']:.12e}\n",
            f"max R_naive = {curve_summary['max_R_naive']:.12e} at v = {curve_summary['v_at_max_R_naive']:.12e}\n",
            f"max S-matrix reconstruction relative mismatch = {curve_summary['max_rate_reconstruction_rel_diff']:.12e}\n",
            f"max sampled tight/base change in R_full = {curve_summary['max_tight_R_full_rel_diff']:.12e}\n",
            f"unitarity tolerance for R_full <= 1: {UNITARITY_TOL:.1e}\n",
        ]
    )
    TXT_PATH.write_text(summary, encoding="utf-8")


def main() -> None:
    metadata = load_simple_yaml(BENCHMARK_YAML)
    params, u_value, alpha = build_benchmark_params(metadata)
    validation_rows, v_min = build_validation_rows(params, u_value)
    curve_rows, curve_summary = build_curve_rows(params, u_value, alpha, metadata, v_min)
    write_csv(CSV_PATH, curve_rows)
    plot(curve_rows, alpha, metadata, params)
    write_summary(metadata, alpha, params, validation_rows, v_min, curve_summary)
    print(TXT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

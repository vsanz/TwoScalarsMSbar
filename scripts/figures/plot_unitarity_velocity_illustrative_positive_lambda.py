#!/usr/bin/env python3
"""Illustrative unitarity figure with positive couplings."""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2]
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

from simp.contact_elastic import annihilation_unitarity_bound_identical, s_matrix_contact_resummed, sigma_annihilation_vrel_from_smatrix
from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar, full_enhancement

OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
PAPER_DIR = REPO_ROOT / "figures" / "paper"

CSV_PATH = OUTPUT_DIR / "unitarity_velocity_illustrative_positive_lambda.csv"
TXT_PATH = OUTPUT_DIR / "unitarity_velocity_illustrative_positive_lambda.txt"
PDF_PATH = PAPER_DIR / "unitarity_velocity_illustrative_positive_lambda.pdf"
PNG_PATH = PAPER_DIR / "unitarity_velocity_illustrative_positive_lambda.png"

BASE_SOLVER_KWARGS = {"x_max": 20.0, "rtol": 1.0e-9, "atol": 1.0e-11}
TIGHT_SOLVER_KWARGS = {"x_min": 1.0e-10, "x_max": 40.0, "rtol": 1.0e-10, "atol": 1.0e-12}
LONG_SOLVER_KWARGS = {"x_min": 1.0e-10, "x_max": 60.0, "rtol": 1.0e-10, "atol": 1.0e-12}

VALIDATION_VELOCITIES = (1.0e-4, 7.0e-5, 5.0e-5, 3.0e-5, 2.0e-5, 1.0e-5)
CURVE_V_MIN = 1.0e-5
CURVE_V_MAX = 0.3
CURVE_POINTS = 140
STABILITY_REL_TOL = 0.05
UNITARITY_TOL = 1.0e-8
KAPPA_LABEL = r"$\kappa=1000\,\mathrm{GeV}$"
BENCHMARK_TITLE = "Illustrative positive-lambda unitarity benchmark"
PLOT_LABEL_TITLE = "illustrative benchmark"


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


def benchmark_params() -> tuple[ModelParams, complex]:
    mass = 1000.0
    alpha = 0.08
    params = ModelParams(
        M=mass,
        mphi=3.0,
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.01,
        lambda_m=30.0,
        lambda_3=0.0,
        mu=mass,
    )
    return params, contact_coupling_u_msbar(params)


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
        "R_naive": float((sigma_tree * enhancement.S_standard) / sigma_unit),
        "R_full": float((sigma_tree * enhancement.S_full) / sigma_unit),
        "sigma_v_full_existing": float(sigma_tree * enhancement.S_full),
        "sigma_v_full_smatrix": float(sigma_smatrix),
    }


def build_validation_rows(params: ModelParams, u_value: complex) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for velocity in VALIDATION_VELOCITIES:
        base = evaluate_point(params, u_value, velocity, BASE_SOLVER_KWARGS)
        tight = evaluate_point(params, u_value, velocity, TIGHT_SOLVER_KWARGS)
        long = evaluate_point(params, u_value, velocity, LONG_SOLVER_KWARGS)
        naive_rel = abs(tight["R_naive"] / base["R_naive"] - 1.0)
        full_rel = abs(tight["R_full"] / base["R_full"] - 1.0)
        long_rel = abs(long["R_full"] / tight["R_full"] - 1.0)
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
                "full_long_rel": long_rel,
                "status": "ok" if max(naive_rel, full_rel) < STABILITY_REL_TOL and long_rel < 1.0e-5 else "unreliable",
            }
        )
    return rows


def build_curve_rows(params: ModelParams, u_value: complex) -> tuple[list[dict[str, float]], dict[str, float]]:
    velocities = np.logspace(math.log10(CURVE_V_MIN), math.log10(CURVE_V_MAX), CURVE_POINTS)
    rows: list[dict[str, float]] = []
    max_tight_rel = 0.0
    for velocity in velocities:
        base = evaluate_point(params, u_value, float(velocity), BASE_SOLVER_KWARGS)
        tight_rel = math.nan
        if float(velocity) in VALIDATION_VELOCITIES:
            tight = evaluate_point(params, u_value, float(velocity), TIGHT_SOLVER_KWARGS)
            tight_rel = abs(tight["R_full"] / base["R_full"] - 1.0)
            max_tight_rel = max(max_tight_rel, tight_rel)
        rows.append(
            {
                "v": float(velocity),
                "v_rel": float(params.vrel_from_v(float(velocity))),
                "alpha": float(params.alpha),
                "uhat_re": float(params.M**2 * u_value.real),
                "uhat_im": float(params.M**2 * (-u_value.imag)),
                **base,
                "rate_reconstruction_rel_diff": abs(base["sigma_v_full_smatrix"] / base["sigma_v_full_existing"] - 1.0),
                "tight_R_full_rel_diff": tight_rel,
            }
        )
    r_full = np.asarray([row["R_full"] for row in rows], dtype=float)
    r_naive = np.asarray([row["R_naive"] for row in rows], dtype=float)
    v = np.asarray([row["v"] for row in rows], dtype=float)
    summary = {
        "max_R_full": float(r_full[np.nanargmax(r_full)]),
        "v_at_max_R_full": float(v[np.nanargmax(r_full)]),
        "max_R_naive": float(r_naive[np.nanargmax(r_naive)]),
        "v_at_max_R_naive": float(v[np.nanargmax(r_naive)]),
        "max_rate_reconstruction_rel_diff": float(max(row["rate_reconstruction_rel_diff"] for row in rows)),
        "max_tight_R_full_rel_diff": float(max_tight_rel),
    }
    if summary["max_R_full"] > 1.0 + UNITARITY_TOL:
        raise RuntimeError(f"R_full exceeds unitarity: {summary['max_R_full']:.12e}")
    return rows, summary


def plot(rows: list[dict[str, float]], params: ModelParams) -> None:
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
                PLOT_LABEL_TITLE,
                rf"$M={params.M:.0f}\,\mathrm{{GeV}}$",
                rf"$m_\phi={params.mphi:.1f}\,\mathrm{{GeV}}$",
                KAPPA_LABEL,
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
    ax_bottom.set_ylim(0.0, 1.25 * max(1.0, float(np.nanmax(r_naive)), float(np.nanmax(r_full))))

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_PATH, bbox_inches="tight")
    fig.savefig(PNG_PATH, dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_outputs(rows: list[dict[str, float]], params: ModelParams, u_value: complex, validation_rows: list[dict[str, float | str]], summary: dict[str, float]) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    validation_text = "".join(
        f"v={float(row['v']):.1e}: R_naive(base)={float(row['R_naive_base']):.8e}, "
        f"R_full(base)={float(row['R_full_base']):.8e}, R_naive(tight)={float(row['R_naive_tight']):.8e}, "
        f"R_full(tight)={float(row['R_full_tight']):.8e}, status={row['status']}\n"
        for row in validation_rows
    )
    summary_text = "".join(
        [
            f"{BENCHMARK_TITLE}\n",
            "===============================================\n\n",
            f"M = {params.M:.12f} GeV\n",
            f"mphi = {params.mphi:.12f} GeV\n",
            f"alpha = {params.alpha:.12f}\n",
            f"kappa = {params.kappa:.12f} GeV\n",
            f"lambda_h = {params.lambda_h:.12f}\n",
            f"lambda_m = {params.lambda_m:.12f}\n",
            f"lambda_3 = {params.lambda_3:.12f}\n",
            f"mu = {params.mu:.12f} GeV\n",
            f"uhat_re = {params.M**2 * u_value.real:.12f}\n",
            f"uhat_im = {params.M**2 * (-u_value.imag):.12f}\n\n",
            validation_text,
            "\n",
            f"max R_naive = {summary['max_R_naive']:.12e} at v = {summary['v_at_max_R_naive']:.12e}\n",
            f"max R_full = {summary['max_R_full']:.12e} at v = {summary['v_at_max_R_full']:.12e}\n",
            f"max S-matrix reconstruction mismatch = {summary['max_rate_reconstruction_rel_diff']:.12e}\n",
            f"max sampled tight/base change in R_full = {summary['max_tight_R_full_rel_diff']:.12e}\n",
            "This benchmark is illustrative: it is chosen so that the naive factorised result crosses the s-wave unitarity line while the contact-resummed result remains below it.\n",
        ]
    )
    TXT_PATH.write_text(summary_text, encoding="utf-8")


def main() -> None:
    params, u_value = benchmark_params()
    validation_rows = build_validation_rows(params, u_value)
    rows, summary = build_curve_rows(params, u_value)
    plot(rows, params)
    write_outputs(rows, params, u_value, validation_rows, summary)
    print(TXT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

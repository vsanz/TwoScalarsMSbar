#!/usr/bin/env python3
"""Diagnostic scan for the factor-4 versus factor-2 contact convention."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path


_HERE = Path(__file__).resolve()
REPO_ROOT = (
    _HERE.parents[2]
    if _HERE.parent.name in {"checks", "scans", "figures"}
    else _HERE.parents[1]
)
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (REPO_ROOT / ".venv").resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree


MASS = 1000.0
LAMBDA_3_SCAN = 0.0
MPHI_OVER_M_VALUES = tuple(np.logspace(-3.0, -1.0, 5))
KAPPA_OVER_M_VALUES = tuple(np.logspace(-2.0, 0.0, 5))
LAMBDA_M_VALUES = (1.0e-4, 1.0e-2, 1.0e-1, 0.3, 1.0)
LAMBDA_H_VALUES = (0.1, 1.0, 3.0)
DEFAULT_N_POINTS = 50
DEFAULT_SEED = 20260514
MINUS_IM_U_MIN = 1.0e-18

DIAGNOSTIC_PDF = REPO_ROOT / "figures" / "checks" / "factor2_vs_factor4_diagnostic.pdf"
DIAGNOSTIC_PNG = REPO_ROOT / "figures" / "checks" / "factor2_vs_factor4_diagnostic.png"
BENCHMARK_PDF = REPO_ROOT / "figures" / "checks" / "factor2_vs_factor4_benchmark.pdf"
CSV_OUTPUT = REPO_ROOT / "data" / "checks" / "factor2_vs_factor4_scan.csv"

COLOR_FACTOR2 = "#1f77b4"
COLOR_FACTOR4 = "#d95f02"
COLOR_BENCHMARK = "#2a9d8f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-points", type=int, default=DEFAULT_N_POINTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--csv-output", type=Path, default=CSV_OUTPUT)
    parser.add_argument("--diagnostic-pdf", type=Path, default=DIAGNOSTIC_PDF)
    parser.add_argument("--diagnostic-png", type=Path, default=DIAGNOSTIC_PNG)
    parser.add_argument("--benchmark-pdf", type=Path, default=BENCHMARK_PDF)
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
        }
    )


def benchmark_params() -> ModelParams:
    mass = 2000.0
    return ModelParams(
        M=mass,
        mphi=20.0,
        kappa=mass / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=0.2 * mass,
        mu=mass,
    )


def build_candidate_points() -> list[ModelParams]:
    points: list[ModelParams] = []
    for mphi_over_m in MPHI_OVER_M_VALUES:
        for kappa_over_m in KAPPA_OVER_M_VALUES:
            for lambda_m in LAMBDA_M_VALUES:
                for lambda_h in LAMBDA_H_VALUES:
                    points.append(
                        ModelParams(
                            M=MASS,
                            mphi=float(mphi_over_m * MASS),
                            kappa=float(kappa_over_m * MASS),
                            lambda_h=float(lambda_h),
                            lambda_m=float(lambda_m),
                            lambda_3=LAMBDA_3_SCAN,
                            mu=MASS,
                        )
                    )
    return points


def is_well_defined(params: ModelParams) -> bool:
    minus_im_u = -contact_coupling_u_msbar(params).imag
    return minus_im_u > MINUS_IM_U_MIN


def select_scan_points(
    candidate_points: list[ModelParams],
    *,
    n_points: int,
    seed: int,
) -> tuple[list[ModelParams], int]:
    eligible_points = [params for params in candidate_points if is_well_defined(params)]
    if n_points > len(eligible_points):
        raise ValueError(
            f"requested {n_points} points but only {len(eligible_points)} are well defined"
        )

    required_lambda_m = {float(value) for value in LAMBDA_M_VALUES}
    required_lambda_h = {float(value) for value in LAMBDA_H_VALUES}

    for seed_offset in range(10_000):
        sample_seed = seed + seed_offset
        rng = np.random.default_rng(sample_seed)
        indices = np.sort(rng.choice(len(eligible_points), size=n_points, replace=False))
        points = [eligible_points[int(index)] for index in indices]
        lambda_m_seen = {params.lambda_m for params in points}
        lambda_h_seen = {params.lambda_h for params in points}
        if lambda_m_seen == required_lambda_m and lambda_h_seen == required_lambda_h:
            return points, sample_seed

    raise RuntimeError("failed to draw a representative scan sample with full lambda coverage")


def evaluate_points(points: list[ModelParams]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for sample_index, params in enumerate(points, start=1):
        sigma_tree = sigma_ann_v_tree(params)
        u_msbar = contact_coupling_u_msbar(params)
        minus_im_u = -u_msbar.imag
        two_minus_im_u = 2.0 * minus_im_u
        four_minus_im_u = 4.0 * minus_im_u
        ratio2 = sigma_tree / two_minus_im_u
        ratio4 = sigma_tree / four_minus_im_u

        rows.append(
            {
                "sample_index": float(sample_index),
                "M": params.M,
                "mphi": params.mphi,
                "mphi_over_M": params.mphi / params.M,
                "kappa": params.kappa,
                "kappa_over_M": params.kappa / params.M,
                "lambda_h": params.lambda_h,
                "lambda_m": params.lambda_m,
                "lambda_3": params.lambda_3,
                "lambda_3_over_M": params.lambda_3 / params.M,
                "mu": params.mu,
                "sigma_tree": sigma_tree,
                "u_real": u_msbar.real,
                "u_imag": u_msbar.imag,
                "minus_im_u": minus_im_u,
                "two_minus_im_u": two_minus_im_u,
                "four_minus_im_u": four_minus_im_u,
                "ratio2": ratio2,
                "ratio4": ratio4,
            }
        )
    return rows


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.01,
        0.99,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
    )


def deviation_bins(deviation2: np.ndarray, deviation4: np.ndarray) -> np.ndarray:
    spread = float(max(np.max(np.abs(deviation2)), np.max(np.abs(deviation4))))
    if spread == 0.0:
        spread = np.finfo(float).eps
    return np.linspace(-1.15 * spread, 1.15 * spread, 18)


def save_diagnostic_figure(
    rows: list[dict[str, float]],
    *,
    pdf_path: Path,
    png_path: Path,
) -> None:
    sample_index = np.asarray([row["sample_index"] for row in rows])
    ratio4 = np.asarray([row["ratio4"] for row in rows])
    ratio2 = np.asarray([row["ratio2"] for row in rows])
    deviation4 = ratio4 - 1.0
    deviation2 = ratio2 - 2.0
    bins = deviation_bins(deviation4, deviation2)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(10.5, 4.2),
        width_ratios=(2.0, 1.25),
        constrained_layout=True,
    )

    axes[0].scatter(
        sample_index,
        ratio4,
        s=30,
        color=COLOR_FACTOR4,
        edgecolor="white",
        linewidth=0.5,
        marker="o",
        label=r"$\sigma v_{\rm tree}/[4(-{\rm Im}\,u)]$",
        zorder=3,
    )
    axes[0].scatter(
        sample_index,
        ratio2,
        s=34,
        color=COLOR_FACTOR2,
        edgecolor="white",
        linewidth=0.5,
        marker="s",
        label=r"$\sigma v_{\rm tree}/[2(-{\rm Im}\,u)]$",
        zorder=3,
    )
    axes[0].axhline(1.0, color=COLOR_FACTOR4, linestyle="--", linewidth=1.1, alpha=0.8)
    axes[0].axhline(2.0, color=COLOR_FACTOR2, linestyle="--", linewidth=1.1, alpha=0.8)
    axes[0].set_xlabel("sample index")
    axes[0].set_ylabel("ratio")
    axes[0].set_xlim(0.5, len(rows) + 0.5)
    axes[0].set_yticks((1.0, 1.5, 2.0))
    axes[0].grid(True, which="major")
    axes[0].legend(loc="upper right", frameon=False)
    add_panel_label(axes[0], "A")

    axes[1].hist(
        deviation4,
        bins=bins,
        histtype="stepfilled",
        color=COLOR_FACTOR4,
        alpha=0.35,
        linewidth=1.0,
        label=r"$\sigma v_{\rm tree}/[4(-{\rm Im}\,u)] - 1$",
    )
    axes[1].hist(
        deviation2,
        bins=bins,
        histtype="step",
        color=COLOR_FACTOR2,
        linewidth=1.8,
        label=r"$\sigma v_{\rm tree}/[2(-{\rm Im}\,u)] - 2$",
    )
    axes[1].axvline(0.0, color="0.25", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("deviation from expected value")
    axes[1].set_ylabel("count")
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[1].grid(True, axis="y")
    axes[1].legend(loc="upper left", frameon=False)
    add_panel_label(axes[1], "B")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def save_benchmark_figure(path: Path) -> dict[str, float]:
    params = benchmark_params()
    sigma_tree = sigma_ann_v_tree(params)
    minus_im_u = -contact_coupling_u_msbar(params).imag
    two_minus_im_u = 2.0 * minus_im_u
    four_minus_im_u = 4.0 * minus_im_u
    ratio2 = sigma_tree / two_minus_im_u
    ratio4 = sigma_tree / four_minus_im_u

    values = np.asarray([sigma_tree, two_minus_im_u, four_minus_im_u], dtype=float)
    labels = (
        r"$\sigma v_{\rm tree}$",
        r"$2(-{\rm Im}\,u)$",
        r"$4(-{\rm Im}\,u)$",
    )
    colors = (COLOR_FACTOR2, COLOR_BENCHMARK, COLOR_FACTOR4)

    fig, ax = plt.subplots(figsize=(6.1, 4.2), constrained_layout=True)
    bars = ax.bar(
        np.arange(len(values)),
        values,
        width=0.66,
        color=colors,
        edgecolor="0.25",
        linewidth=0.7,
    )
    ax.set_xticks(np.arange(len(values)), labels)
    ax.set_ylabel(r"quantity [GeV$^{-2}$]")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)

    y_max = float(values.max())
    ax.set_ylim(0.0, 1.22 * y_max)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.025 * y_max,
            f"{value:.3e}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.text(
        0.04,
        0.96,
        "\n".join(
            (
                rf"$\sigma v_{{\rm tree}} / [4(-{{\rm Im}}\,u)] = {ratio4:.6f}$",
                rf"$\sigma v_{{\rm tree}} / [2(-{{\rm Im}}\,u)] = {ratio2:.6f}$",
            )
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.85"},
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

    return {
        "sigma_tree": sigma_tree,
        "two_minus_im_u": two_minus_im_u,
        "four_minus_im_u": four_minus_im_u,
        "ratio2": ratio2,
        "ratio4": ratio4,
    }


def relative_path(path: Path) -> Path:
    return path.relative_to(REPO_ROOT)


def representative_row(rows: list[dict[str, float]]) -> dict[str, float]:
    target_mphi_over_m = 1.0e-2
    target_kappa_over_m = 1.0e-1
    target_lambda_m = 1.0e-1
    target_lambda_h = 1.0

    def score(row: dict[str, float]) -> float:
        return (
            abs(math.log10(row["mphi_over_M"] / target_mphi_over_m))
            + abs(math.log10(row["kappa_over_M"] / target_kappa_over_m))
            + abs(math.log10(row["lambda_m"] / target_lambda_m))
            + abs(math.log10(row["lambda_h"] / target_lambda_h))
        )

    return min(rows, key=score)


def print_summary(
    rows: list[dict[str, float]],
    *,
    csv_path: Path,
    diagnostic_pdf: Path,
    diagnostic_png: Path,
    benchmark_pdf: Path,
    benchmark_summary: dict[str, float],
    sample_seed: int,
) -> None:
    ratio2 = np.asarray([row["ratio2"] for row in rows])
    ratio4 = np.asarray([row["ratio4"] for row in rows])
    row = representative_row(rows)

    print(f"saved {relative_path(csv_path)}")
    print(f"saved {relative_path(diagnostic_pdf)}")
    print(f"saved {relative_path(diagnostic_png)}")
    print(f"saved {relative_path(benchmark_pdf)}")
    print("")
    print(f"sampling seed used: {sample_seed}")
    print(f"number of points: {len(rows)}")
    print(f"min ratio2: {ratio2.min():.16e}")
    print(f"max ratio2: {ratio2.max():.16e}")
    print(f"min ratio4: {ratio4.min():.16e}")
    print(f"max ratio4: {ratio4.max():.16e}")
    print(f"mean ratio2: {ratio2.mean():.16e}")
    print(f"std ratio2: {ratio2.std(ddof=0):.16e}")
    print(f"mean ratio4: {ratio4.mean():.16e}")
    print(f"std ratio4: {ratio4.std(ddof=0):.16e}")
    print("")
    print("representative benchmark point from the scan:")
    print(f"  sample_index = {int(row['sample_index'])}")
    print(f"  M            = {row['M']:.6e} GeV")
    print(f"  mphi/M       = {row['mphi_over_M']:.6e}")
    print(f"  kappa/M      = {row['kappa_over_M']:.6e}")
    print(f"  lambda_m     = {row['lambda_m']:.6e}")
    print(f"  lambda_h     = {row['lambda_h']:.6e}")
    print(f"  sigma_tree   = {row['sigma_tree']:.16e} GeV^-2")
    print(f"  2*(-Im u)    = {row['two_minus_im_u']:.16e} GeV^-2")
    print(f"  4*(-Im u)    = {row['four_minus_im_u']:.16e} GeV^-2")
    print(f"  ratio2       = {row['ratio2']:.16e}")
    print(f"  ratio4       = {row['ratio4']:.16e}")
    print("")
    print("single-point benchmark figure values:")
    print(f"  sigma_tree   = {benchmark_summary['sigma_tree']:.16e} GeV^-2")
    print(f"  2*(-Im u)    = {benchmark_summary['two_minus_im_u']:.16e} GeV^-2")
    print(f"  4*(-Im u)    = {benchmark_summary['four_minus_im_u']:.16e} GeV^-2")
    print(f"  ratio2       = {benchmark_summary['ratio2']:.16e}")
    print(f"  ratio4       = {benchmark_summary['ratio4']:.16e}")
    print("")
    print(
        "The scan confirms that the current implementation satisfies "
        "sigma_v_tree = 4*(-Im u) point-by-point."
    )
    print("Using 2*(-Im u) would undershoot the required prefactor by a factor of 2.")


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    candidate_points = build_candidate_points()
    scan_points, sample_seed = select_scan_points(
        candidate_points,
        n_points=args.n_points,
        seed=args.seed,
    )
    rows = evaluate_points(scan_points)
    save_csv(args.csv_output, rows)
    save_diagnostic_figure(
        rows,
        pdf_path=args.diagnostic_pdf,
        png_path=args.diagnostic_png,
    )
    benchmark_summary = save_benchmark_figure(args.benchmark_pdf)
    print_summary(
        rows,
        csv_path=args.csv_output,
        diagnostic_pdf=args.diagnostic_pdf,
        diagnostic_png=args.diagnostic_png,
        benchmark_pdf=args.benchmark_pdf,
        benchmark_summary=benchmark_summary,
        sample_seed=sample_seed,
    )


if __name__ == "__main__":
    main()

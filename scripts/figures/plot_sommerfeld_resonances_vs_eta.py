#!/usr/bin/env python3
"""Pedagogical Yukawa Sommerfeld resonances as a function of eta."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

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

from simp.parameters import ModelParams
from simp.sommerfeld import sommerfeld_factor_yukawa

OUTPUT_DIR_DEFAULT = REPO_ROOT / "outputs" / "pedagogical_resonances"
CSV_NAME = "sommerfeld_resonances_vs_eta.csv"
PDF_NAME = "sommerfeld_resonances_vs_eta.pdf"
PNG_NAME = "sommerfeld_resonances_vs_eta.png"

MASS = 1000.0
MPHI = 10.0
RHO = MPHI / MASS
MU = MASS
VELOCITIES = (
    (0.2, "S_v0p2", r"$v=0.2$", "#1b9e77"),
    (1.0e-2, "S_v1em2", r"$v=10^{-2}$", "#d95f02"),
    (1.0e-3, "S_v1em3", r"$v=10^{-3}$", "#7570b3"),
    (1.0e-4, "S_v1em4", r"$v=10^{-4}$", "#e7298a"),
)
ETA_RESONANCES = tuple(math.pi**2 * n**2 / 6.0 for n in range(1, 4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    return parser.parse_args()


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
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_params(alpha: float) -> ModelParams:
    return ModelParams(
        M=MASS,
        mphi=MPHI,
        kappa=MASS * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=MU,
    )


def eta_grid() -> np.ndarray:
    coarse = np.linspace(0.2, 16.5, 220)
    refined = []
    widths = (0.30, 0.75, 1.45)
    counts = (180, 260, 420)
    for eta0, width, count in zip(ETA_RESONANCES, widths, counts):
        refined.append(np.linspace(max(0.05, eta0 - width), eta0 + width, count))
    grid = np.unique(np.concatenate([coarse, *refined]))
    return np.sort(grid.astype(float))


def evaluate_rows(eta_values: np.ndarray) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for eta in eta_values:
        alpha = RHO * float(eta)
        params = build_params(alpha)
        row: dict[str, float] = {"eta": float(eta), "alpha": float(alpha)}
        for velocity, field, _, _ in VELOCITIES:
            row[field] = float(sommerfeld_factor_yukawa(params, velocity))
        rows.append(row)
    return rows


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["eta", "alpha", "S_v0p2", "S_v1em2", "S_v1em3", "S_v1em4"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_resonance_lines(ax: plt.Axes) -> None:
    heights = {1: 0.94, 2: 0.98, 3: 0.98}
    for index, eta0 in enumerate(ETA_RESONANCES, start=1):
        ax.axvline(eta0, color="0.4", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.text(
            eta0,
            heights[index],
            rf"$n={index}$",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
        )


def plot_rows(rows: list[dict[str, float]], out_pdf: Path, out_png: Path) -> None:
    configure_matplotlib()
    eta = np.asarray([row["eta"] for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for _, field, label, color in VELOCITIES:
        values = np.asarray([row[field] for row in rows], dtype=float)
        ax.plot(eta, values, label=label, color=color)

    ax.set_xlabel(r"$\eta=\alpha/\rho$")
    ax.set_ylabel(r"$S(v)$")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    add_resonance_lines(ax)
    ax.legend(loc="upper right", ncol=2)
    ax.text(
        0.02,
        0.05,
        rf"$M={MASS:.0f}\,\mathrm{{GeV}}$, $m_\phi={MPHI:.0f}\,\mathrm{{GeV}}$, $\rho={RHO:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.92, "pad": 3.0},
    )

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    tick_locations = ax.get_xticks()
    ax_top.set_xticks(tick_locations)
    ax_top.set_xticklabels([f"{RHO * tick:.3f}" for tick in tick_locations])
    ax_top.set_xlabel(r"$\alpha=\rho\,\eta$")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    eta_values = eta_grid()
    rows = evaluate_rows(eta_values)

    out_csv = args.output_dir / CSV_NAME
    out_pdf = args.output_dir / PDF_NAME
    out_png = args.output_dir / PNG_NAME

    save_csv(out_csv, rows)
    plot_rows(rows, out_pdf, out_png)

    print("Reused function: simp.sommerfeld.sommerfeld_factor_yukawa")
    print(f"eta range: {eta_values[0]:.8e} to {eta_values[-1]:.8e}")
    print(f"sampled points: {eta_values.size}")
    print("local refinement used: yes")
    print(f"wrote {out_csv}")
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()

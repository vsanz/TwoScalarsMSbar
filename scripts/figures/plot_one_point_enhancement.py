#!/usr/bin/env python3
"""Plot standard and full Sommerfeld enhancement for one benchmark point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (REPO_ROOT / ".venv").resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement

PAPER_DIR = REPO_ROOT / "figures" / "paper"
FIG2_COMBINED_PDF = PAPER_DIR / "fig2_combined.pdf"
FIG2_PANEL_A_PDF = PAPER_DIR / "fig2_panel_a.pdf"
FIG2_PANEL_B_PDF = PAPER_DIR / "fig2_panel_b.pdf"
FIG2_PANEL_C_PDF = PAPER_DIR / "fig2_panel_c.pdf"


def benchmark_params() -> ModelParams:
    return ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "figures" / "checks",
    )
    parser.add_argument("--n-velocities", type=int, default=60)
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.3,
            "savefig.bbox": "tight",
        }
    )


def plot_enhancement_panel(
    ax: plt.Axes,
    velocities: np.ndarray,
    standard: np.ndarray,
    full: np.ndarray,
) -> None:
    ax.loglog(velocities, standard, label="S_standard")
    ax.loglog(velocities, full, label="S_full")
    ax.set_ylabel("enhancement")
    ax.grid(True, which="both")
    ax.legend(frameon=False)


def plot_denominator_panel(
    ax: plt.Axes,
    velocities: np.ndarray,
    denominators: np.ndarray,
) -> None:
    ax.semilogx(velocities, denominators)
    ax.set_ylabel(r"$|1 + u G_{\overline{\rm MS}}|^2$")
    ax.grid(True, which="both")


def plot_ratio_panel(
    ax: plt.Axes,
    velocities: np.ndarray,
    ratio: np.ndarray,
) -> None:
    ax.semilogx(velocities, ratio)
    ax.set_xlabel("single-particle velocity v = p/M")
    ax.set_ylabel("S_full / S_standard")
    ax.grid(True, which="both")


def save_panel_figure(path: Path, draw_panel) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    draw_panel(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    params = benchmark_params()
    velocities = np.logspace(np.log10(1.0e-5), np.log10(0.5), args.n_velocities)
    standard = []
    full = []
    denominators = []

    for v in velocities:
        result = full_enhancement(params, float(v))
        standard.append(result.S_standard)
        full.append(result.S_full)
        denominators.append(result.denominator)

    standard = np.asarray(standard)
    full = np.asarray(full)
    denominators = np.asarray(denominators)
    ratio = full / standard

    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(7.0, 8.0),
        sharex=True,
        constrained_layout=True,
    )

    plot_enhancement_panel(axes[0], velocities, standard, full)
    plot_denominator_panel(axes[1], velocities, denominators)
    plot_ratio_panel(axes[2], velocities, ratio)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / "one_point_enhancement.png"
    pdf_path = args.output_dir / "one_point_enhancement.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    fig.savefig(FIG2_COMBINED_PDF)
    plt.close(fig)

    save_panel_figure(
        FIG2_PANEL_A_PDF,
        lambda ax: plot_enhancement_panel(ax, velocities, standard, full),
    )
    save_panel_figure(
        FIG2_PANEL_B_PDF,
        lambda ax: plot_denominator_panel(ax, velocities, denominators),
    )
    save_panel_figure(
        FIG2_PANEL_C_PDF,
        lambda ax: plot_ratio_panel(ax, velocities, ratio),
    )

    print(f"wrote {png_path}")
    print(f"wrote {pdf_path}")
    print(f"wrote {FIG2_COMBINED_PDF}")
    print(f"wrote {FIG2_PANEL_A_PDF}")
    print(f"wrote {FIG2_PANEL_B_PDF}")
    print(f"wrote {FIG2_PANEL_C_PDF}")
    print(f"v range: {velocities[0]:.6e} to {velocities[-1]:.6e}")
    print(f"S_standard range: {standard.min():.6e} to {standard.max():.6e}")
    print(f"S_full range: {full.min():.6e} to {full.max():.6e}")
    print(f"denominator range: {denominators.min():.6e} to {denominators.max():.6e}")
    print(f"ratio range: {ratio.min():.6e} to {ratio.max():.6e}")


if __name__ == "__main__":
    main()

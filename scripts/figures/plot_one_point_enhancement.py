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


def main() -> None:
    args = parse_args()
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

    axes[0].loglog(velocities, standard, label="S_standard")
    axes[0].loglog(velocities, full, label="S_full")
    axes[0].set_ylabel("enhancement")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    axes[1].semilogx(velocities, denominators)
    axes[1].set_ylabel("|1 + u G_MSbar|^2")
    axes[1].grid(True, which="both", alpha=0.3)

    axes[2].semilogx(velocities, ratio)
    axes[2].set_xlabel("single-particle velocity v = p/M")
    axes[2].set_ylabel("S_full / S_standard")
    axes[2].grid(True, which="both", alpha=0.3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / "one_point_enhancement.png"
    pdf_path = args.output_dir / "one_point_enhancement.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    print(f"wrote {png_path}")
    print(f"wrote {pdf_path}")
    print(f"v range: {velocities[0]:.6e} to {velocities[-1]:.6e}")
    print(f"S_standard range: {standard.min():.6e} to {standard.max():.6e}")
    print(f"S_full range: {full.min():.6e} to {full.max():.6e}")
    print(f"denominator range: {denominators.min():.6e} to {denominators.max():.6e}")
    print(f"ratio range: {ratio.min():.6e} to {ratio.max():.6e}")


if __name__ == "__main__":
    main()

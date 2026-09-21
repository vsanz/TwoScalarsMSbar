#!/usr/bin/env python3
"""Render the stable, equal-coupling perturbative unitarity illustration."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

sys.path.insert(0, str(HERE.parent))
from plot_unitarity_velocity_illustrative_positive_lambda import (  # noqa: E402
    OUTPUT_DIR,
    PAPER_DIR,
    ModelParams,
    contact_coupling_u_msbar,
)
import plot_unitarity_velocity_illustrative_positive_lambda as figure  # noqa: E402


# Numerical third-resonance position used in the repository's Figure-7 scan.
ALPHA = 0.14342589336655795


def benchmark_params() -> tuple[ModelParams, complex]:
    mass = 1000.0
    params = ModelParams(
        M=mass,
        mphi=10.0,
        kappa=mass * math.sqrt(4.0 * math.pi * ALPHA),
        lambda_h=6.0,
        lambda_m=6.0,
        lambda_3=0.0,
        mu=mass,
    )
    return params, contact_coupling_u_msbar(params)


def main() -> None:
    figure.CSV_PATH = OUTPUT_DIR / "unitarity_velocity_illustrative_perturbative_resonance.csv"
    figure.TXT_PATH = OUTPUT_DIR / "unitarity_velocity_illustrative_perturbative_resonance.txt"
    figure.PDF_PATH = PAPER_DIR / "unitarity_velocity_illustrative_perturbative_resonance.pdf"
    figure.PNG_PATH = PAPER_DIR / "unitarity_velocity_illustrative_perturbative_resonance.png"
    figure.KAPPA_LABEL = r"$\kappa=1340\,\mathrm{GeV}$"
    figure.BENCHMARK_TITLE = "Numerical third-resonance unitarity benchmark"
    figure.PLOT_LABEL_TITLE = "numerical third resonance"
    figure.CURVE_V_MIN = 1.0e-5
    figure.benchmark_params = benchmark_params
    figure.main()


if __name__ == "__main__":
    main()

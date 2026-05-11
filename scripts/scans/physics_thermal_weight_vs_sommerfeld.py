#!/usr/bin/env python3
"""Diagnostic plot of thermal weighting vs Sommerfeld enhancement at eta_3 resonance."""

from __future__ import annotations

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement

# Chosen resonant point from zoom scan: lambda_m=1e-4, eta=14.341561, v=1e-4 max S_standard
M = 1000.0
MPHI = 10.0
ETA = 14.341561
ALPHA = ETA * MPHI / M  # alpha = eta * mphi / M
KAPPA = M * math.sqrt(4.0 * math.pi * ALPHA)
LAMBDA_H = 0.1
LAMBDA_M = 1.0e-4
LAMBDA_3 = 0.0
MU = M

PARAMS = ModelParams(
    M=M,
    mphi=MPHI,
    kappa=KAPPA,
    lambda_h=LAMBDA_H,
    lambda_m=LAMBDA_M,
    lambda_3=LAMBDA_3,
    mu=MU,
)

V_VALUES = np.logspace(math.log10(1.0e-5), math.log10(1.0), 200)
X_VALUES = [20.0, 25.0, 30.0]

CSV_FILE = REPO_ROOT / "data" / "physics" / "thermal_weight_vs_sommerfeld_eta3.csv"
PDF_FILE = REPO_ROOT / "figures" / "physics" / "thermal_weight_vs_sommerfeld_eta3.pdf"


def thermal_weight(v: float, x: float) -> float:
    return v**2 * math.exp(-x * v**2)


def compute_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_standard = np.empty_like(V_VALUES)
    s_full = np.empty_like(V_VALUES)
    weights = np.empty((len(V_VALUES), len(X_VALUES)))
    normalized_weights = np.empty_like(weights)
    weighted_standard = np.empty_like(V_VALUES)
    weighted_full = np.empty_like(V_VALUES)

    for i, v in enumerate(V_VALUES):
        enhancement = full_enhancement(PARAMS, float(v))
        s_standard[i] = enhancement.S_standard
        s_full[i] = enhancement.S_full
        for j, x in enumerate(X_VALUES):
            w = thermal_weight(v, x)
            weights[i, j] = w
        # Normalize weights for x=25 (index 1)
        normalized_weights[i, :] = weights[i, :] / weights[:, 1].max()
        weighted_standard[i] = normalized_weights[i, 1] * s_standard[i]
        weighted_full[i] = normalized_weights[i, 1] * s_full[i]

    return V_VALUES, s_standard, s_full, weights, normalized_weights, weighted_standard, weighted_full


def thermal_average(s_values: np.ndarray, weights: np.ndarray, v_values: np.ndarray) -> float:
    integrand = weights * s_values
    numerator = trapezoid(integrand, v_values)
    denominator = trapezoid(weights, v_values)
    return numerator / denominator if denominator != 0 else 0.0


def save_csv(
    v_values: np.ndarray,
    s_standard: np.ndarray,
    s_full: np.ndarray,
    weights: np.ndarray,
    weighted_standard: np.ndarray,
    weighted_full: np.ndarray,
) -> None:
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "v", "S_standard", "S_full",
            "weight_x20", "weight_x25", "weight_x30",
            "weighted_standard", "weighted_full"
        ])
        for i in range(len(v_values)):
            writer.writerow([
                v_values[i], s_standard[i], s_full[i],
                weights[i, 0], weights[i, 1], weights[i, 2],
                weighted_standard[i], weighted_full[i]
            ])


def plot_data(
    v_values: np.ndarray,
    s_standard: np.ndarray,
    s_full: np.ndarray,
    normalized_weights: np.ndarray,
    weighted_standard: np.ndarray,
    weighted_full: np.ndarray,
) -> None:
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(8.0, 12.0), constrained_layout=True)

    # Panel 1: S_standard and S_full
    axes[0].loglog(v_values, s_standard, label="S_standard", color="blue")
    axes[0].loglog(v_values, s_full, label="S_full", color="red", linestyle="--")
    axes[0].set_ylabel("Sommerfeld factor")
    axes[0].set_title("Sommerfeld enhancement at eta_3 resonance")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    # Panel 2: Normalized thermal weights
    for j, x in enumerate(X_VALUES):
        axes[1].loglog(v_values, normalized_weights[:, j], label=f"x={x:g}")
    axes[1].set_ylabel("Normalized thermal weight")
    axes[1].set_title("Thermal weights (normalized to max at x=25)")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    # Panel 3: Weighted enhancements
    axes[2].loglog(v_values, weighted_standard, label="Weighted S_standard", color="blue")
    axes[2].loglog(v_values, weighted_full, label="Weighted S_full", color="red", linestyle="--")
    axes[2].set_xlabel("v")
    axes[2].set_ylabel("Weighted enhancement")
    axes[2].set_title("Thermal-weighted Sommerfeld enhancement (x=25)")
    axes[2].legend()
    axes[2].grid(True, which="both", alpha=0.3)

    PDF_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_FILE)
    plt.close(fig)


def main() -> None:
    v_values, s_standard, s_full, weights, normalized_weights, weighted_standard, weighted_full = compute_data()
    save_csv(v_values, s_standard, s_full, weights, weighted_standard, weighted_full)
    plot_data(v_values, s_standard, s_full, normalized_weights, weighted_standard, weighted_full)

    # Find maxima
    v_max_s = v_values[np.argmax(s_standard)]
    v_max_weight = v_values[np.argmax(weights[:, 1])]  # x=25
    v_max_weighted = v_values[np.argmax(weighted_standard)]  # or weighted_full, similar

    # Thermal averages
    thermal_avg_s_x20 = thermal_average(s_standard, weights[:, 0], v_values)
    thermal_avg_s_x25 = thermal_average(s_standard, weights[:, 1], v_values)
    thermal_avg_s_x30 = thermal_average(s_standard, weights[:, 2], v_values)

    print(f"v where S_standard is maximum: {v_max_s:.6e}")
    print(f"v where thermal weight at x=25 is maximum: {v_max_weight:.6e}")
    print(f"v where thermal_weight*S_standard is maximum: {v_max_weighted:.6e}")
    print(f"Thermal average of S_standard at x=20: {thermal_avg_s_x20:.6e}")
    print(f"Thermal average of S_standard at x=25: {thermal_avg_s_x25:.6e}")
    print(f"Thermal average of S_standard at x=30: {thermal_avg_s_x30:.6e}")

    print(f"wrote {CSV_FILE}")
    print(f"wrote {PDF_FILE}")


if __name__ == "__main__":
    main()

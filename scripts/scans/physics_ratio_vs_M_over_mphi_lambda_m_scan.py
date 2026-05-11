#!/usr/bin/env python3
"""Scan S_full / S_standard as a function of M/mphi with fixed kappa/M = 0.5 and varying lambda_m."""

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

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa

MPHI = 1.0
KAPPA_OVER_M = 0.5
LAMBDA_H = 0.1
LAMBDA_3 = 0.0

X_VALUES = np.logspace(2, 6, 400)
LAMBDA_M_VALUES = [0.0, 1.0, math.pi, 2.0 * math.pi, 4.0 * math.pi]
LAMBDA_M_LABELS = ["0", "1", r"\pi", r"2\pi", r"4\pi"]
VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
VELOCITY_LABELS = ["freezeout", "cluster", "milkyway", "dwarf"]

CSV_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan.csv"
PDF_FILE = REPO_ROOT / "figures" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan.pdf"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan_summary.txt"


def format_v_label(v: float) -> str:
    if v == 0.2:
        return "0.2"
    exponent = int(math.log10(v))
    return rf"10^{{{exponent}}}"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for lambda_m in LAMBDA_M_VALUES:
        for label, v in zip(VELOCITY_LABELS, VELOCITIES):
            for x in X_VALUES:
                M = float(x) * MPHI
                kappa = KAPPA_OVER_M * M
                eta = (1.0 / (4.0 * math.pi)) * (M / MPHI) * (KAPPA_OVER_M ** 2)
                params = ModelParams(
                    M=M,
                    mphi=MPHI,
                    kappa=float(kappa),
                    lambda_h=LAMBDA_H,
                    lambda_m=float(lambda_m),
                    lambda_3=LAMBDA_3,
                    mu=M,
                )
                s_standard = sommerfeld_factor_yukawa(params, float(v))
                enhancement = full_enhancement(params, float(v))
                if s_standard <= 0 or not np.isfinite(s_standard):
                    continue
                if enhancement.S_full <= 0 or not np.isfinite(enhancement.S_full):
                    continue
                if enhancement.denominator <= 0 or not np.isfinite(enhancement.denominator):
                    continue
                ratio = enhancement.S_full / s_standard
                if not np.isfinite(ratio):
                    continue
                rows.append(
                    {
                        "lambda_m": float(lambda_m),
                        "lambda_m_label": str(lambda_m),
                        "M_over_mphi": float(x),
                        "M": float(M),
                        "eta": float(eta),
                        "kappa": float(kappa),
                        "kappa_over_M": float(KAPPA_OVER_M),
                        "velocity_label": label,
                        "v": float(v),
                        "S_standard": float(s_standard),
                        "S_full": float(enhancement.S_full),
                        "ratio": float(ratio),
                        "denominator_abs_squared": float(enhancement.denominator),
                    }
                )
    return rows


def save_csv(rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: list[dict[str, float]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    palette = plt.get_cmap("tab10")

    for ax, label, v in zip(axes.flat, VELOCITY_LABELS, VELOCITIES):
        for idx, (lambda_m, lambda_label) in enumerate(zip(LAMBDA_M_VALUES, LAMBDA_M_LABELS)):
            subset = [row for row in rows if row["velocity_label"] == label and row["lambda_m"] == lambda_m]
            subset.sort(key=lambda row: row["M_over_mphi"])
            xs = np.array([row["M_over_mphi"] for row in subset])
            ratios = np.array([row["ratio"] for row in subset])
            ax.plot(xs, ratios, label=rf"$\lambda_m = {lambda_label}$", color=palette(idx))

        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(rf"$v = {format_v_label(v)}$")
        ax.set_xlabel(r"$M / m_{\phi}$")
        ax.set_ylabel(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
        ax.legend(fontsize="small", loc="best")

    fig.suptitle(r"Ratio vs. $M/m_{\phi}$ with $\kappa/M = 0.5$ and varying $\lambda_m$", y=1.02)
    fig.savefig(PDF_FILE, bbox_inches="tight")
    plt.close(fig)


def summarize_rows(rows: list[dict[str, float]]) -> None:
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write("Ratio vs M/mphi lambda_m scan summary\n")
        for label, v in zip(VELOCITY_LABELS, VELOCITIES):
            handle.write(f"v={v} ({label})\n")
            for lambda_m in LAMBDA_M_VALUES:
                subset = [row for row in rows if row["velocity_label"] == label and row["lambda_m"] == lambda_m]
                if not subset:
                    continue
                min_row = min(subset, key=lambda row: row["ratio"])
                max_row = max(subset, key=lambda row: row["ratio"])
                handle.write(f"  lambda_m={lambda_m:.6e}: min ratio={min_row['ratio']:.6e} at M/mphi={min_row['M_over_mphi']:.6e}, eta={min_row['eta']:.6e}\n")
                handle.write(f"                  max ratio={max_row['ratio']:.6e} at M/mphi={max_row['M_over_mphi']:.6e}, eta={max_row['eta']:.6e}\n")
            handle.write("\n")


def main() -> None:
    print("Computing rows...")
    rows = compute_rows()
    print(f"Computed {len(rows)} rows")
    if rows:
        save_csv(rows)
        print(f"Saved CSV to {CSV_FILE}")
        plot_results(rows)
        print(f"Saved plot to {PDF_FILE}")
        summarize_rows(rows)
        print(f"Saved summary to {SUMMARY_FILE}")
    else:
        print("No valid rows computed.")


if __name__ == "__main__":
    main()

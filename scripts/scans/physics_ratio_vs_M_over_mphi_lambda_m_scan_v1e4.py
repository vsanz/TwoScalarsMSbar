#!/usr/bin/env python3
"""Scan S_full / S_standard as a function of M/mphi for fixed v=1e-4 and varying lambda_m."""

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
V = 1.0e-4
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
KAPPA_OVER_M = 0.5

M_OVER_MPHI_MIN = 300.0
M_OVER_MPHI_MAX = 360.0
X_VALUES = np.linspace(M_OVER_MPHI_MIN, M_OVER_MPHI_MAX, 2000)
LAMBDA_M_VALUES = [0.0, 1.0, math.pi, 2.0 * math.pi, 4.0 * math.pi]
LAMBDA_M_LABELS = ["0", "1", r"\pi", r"2\pi", r"4\pi"]

CSV_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan_v1e4.csv"
PDF_FILE = REPO_ROOT / "figures" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan_v1e4.pdf"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_M_over_mphi_lambda_m_scan_v1e4_summary.txt"


def lambda_label(lambda_m: float) -> str:
    if lambda_m == 0.0:
        return "0"
    if lambda_m == 1.0:
        return "1"
    if lambda_m == math.pi:
        return r"\pi"
    if lambda_m == 2.0 * math.pi:
        return r"2\pi"
    if lambda_m == 4.0 * math.pi:
        return r"4\pi"
    return f"{lambda_m:.3g}"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for lambda_m in LAMBDA_M_VALUES:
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
            s_standard = sommerfeld_factor_yukawa(params, float(V))
            enhancement = full_enhancement(params, float(V))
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
                    "lambda_m_label": lambda_label(lambda_m),
                    "M_over_mphi": float(x),
                    "M": float(M),
                    "mphi": float(MPHI),
                    "eta": float(eta),
                    "kappa": float(kappa),
                    "kappa_over_M": float(KAPPA_OVER_M),
                    "v": float(V),
                    "S_standard": float(s_standard),
                    "S_full": float(enhancement.S_full),
                    "ratio": float(ratio),
                    "denominator_abs_squared": float(enhancement.denominator),
                }
            )
    return rows


def save_csv(rows: list[dict[str, float]]) -> None:
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: list[dict[str, float]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.0), constrained_layout=True)
    palette = plt.get_cmap("tab10")

    for idx, lambda_m in enumerate(LAMBDA_M_VALUES):
        subset = [row for row in rows if row["lambda_m"] == lambda_m]
        subset.sort(key=lambda row: row["M_over_mphi"])
        xs = np.array([row["M_over_mphi"] for row in subset])
        ratios = np.array([row["ratio"] for row in subset])
        ax.plot(xs, ratios, label=rf"$\lambda_m = {lambda_label(lambda_m)}$", color=palette(idx))

    ax.grid(True, which="both", alpha=0.3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"$M / m_{\phi}$")
    ax.set_ylabel(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
    ax.set_title(r"Ratio vs. $M/m_{\phi}$ for fixed $v = 10^{-4}$ and $300 \leq M/m_{\phi} \leq 360$")
    ax.legend(fontsize="small", loc="best")
    fig.savefig(PDF_FILE)
    plt.close(fig)


def summarize_rows(rows: list[dict[str, float]]) -> None:
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write("Ratio vs M/mphi lambda_m scan at v=1e-4 summary\n")
        handle.write(f"Fixed v = {V}, M/mphi range = [{M_OVER_MPHI_MIN}, {M_OVER_MPHI_MAX}]\n")
        for lambda_m in LAMBDA_M_VALUES:
            subset = [row for row in rows if row["lambda_m"] == lambda_m]
            if not subset:
                continue
            min_row = min(subset, key=lambda row: row["ratio"])
            max_row = max(subset, key=lambda row: row["ratio"])
            handle.write(f"lambda_m={lambda_label(lambda_m)}: min ratio={min_row['ratio']:.6e} at M/mphi={min_row['M_over_mphi']:.6e}, eta={min_row['eta']:.6e}\n")
            handle.write(f"                     max ratio={max_row['ratio']:.6e} at M/mphi={max_row['M_over_mphi']:.6e}, eta={max_row['eta']:.6e}\n")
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

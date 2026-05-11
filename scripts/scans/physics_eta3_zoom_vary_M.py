#!/usr/bin/env python3
"""Zoom scan of ratio R(eta,v) = S_full / S_standard close to eta_3, for mphi=1 GeV, varying M, using eta = 1/(4 pi) (kappa/mphi) (kappa/M)."""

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
LAMBDA_H = 0.1
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
M_VALUES = [300.0, 500.0, 1000.0, 5000.0]

ETA_3 = math.pi**2 * 3**2 / 6.0
ETA_MIN = ETA_3 - 0.5
ETA_MAX = ETA_3 + 1.0
ETA_VALUES = np.linspace(ETA_MIN, ETA_MAX, 1000)

VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
VELOCITY_LABELS = ["freezeout", "cluster", "milkyway", "dwarf"]

CSV_FILE = REPO_ROOT / "data" / "physics" / "eta3_zoom_vary_M_new.csv"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "eta3_zoom_vary_M_new_summary.txt"


def format_v_label(v: float) -> str:
    if v == 0.2:
        return "0.2"
    exponent = int(math.log10(v))
    return rf"10^{{{exponent}}}"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for M in M_VALUES:
        mu = M
        for label, v in zip(VELOCITY_LABELS, VELOCITIES):
            for eta in ETA_VALUES:
                kappa_val = math.sqrt(eta * 4.0 * math.pi * MPHI * M)
                gk = kappa_val / M
                alpha = gk**2 / (4.0 * math.pi)
                if alpha >= 1.0 or gk > 1.0:
                    continue
                params = ModelParams(
                    M=M,
                    mphi=MPHI,
                    kappa=float(kappa_val),
                    lambda_h=LAMBDA_H,
                    lambda_m=LAMBDA_M,
                    lambda_3=LAMBDA_3,
                    mu=mu,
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
                        "M": float(M),
                        "eta": float(eta),
                        "kappa": float(kappa_val),
                        "gk": float(gk),
                        "alpha": float(alpha),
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
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: list[dict[str, float]]) -> None:
    for M in M_VALUES:
        fig, ax = plt.subplots(figsize=(8.5, 6.0), constrained_layout=True)
        palette = plt.get_cmap("tab10")

        for idx, (label, v) in enumerate(zip(VELOCITY_LABELS, VELOCITIES)):
            subset = [row for row in rows if row["velocity_label"] == label and row["M"] == M]
            subset.sort(key=lambda row: row["eta"])
            etas = np.array([row["eta"] for row in subset])
            ratios = np.array([row["ratio"] for row in subset])
            color = palette(idx)
            label_text = rf"{label}, $v={format_v_label(v)}$"
            ax.plot(etas, ratios, label=label_text, color=color)

        ax.set_xlim(ETA_MIN, ETA_MAX)
        ax.grid(True, which="both", alpha=0.3)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.axvline(ETA_3, color="red", linestyle="--", linewidth=1.0, label=r"$\eta_3$")

        ax.set_ylabel(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
        ax.set_xlabel(r"$\eta$")
        ax.set_title(rf"Zoom near $\eta_3$, $M = {int(M)}$ GeV")
        ax.legend(fontsize="small", ncol=1, loc="upper right")

        pdf_file = REPO_ROOT / "figures" / "physics" / f"eta3_zoom_M{int(M)}.pdf"
        pdf_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_file)
        plt.close(fig)


def summarize_rows(rows: list[dict[str, float]]) -> None:
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write("Eta3 zoom vary M new summary\n")
        for M in M_VALUES:
            for label, v in zip(VELOCITY_LABELS, VELOCITIES):
                subset = [row for row in rows if row["velocity_label"] == label and row["M"] == M]
                if not subset:
                    continue
                ratios = [row["ratio"] for row in subset]
                min_ratio = min(ratios)
                max_ratio = max(ratios)
                min_row = min(subset, key=lambda row: row["ratio"])
                max_row = max(subset, key=lambda row: row["ratio"])
                max_s_standard = max(row["S_standard"] for row in subset)
                max_s_full = max(row["S_full"] for row in subset)
                handle.write(f"M={int(M)} GeV, v={v} ({label})\n")
                handle.write(f"  min ratio={min_ratio:.6e} at eta={min_row['eta']:.6e}, gk={min_row['gk']:.6e}, alpha={min_row['alpha']:.6e}\n")
                handle.write(f"  max ratio={max_ratio:.6e} at eta={max_row['eta']:.6e}, gk={max_row['gk']:.6e}, alpha={max_row['alpha']:.6e}\n")
                handle.write(f"  max S_standard={max_s_standard:.6e}\n")
                handle.write(f"  max S_full={max_s_full:.6e}\n")
                handle.write("\n")


def main() -> None:
    print("Computing rows...")
    rows = compute_rows()
    print(f"Computed {len(rows)} rows")
    save_csv(rows)
    print(f"Saved CSV to {CSV_FILE}")
    plot_results(rows)
    print("Saved plots")
    summarize_rows(rows)
    print(f"Saved summary to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
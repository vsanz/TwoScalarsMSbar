#!/usr/bin/env python3
"""Scan ratio R(eta,v) = S_full / S_standard for lambda_m = 1.0."""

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

MASS = 1000.0
MPHI = 10.0
LAMBDA_H = 0.1
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU = MASS

ETA_VALUES = np.logspace(np.log10(1.0), np.log10(300.0), 1200)
VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
VELOCITY_LABELS = ["freezeout", "cluster", "milkyway", "dwarf"]
ETA_LINES = [math.pi**2 * n**2 / 6.0 for n in range(1, 11)]

CSV_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_eta_lambda_m1.csv"
PDF_FILE = REPO_ROOT / "figures" / "physics" / "ratio_vs_eta_lambda_m1.pdf"
PNG_FILE = REPO_ROOT / "figures" / "physics" / "ratio_vs_eta_lambda_m1.png"
LOGPDF_FILE = REPO_ROOT / "figures" / "physics" / "ratio_vs_eta_lambda_m1_logratio.pdf"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "ratio_vs_eta_lambda_m1_summary.txt"


def format_v_label(v: float) -> str:
    if v == 0.2:
        return "0.2"
    exponent = int(math.log10(v))
    return rf"10^{{{exponent}}}"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for eta in ETA_VALUES:
            alpha = eta * MPHI / MASS
            if alpha >= 1.0:
                continue
            kappa = MASS * math.sqrt(4.0 * math.pi * alpha)
            gk = kappa / MASS
            params = ModelParams(
                M=MASS,
                mphi=MPHI,
                kappa=float(kappa),
                lambda_h=LAMBDA_H,
                lambda_m=LAMBDA_M,
                lambda_3=LAMBDA_3,
                mu=MU,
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
            inverse_denominator = 1.0 / enhancement.denominator
            if not np.isfinite(ratio) or not np.isfinite(inverse_denominator):
                continue
            rows.append(
                {
                    "eta": float(eta),
                    "alpha": float(alpha),
                    "kappa": float(kappa),
                    "gk": float(gk),
                    "velocity_label": label,
                    "v": float(v),
                    "S_standard": float(s_standard),
                    "S_full": float(enhancement.S_full),
                    "ratio": float(ratio),
                    "denominator_abs_squared": float(enhancement.denominator),
                    "inverse_denominator": float(inverse_denominator),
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

    for idx, (label, v) in enumerate(zip(VELOCITY_LABELS, VELOCITIES)):
        subset = [row for row in rows if row["velocity_label"] == label]
        subset.sort(key=lambda row: row["eta"])
        etas = np.array([row["eta"] for row in subset])
        ratios = np.array([row["ratio"] for row in subset])
        color = palette(idx)
        label_text = rf"{label}, $v={format_v_label(v)}$"
        ax.plot(etas, ratios, label=label_text, color=color)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ETA_VALUES[0], 100.0)
    ax.grid(True, which="both", alpha=0.3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)

    for n, eta_line in enumerate(ETA_LINES, start=1):
        if eta_line < ETA_VALUES[0] or eta_line > 100.0:
            continue
        ax.axvline(eta_line, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(
            eta_line * 1.05,
            0.02,
            rf"$\eta_{{{n}}}$",
            color="gray",
            fontsize=10,
            rotation=90,
            va="bottom",
            ha="left",
            transform=ax.get_xaxis_transform(),
        )

    ax.set_ylabel(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
    ax.set_xlabel(r"$\eta = \frac{\alpha M}{m_{\phi}}$")
    ax.legend(fontsize="small", ncol=1, loc="upper left")

    PDF_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_FILE)
    fig.savefig(PNG_FILE, dpi=180)
    plt.close(fig)


def plot_logratio(rows: list[dict[str, float]]) -> None:
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(8.5, 10.0), constrained_layout=True, sharex=True)
    palette = plt.get_cmap("tab10")

    for idx, (label, v) in enumerate(zip(VELOCITY_LABELS, VELOCITIES)):
        subset = [row for row in rows if row["velocity_label"] == label]
        subset.sort(key=lambda row: row["eta"])
        etas = np.array([row["eta"] for row in subset])
        ratios = np.array([row["ratio"] for row in subset])
        denominators = np.array([row["denominator_abs_squared"] for row in subset])
        color = palette(idx)
        axes[0].plot(etas, ratios, label=f"{label} v={v:g}", color=color)
        axes[1].plot(etas, denominators, label=f"{label}", color=color)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-4, 10.0)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
    axes[0].set_title(r"Log ratio $S_{\mathrm{full}} / S_{\mathrm{standard}}$ vs eta")
    axes[0].legend(fontsize="small", ncol=1, loc="upper left")
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_ylabel(r"$|1 + u G_{\mathrm{MS}}|^2$")
    axes[1].set_xlabel(r"$\eta = \frac{\alpha M}{m_{\phi}}$")
    axes[1].legend(fontsize="small", ncol=1, loc="upper left")

    for ax in axes:
        for n, eta_line in enumerate(ETA_LINES, start=1):
            if eta_line < ETA_VALUES[0] or eta_line > ETA_VALUES[-1]:
                continue
            ax.axvline(eta_line, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
            if n <= 4:
                ax.text(
                    eta_line * 1.05,
                    ax.get_ylim()[1] / (1.2 + 0.15 * n),
                    f"eta_{n}",
                    color="gray",
                    fontsize=8,
                    rotation=90,
                    va="top",
                )

    LOGPDF_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(LOGPDF_FILE)
    plt.close(fig)


def summarize(rows: list[dict[str, float]]) -> str:
    lines = ["Ratio vs eta summary\n"]
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        subset = [row for row in rows if row["velocity_label"] == label]
        if not subset:
            continue
        ratios = np.array([row["ratio"] for row in subset])
        denominators = np.array([row["denominator_abs_squared"] for row in subset])
        inverse_denominators = np.array([row["inverse_denominator"] for row in subset])
        s_standard = np.array([row["S_standard"] for row in subset])
        s_full = np.array([row["S_full"] for row in subset])
        min_ratio_row = min(subset, key=lambda row: row["ratio"])
        max_ratio_row = max(subset, key=lambda row: row["ratio"])
        max_standard_row = max(subset, key=lambda row: row["S_standard"])
        max_full_row = max(subset, key=lambda row: row["S_full"])
        abs_diff = np.max(np.abs(ratios - inverse_denominators))
        rel_diff = np.max(np.abs(ratios - inverse_denominators) / np.abs(inverse_denominators))

        lines.append(f"v={v:g} ({label})\n")
        lines.append(f"  ratio: min={ratios.min():.6e} at eta={min_ratio_row['eta']:.6e}, max={ratios.max():.6e} at eta={max_ratio_row['eta']:.6e}\n")
        lines.append(f"  max S_standard={max_standard_row['S_standard']:.6e} at eta={max_standard_row['eta']:.6e}\n")
        lines.append(f"  max S_full={max_full_row['S_full']:.6e} at eta={max_full_row['eta']:.6e}\n")
        lines.append(f"  max denominator={denominators.max():.6e}, min denominator={denominators.min():.6e}\n")
        lines.append(f"  consistency: max_abs_difference={abs_diff:.6e}, max_relative_difference={rel_diff:.6e}\n")
        lines.append("\n")
    return "".join(lines)


def main() -> None:
    rows = compute_rows()
    if not rows:
        raise RuntimeError("No valid points were generated.")
    save_csv(rows)
    plot_results(rows)
    plot_logratio(rows)
    summary_text = summarize(rows)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary_text)
    print(summary_text)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {PDF_FILE}")
    print(f"wrote {PNG_FILE}")
    print(f"wrote {LOGPDF_FILE}")
    print(f"wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

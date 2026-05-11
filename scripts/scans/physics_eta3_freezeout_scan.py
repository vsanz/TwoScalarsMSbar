#!/usr/bin/env python3
"""Freeze-out-like velocity scan for the eta_3 resonance."""

from __future__ import annotations

import csv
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
from simp.sommerfeld import full_enhancement

MASS = 1000.0
MPHI = 10.0
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
MU = MASS
LAMBDA_M_VALUES = [1.0e-4, 1.0e-2, 1.0e-1, 1.0]
VELOCITIES = [0.05, 0.1, 0.2, 0.3]
ETA_VALUES = np.linspace(12.0, 17.0, 1500)
ETA_3 = 9.0 * np.pi**2 / 6.0

CSV_FILE = REPO_ROOT / "data" / "physics" / "eta3_freezeout_velocity_scan.csv"
RATIO_PDF = REPO_ROOT / "figures" / "physics" / "eta3_freezeout_ratio.pdf"
_SSTANDARD_PDF = REPO_ROOT / "figures" / "physics" / "eta3_freezeout_Sstandard.pdf"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "eta3_freezeout_velocity_scan_summary.txt"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for v in VELOCITIES:
        for lambda_m in LAMBDA_M_VALUES:
            for eta in ETA_VALUES:
                alpha = eta * MPHI / MASS
                if alpha > 1.0:
                    continue
                kappa = MASS * np.sqrt(4.0 * np.pi * alpha)
                params = ModelParams(
                    M=MASS,
                    mphi=MPHI,
                    kappa=float(kappa),
                    lambda_h=LAMBDA_H,
                    lambda_m=float(lambda_m),
                    lambda_3=LAMBDA_3,
                    mu=MU,
                )
                enhancement = full_enhancement(params, float(v))
                ratio = enhancement.S_full / enhancement.S_standard
                rows.append(
                    {
                        "M": MASS,
                        "mphi": MPHI,
                        "lambda_h": LAMBDA_H,
                        "lambda_3": LAMBDA_3,
                        "mu": MU,
                        "v": float(v),
                        "lambda_m": float(lambda_m),
                        "eta": float(eta),
                        "alpha": params.alpha,
                        "kappa": float(kappa),
                        "kappa_over_M": float(kappa / MASS),
                        "S_standard": enhancement.S_standard,
                        "S_full": enhancement.S_full,
                        "denominator_abs_squared": enhancement.denominator,
                        "ratio_full_to_standard": ratio,
                    }
                )
    return rows


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_plot_data(rows: list[dict[str, float]], key: str) -> dict[tuple[float, float], tuple[np.ndarray, np.ndarray]]:
    data: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
    for v in VELOCITIES:
        for lambda_m in LAMBDA_M_VALUES:
            selected = [row for row in rows if np.isclose(row["v"], v) and np.isclose(row["lambda_m"], lambda_m)]
            selected.sort(key=lambda row: row["eta"])
            if not selected:
                continue
            eta_values = np.array([row["eta"] for row in selected])
            y_values = np.array([row[key] for row in selected])
            data[(v, lambda_m)] = (eta_values, y_values)
    return data


def save_ratio_figure(rows: list[dict[str, float]]) -> None:
    data = format_plot_data(rows, "ratio_full_to_standard")
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10.0, 8.0), constrained_layout=True, sharex=True)
    axes_flat = axes.ravel()
    palette = plt.get_cmap("tab10")

    for idx, v in enumerate(VELOCITIES):
        ax = axes_flat[idx]
        for lm_index, lambda_m in enumerate(LAMBDA_M_VALUES):
            eta_values, ratio_values = data[(v, lambda_m)]
            ax.plot(
                eta_values,
                ratio_values,
                color=palette(lm_index),
                label=f"lambda_m={lambda_m:g}",
            )
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.axvline(ETA_3, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"v = {v:g}")
        ax.grid(True, which="both", alpha=0.3)
        if idx % 2 == 0:
            ax.set_ylabel("S_full / S_standard")
        if idx >= 2:
            ax.set_xlabel("eta = alpha M / m_phi")
        ax.legend(fontsize="small")

    fig.suptitle("eta_3 freeze-out velocity scan: ratio")
    RATIO_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(RATIO_PDF)
    plt.close(fig)


def save_Sstandard_figure(rows: list[dict[str, float]]) -> None:
    data = format_plot_data(rows, "S_standard")
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10.0, 8.0), constrained_layout=True, sharex=True)
    axes_flat = axes.ravel()
    palette = plt.get_cmap("tab10")

    for idx, v in enumerate(VELOCITIES):
        ax = axes_flat[idx]
        for lm_index, lambda_m in enumerate(LAMBDA_M_VALUES):
            eta_values, s_values = data[(v, lambda_m)]
            ax.plot(
                eta_values,
                s_values,
                color=palette(lm_index),
                label=f"lambda_m={lambda_m:g}",
            )
        ax.axvline(ETA_3, color="gray", linestyle="--", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(f"v = {v:g}")
        ax.grid(True, which="both", alpha=0.3)
        if idx % 2 == 0:
            ax.set_ylabel("S_standard")
        if idx >= 2:
            ax.set_xlabel("eta = alpha M / m_phi")
        ax.legend(fontsize="small")

    fig.suptitle("eta_3 freeze-out velocity scan: standard Sommerfeld")
    _SSTANDARD_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_SSTANDARD_PDF)
    plt.close(fig)


def build_summary(rows: list[dict[str, float]]) -> str:
    ratios = np.array([row["ratio_full_to_standard"] for row in rows])
    min_ratio = float(ratios.min())
    max_ratio = float(ratios.max())
    min_point = min(rows, key=lambda row: row["ratio_full_to_standard"])
    max_point = max(rows, key=lambda row: row["ratio_full_to_standard"])

    summary_lines = [
        "eta_3 freeze-out velocity scan summary\n",
        f"velocities = {VELOCITIES}\n",
        f"lambda_m values = {LAMBDA_M_VALUES}\n",
        f"eta range = {ETA_VALUES[0]:.2f} to {ETA_VALUES[-1]:.2f}\n",
        "\n",
        f"minimum S_full/S_standard = {min_ratio:.6e} at v={min_point['v']:.2g}, lambda_m={min_point['lambda_m']:.1e}, eta={min_point['eta']:.6f}\n",
        f"maximum S_full/S_standard = {max_ratio:.6e} at v={max_point['v']:.2g}, lambda_m={max_point['lambda_m']:.1e}, eta={max_point['eta']:.6f}\n",
        "\n",
    ]

    if min_ratio < 0.5 or max_ratio > 2.0:
        summary_lines.append(
            "Order-one factorisation breakdown is still present at freeze-out-like velocities.\n"
        )
    else:
        summary_lines.append(
            "The order-one factorisation breakdown disappears by freeze-out-like velocities; the full and standard enhancements remain close to each other.\n"
        )

    summary_lines.append("\nDetails by velocity:\n")
    for v in VELOCITIES:
        selected = [row for row in rows if np.isclose(row["v"], v)]
        ratios_v = np.array([row["ratio_full_to_standard"] for row in selected])
        summary_lines.append(
            f"  v = {v:g}: ratio range = {ratios_v.min():.6e} to {ratios_v.max():.6e}\n"
        )

    return "".join(summary_lines)


def main() -> None:
    rows = compute_rows()
    if not rows:
        raise RuntimeError("No valid points were found for alpha <= 1.")
    save_csv(CSV_FILE, rows)
    save_ratio_figure(rows)
    save_Sstandard_figure(rows)
    summary_text = build_summary(rows)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary_text)
    print(summary_text)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {RATIO_PDF}")
    print(f"wrote {_SSTANDARD_PDF}")
    print(f"wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

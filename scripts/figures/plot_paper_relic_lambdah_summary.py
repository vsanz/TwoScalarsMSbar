#!/usr/bin/env python3
"""Create a paper-style summary figure for the lambda_h relic scan."""

from __future__ import annotations

import csv
import os
import sys
from math import pi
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
from simp.tree_level import sigma_ann_v_tree

SCAN_CSV = REPO_ROOT / "data" / "physics" / "relic_scan_lambda_h_eta3.csv"
OUT_DIR = REPO_ROOT / "figures" / "paper"
OUT_PDF = OUT_DIR / "relic_lambdah_scan_summary.pdf"
OUT_PNG = OUT_DIR / "relic_lambdah_scan_summary.png"
RATIO_ONLY_PDF = OUT_DIR / "relic_lambdah_ratio_only.pdf"
RATIO_ONLY_PNG = OUT_DIR / "relic_lambdah_ratio_only.png"
FIG3_COMBINED_PDF = OUT_DIR / "fig3_combined.pdf"
FIG3_PANEL_A_PDF = OUT_DIR / "fig3_panel_a.pdf"
FIG3_PANEL_B_PDF = OUT_DIR / "fig3_panel_b.pdf"
FIG3_PANEL_C_PDF = OUT_DIR / "fig3_panel_c.pdf"

X_PROBES = [20.0, 30.0, 100.0, 1.0e3, 1.0e4, 1.0e5]
LAMBDA_BOUNDARY = 4.0 * pi
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]


def set_lambdah_axis(ax: plt.Axes) -> None:
    ticks = [-LAMBDA_BOUNDARY, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, LAMBDA_BOUNDARY]
    labels = [r"$-4\pi$", r"$-3$", r"$-1$", r"$-0.1$", r"$0$", r"$0.1$", r"$1$", r"$3$", r"$4\pi$"]
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(-15.0, 15.0)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.025,
        0.96,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )


def plot_ratio_panel(
    ax: plt.Axes,
    rows: list[dict[str, float | bool | str]],
    *,
    standalone: bool = False,
) -> None:
    eta_values = sorted({float(row["eta_over_eta3"]) for row in rows})
    y_max = max(float(row["ratio_full_standard"]) for row in rows) * 1.25

    for index, eta in enumerate(eta_values):
        selected = sorted(
            [row for row in rows if np.isclose(float(row["eta_over_eta3"]), eta)],
            key=lambda row: float(row["lambda_h"]),
        )
        x = np.array([float(row["lambda_h"]) for row in selected])
        y = np.array([float(row["ratio_full_standard"]) for row in selected])
        ax.plot(x, y, marker="o", ms=4.2 if not standalone else 4.8, color=COLORS[index], label=fr"${eta:.2f}$")

    ax.axhspan(1.0, y_max, color="#009E73", alpha=0.08, lw=0)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.1)
    ax.axvline(LAMBDA_BOUNDARY, color="0.25", linestyle=":", linewidth=1.3)
    ax.axvspan(LAMBDA_BOUNDARY, 15.0, color="0.5", alpha=0.10, lw=0)
    ax.annotate(
        r"$4\pi$",
        xy=(LAMBDA_BOUNDARY, 0.22 * y_max),
        xytext=(7.3, 0.28 * y_max),
        arrowprops={"arrowstyle": "-", "color": "0.25", "lw": 0.9},
        fontsize=9.0 if not standalone else 11.0,
        color="0.2",
        ha="center",
    )
    set_lambdah_axis(ax)
    ax.set_ylim(0.18, y_max)
    ax.set_xlabel(r"$\lambda_h$")
    ax.set_ylabel(r"$\Omega_{\rm full}/\Omega_{\rm standard}$")
    ax.grid(True, which="major", color="0.86", linewidth=0.7)
    ax.grid(True, which="minor", color="0.93", linewidth=0.45)
    ax.legend(
        title=r"$\eta/\eta_3$",
        frameon=False,
        ncols=2 if standalone else 1,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.72 if not standalone else 0.98),
        columnspacing=1.0,
        handlelength=1.6,
    )


def read_rows(path: Path) -> list[dict[str, float | bool | str]]:
    rows: list[dict[str, float | bool | str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, float | bool | str] = {}
            for key, value in raw.items():
                if key == "stable_simple":
                    row[key] = value == "True"
                elif key == "converged_flag":
                    row[key] = value
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def suffix_for_x(x: float) -> str:
    return f"{x:g}".replace("+", "").replace(".", "p")


def params_from_row(row: dict[str, float | bool | str]) -> ModelParams:
    return ModelParams(
        M=float(row["M"]),
        mphi=float(row["mphi"]),
        kappa=float(row["kappa"]),
        lambda_h=float(row["lambda_h"]),
        lambda_m=float(row["lambda_m"]),
        lambda_3=float(row["lambda_3"]),
        mu=float(row["mu"]),
    )


def contact_panel_arrays(
    rows: list[dict[str, float | bool | str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eta3_rows = sorted(
        [row for row in rows if np.isclose(float(row["eta_over_eta3"]), 1.0)],
        key=lambda row: float(row["lambda_h"]),
    )
    lambda_h = np.array([float(row["lambda_h"]) for row in eta3_rows])
    re_u = np.array([float(row["Re_u"]) for row in eta3_rows])
    minus_im_u = np.array([-float(row["Im_u"]) for row in eta3_rows])
    return lambda_h, re_u, minus_im_u


def plot_contact_panel(
    ax: plt.Axes,
    rows: list[dict[str, float | bool | str]],
) -> None:
    lambda_h, re_u, minus_im_u = contact_panel_arrays(rows)
    line_re, = ax.plot(lambda_h, re_u, marker="o", ms=4.0, color="#0072B2", label=r"${\rm Re}\,u$")
    set_lambdah_axis(ax)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axvline(LAMBDA_BOUNDARY, color="0.25", linestyle=":", linewidth=1.1)
    ax.axvspan(LAMBDA_BOUNDARY, 15.0, color="0.5", alpha=0.10, lw=0)
    ax.set_xlabel(r"$\lambda_h$")
    ax.set_ylabel(r"$u_{\overline{\rm MS}}\ [{\rm GeV}^{-2}]$")
    ax.grid(True, which="major", color="0.86", linewidth=0.7)
    ax.grid(True, which="minor", color="0.93", linewidth=0.45)
    ax2 = ax.twinx()
    line_im, = ax2.plot(
        lambda_h,
        minus_im_u,
        marker="s",
        ms=3.8,
        color="#D55E00",
        label=r"$-{\rm Im}\,u$",
    )
    ax2.set_ylabel(r"$-{\rm Im}\,u\ [{\rm GeV}^{-2}]$", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")
    ax2.grid(False)
    ax.legend(
        [line_re, line_im],
        [r"${\rm Re}\,u$", r"$-{\rm Im}\,u$"],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.08, 0.82),
    )


def thermal_panel_arrays(
    row: dict[str, float | bool | str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    best_params = params_from_row(row)
    sigma_tree = sigma_ann_v_tree(best_params)
    x_probe = np.array(X_PROBES, dtype=float)
    standard_over_tree = np.array(
        [float(row[f"thermal_standard_over_tree_at_x_{suffix_for_x(x)}"]) for x in x_probe]
    )
    full_over_standard = np.array(
        [float(row[f"thermal_full_over_standard_at_x_{suffix_for_x(x)}"]) for x in x_probe]
    )
    thermal_standard = sigma_tree * standard_over_tree
    thermal_full = thermal_standard * full_over_standard
    return x_probe, np.full_like(x_probe, sigma_tree), thermal_standard, thermal_full


def plot_thermal_panel(
    ax_top: plt.Axes,
    ax_bottom: plt.Axes,
    row: dict[str, float | bool | str],
) -> None:
    x_probe, thermal_tree, thermal_standard, thermal_full = thermal_panel_arrays(row)
    full_over_standard = thermal_full / thermal_standard

    ax_top.loglog(x_probe, thermal_tree, marker="o", ms=4.0, color="#0072B2", label="tree")
    ax_top.loglog(x_probe, thermal_standard, marker="o", ms=4.0, color="#009E73", label="standard")
    ax_top.loglog(x_probe, thermal_full, marker="o", ms=4.0, color="#D55E00", label="full")
    ax_top.set_ylabel(r"$\langle\sigma v_{\rm rel}\rangle\ [{\rm GeV}^{-2}]$")
    ax_top.grid(True, which="major", color="0.86", linewidth=0.7)
    ax_top.grid(True, which="minor", color="0.93", linewidth=0.45)
    ax_top.tick_params(labelbottom=False)
    ax_top.text(
        0.16,
        0.81,
        r"$\eta/\eta_3=1.06,\ \lambda_h=4\pi$",
        transform=ax_top.transAxes,
        fontsize=8.8,
        color="0.2",
    )
    ax_top.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.08, 0.78), handlelength=1.6)

    ax_bottom.semilogx(x_probe, full_over_standard, marker="o", ms=4.0, color="black")
    ax_bottom.axhline(1.0, color="0.45", linestyle="--", linewidth=1.0)
    ax_bottom.set_xlabel(r"$x=M/T$")
    ax_bottom.set_ylabel(r"$\langle\sigma v\rangle_{\rm full}/\langle\sigma v\rangle_{\rm standard}$")
    ax_bottom.grid(True, which="major", color="0.86", linewidth=0.7)
    ax_bottom.grid(True, which="minor", color="0.93", linewidth=0.45)
    ax_bottom.set_xlim(min(x_probe), max(x_probe))
    ax_bottom.set_ylim(0.0, 0.3)


def make_figure(rows: list[dict[str, float | bool | str]]) -> tuple[dict[str, float | bool | str], dict[str, float | bool | str]]:
    max_row = max(rows, key=lambda row: float(row["ratio_full_standard"]))
    min_row = min(rows, key=lambda row: float(row["ratio_full_standard"]))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(13.8, 3.9), constrained_layout=True)
    outer = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.95, 1.32], wspace=0.32)
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    right = outer[0, 2].subgridspec(2, 1, height_ratios=[2.25, 1.0], hspace=0.06)
    ax_c = fig.add_subplot(right[0, 0])
    ax_c_ratio = fig.add_subplot(right[1, 0], sharex=ax_c)

    plot_ratio_panel(ax_a, rows)
    add_panel_label(ax_a, "(a)")
    plot_contact_panel(ax_b, rows)
    add_panel_label(ax_b, "(b)")
    plot_thermal_panel(ax_c, ax_c_ratio, max_row)
    add_panel_label(ax_c, "(c)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG3_COMBINED_PDF, bbox_inches="tight")
    plt.close(fig)
    return max_row, min_row


def make_ratio_only(rows: list[dict[str, float | bool | str]]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.7), constrained_layout=True)
    plot_ratio_panel(ax, rows, standalone=True)
    fig.savefig(RATIO_ONLY_PDF, bbox_inches="tight")
    fig.savefig(RATIO_ONLY_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG3_PANEL_A_PDF, bbox_inches="tight")
    plt.close(fig)


def make_contact_only(rows: list[dict[str, float | bool | str]]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.7), constrained_layout=True)
    plot_contact_panel(ax, rows)
    fig.savefig(FIG3_PANEL_B_PDF, bbox_inches="tight")
    plt.close(fig)


def make_thermal_only(row: dict[str, float | bool | str]) -> None:
    fig = plt.figure(figsize=(6.8, 5.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[2.25, 1.0], hspace=0.06)
    ax_top = fig.add_subplot(grid[0, 0])
    ax_bottom = fig.add_subplot(grid[1, 0], sharex=ax_top)
    plot_thermal_panel(ax_top, ax_bottom, row)
    fig.savefig(FIG3_PANEL_C_PDF, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = read_rows(SCAN_CSV)
    max_row, min_row = make_figure(rows)
    make_ratio_only(rows)
    make_contact_only(rows)
    make_thermal_only(max_row)
    print(f"saved PDF: {OUT_PDF}")
    print(f"saved PNG: {OUT_PNG}")
    print(f"saved ratio-only PDF: {RATIO_ONLY_PDF}")
    print(f"saved ratio-only PNG: {RATIO_ONLY_PNG}")
    print(f"saved combined panel export: {FIG3_COMBINED_PDF}")
    print(f"saved panel export: {FIG3_PANEL_A_PDF}")
    print(f"saved panel export: {FIG3_PANEL_B_PDF}")
    print(f"saved panel export: {FIG3_PANEL_C_PDF}")
    print(
        "maximum Omega_full/Omega_standard: "
        f"{float(max_row['ratio_full_standard']):.8e} "
        f"at eta/eta3={float(max_row['eta_over_eta3']):.6f}, "
        f"lambda_h={float(max_row['lambda_h']):.8e}"
    )
    print(
        "minimum Omega_full/Omega_standard: "
        f"{float(min_row['ratio_full_standard']):.8e} "
        f"at eta/eta3={float(min_row['eta_over_eta3']):.6f}, "
        f"lambda_h={float(min_row['lambda_h']):.8e}"
    )


if __name__ == "__main__":
    main()

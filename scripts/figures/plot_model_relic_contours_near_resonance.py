#!/usr/bin/env python3
"""Plot near-third-resonance model relic contours in the (kappa, lambda_m) plane."""

from __future__ import annotations

import argparse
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

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DEFAULT_INPUT = REPO_ROOT / "outputs" / "model_resonance" / "relic_contours_lambda_m_kappa.csv"
DEFAULT_OUTPUT = REPO_ROOT / "figures" / "model_relic_contours_lambda_m_kappa_third_resonance"
DEFAULT_RATIO_OUTPUT = REPO_ROOT / "figures" / "model_lambda_m_target_ratio_third_resonance"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ratio-output", type=Path, default=DEFAULT_RATIO_OUTPUT)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (float(row["M_GeV"]), float(row["kappa_GeV"]), row["branch_standard"], row["branch_full"]))
    return rows


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def segment_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray, *, color: str, linestyle: str, alpha: float, label: str | None = None) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & mask
    start = None
    used = False
    for index, ok in enumerate(finite):
        if ok and start is None:
            start = index
        at_end = index == len(finite) - 1
        if start is not None and ((not ok) or at_end):
            stop = index + 1 if ok and at_end else index
            ax.plot(x[start:stop], y[start:stop], color=color, linestyle=linestyle, alpha=alpha, label=(label if not used else None))
            used = True
            start = None


def mass_title(M: float) -> str:
    if math.isclose(M, 1000.0):
        return r"$M=1\,\mathrm{TeV}$"
    if math.isclose(M, 3000.0):
        return r"$M=3\,\mathrm{TeV}$"
    return rf"$M={int(M):d}\,\mathrm{{GeV}}$"


def plot_main(rows: list[dict[str, str]], out_base: Path) -> None:
    configure_matplotlib()
    masses = [300.0, 500.0, 1000.0, 3000.0]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), sharex=False, sharey=False, constrained_layout=True)
    color_standard = "#1b9e77"
    color_full = "#d95f02"
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]

    for panel_index, (ax, M) in enumerate(zip(axes.flat, masses)):
        subset = [row for row in rows if math.isclose(float(row["M_GeV"]), M)]
        subset.sort(key=lambda row: (row["branch_standard"] or row["branch_full"], float(row["kappa_GeV"])))
        branches = sorted({row["branch_standard"] for row in subset if row["branch_standard"]} | {row["branch_full"] for row in subset if row["branch_full"]})
        window = next(row for row in subset if np.isfinite(float(row["kappa_left"])))
        local_values = [
            float(row[field])
            for row in subset
            if row["validity_status"] == "ok"
            for field in ("lambda_m_standard", "lambda_m_full")
            if np.isfinite(float(row[field]))
        ]
        local_min = min(local_values)
        local_max = max(local_values)
        local_pad = 0.14 * (local_max - local_min if local_max > local_min else max(abs(local_max), 0.2))
        ax.axvspan(float(window["kappa_left"]), float(window["kappa_right"]), color="0.75", alpha=0.12, lw=0, zorder=0)
        ax.axvline(float(window["kappa_left"]), color="0.7", linestyle=":", linewidth=1.0, zorder=0)
        ax.axvline(float(window["kappa_peak"]), color="0.5", linestyle="-", linewidth=1.1, zorder=0)
        ax.axvline(float(window["kappa_right"]), color="0.7", linestyle=":", linewidth=1.0, zorder=0)
        for branch_index, branch in enumerate(branches):
            curve = [row for row in subset if row["branch_standard"] == branch or row["branch_full"] == branch]
            curve.sort(key=lambda row: float(row["kappa_GeV"]))
            x = np.asarray([float(row["kappa_GeV"]) for row in curve], dtype=float)
            y_standard = np.asarray([float(row["lambda_m_standard"]) for row in curve], dtype=float)
            y_full = np.asarray([float(row["lambda_m_full"]) for row in curve], dtype=float)
            mask = np.asarray([row["validity_status"] == "ok" for row in curve], dtype=bool)
            alpha = 1.0 if branch_index == 0 else 0.72
            segment_plot(ax, x, y_standard, mask, color=color_standard, linestyle="--", alpha=alpha, label="standard" if branch_index == 0 else None)
            segment_plot(ax, x, y_full, mask, color=color_full, linestyle="-", alpha=alpha, label="full" if branch_index == 0 else None)
        ax.set_title(mass_title(M))
        ax.text(
            0.03,
            0.96,
            panel_labels[panel_index],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.4},
        )
        ax.set_xlabel(r"$\kappa\ [\mathrm{GeV}]$")
        ax.set_ylabel(r"$\lambda_m$")
        ax.grid(True, which="major", linestyle=":", alpha=0.28)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlim(float(window["kappa_left"]) - 0.18 * (float(window["kappa_right"]) - float(window["kappa_left"])), float(window["kappa_right"]) + 0.18 * (float(window["kappa_right"]) - float(window["kappa_left"])))
        ax.set_ylim(local_min - local_pad, local_max + local_pad)
        if panel_index % 2 == 1:
            ax.set_ylabel("")

    handles = [
        Line2D([0], [0], color=color_standard, lw=2.0, ls="--", label=r"standard: $\Omega_\chi h^2=0.12$"),
        Line2D([0], [0], color=color_full, lw=2.0, ls="-", label=r"full: $\Omega_\chi h^2=0.12$"),
        Line2D([0], [0], color="0.72", lw=6.0, alpha=0.25, label="third-resonance band"),
    ]
    fig.legend(handles=handles, loc="center left", ncol=1, frameon=False, bbox_to_anchor=(1.005, 0.55))
    fig.text(0.5, 1.01, r"$m_\phi=10\,\mathrm{GeV}$, $\lambda_h=4$, $\lambda_3=0$", ha="center", va="bottom", fontsize=10.5)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_ratio(rows: list[dict[str, str]], out_base: Path) -> None:
    configure_matplotlib()
    masses = [300.0, 500.0, 1000.0, 3000.0]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    colors = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a"]
    for color, M in zip(colors, masses):
        subset = [
            row for row in rows
            if math.isclose(float(row["M_GeV"]), M)
            and row["validity_status"] == "ok"
            and np.isfinite(float(row["lambda_m_standard"]))
            and abs(float(row["lambda_m_standard"])) > 1.0e-10
            and row["branch_standard"] == row["branch_full"]
        ]
        if not subset:
            continue
        branch_labels = sorted({row["branch_standard"] for row in subset})
        for branch_index, branch in enumerate(branch_labels):
            curve = [row for row in subset if row["branch_standard"] == branch]
            curve.sort(key=lambda row: float(row["kappa_GeV"]))
            window = curve[0]
            kpeak = float(window["kappa_peak"])
            x = np.asarray([float(row["kappa_GeV"]) / kpeak for row in curve], dtype=float)
            y = np.asarray([float(row["lambda_m_full"]) / float(row["lambda_m_standard"]) for row in curve], dtype=float)
            ax.plot(x, y, color=color, alpha=1.0 if branch_index == 0 else 0.72, label=mass_title(M) if branch_index == 0 else None)
    ax.axhline(1.0, color="0.5", linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"$\kappa/\kappa_{\rm peak}$")
    ax.set_ylabel(r"$\lambda_{m,\rm full}/\lambda_{m,\rm standard}$")
    ax.grid(True, which="major", linestyle=":", alpha=0.28)
    ax.legend(frameon=False, loc="best")
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    plot_main(rows, args.output)
    plot_ratio(rows, args.ratio_output)
    print(f"wrote {args.output.with_suffix('.pdf')}")
    print(f"wrote {args.ratio_output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

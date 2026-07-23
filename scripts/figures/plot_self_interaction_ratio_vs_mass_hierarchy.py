#!/usr/bin/env python3
"""Plot the fixed-coupling self-interaction ratio and absolute diagnostics."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any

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

DEFAULT_INPUT = REPO_ROOT / "outputs" / "self_interactions" / "self_interaction_ratio_vs_mass_hierarchy.csv"
RATIO_PDF = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy.pdf"
RATIO_PNG = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy.png"
ABS_PDF = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy.pdf"
ABS_PNG = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy.png"
UNMASKED_PDF = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy_unmasked.pdf"
UNMASKED_PNG = REPO_ROOT / "figures" / "self_interaction_ratio_vs_mass_hierarchy_unmasked.png"
VELOCITY_STYLES = {
    1.0e-4: (r"$v=10^{-4}$", "#1b9e77"),
    1.0e-3: (r"$v=10^{-3}$", "#d95f02"),
    1.0e-2: (r"$v=10^{-2}$", "#7570b3"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def filter_main_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        if str(row["validity_status"]) != "ok":
            continue
        velocity = float(row["v"])
        if velocity not in VELOCITY_STYLES:
            continue
        selected.append(
            {
                **row,
                "M_over_mphi": float(row["M_over_mphi"]),
                "v": velocity,
                "ratio_full_to_Reu0": float(row["ratio_full_to_Reu0"]),
                "sigma_el_full_over_M_cm2_per_g": float(row["sigma_el_full_over_M_cm2_per_g"]),
                "sigma_el_Reu0_over_M_cm2_per_g": float(row["sigma_el_Reu0_over_M_cm2_per_g"]),
                "masked": str(row["masked"]).lower() == "true",
                "unitarity_fraction_full": float(row["unitarity_fraction_full"]),
                "unitarity_fraction_reference": float(row["unitarity_fraction_reference"]),
            }
        )
    selected.sort(key=lambda row: (row["v"], row["M_over_mphi"]))
    return selected


def segmented_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, mask: np.ndarray, label: str, color: str) -> None:
    active = (~mask) & np.isfinite(x) & np.isfinite(y)
    start = None
    first = True
    for idx, ok in enumerate(active):
        if ok and start is None:
            start = idx
        if start is not None and ((not ok) or idx == len(active) - 1):
            stop = idx + 1 if ok and idx == len(active) - 1 else idx
            ax.plot(x[start:stop], y[start:stop], color=color, label=label if first else None)
            first = False
            start = None


def ratio_representation(rows: list[dict[str, Any]]) -> str:
    values = np.asarray(
        [
            float(row["ratio_full_to_Reu0"])
            for row in rows
            if not bool(row["masked"]) and np.isfinite(float(row["ratio_full_to_Reu0"])) and float(row["ratio_full_to_Reu0"]) > 0.0
        ],
        dtype=float,
    )
    if values.size == 0:
        return "ratio_log"
    return "log10_ratio" if float(np.max(values) / np.min(values)) > 1.0e8 else "ratio_log"


def plot_ratio(rows: list[dict[str, Any]], out_pdf: Path, out_png: Path, *, masked: bool) -> str:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    representation = ratio_representation(rows) if masked else "ratio_log"
    for velocity in sorted(VELOCITY_STYLES):
        label, color = VELOCITY_STYLES[velocity]
        curve = [row for row in rows if math.isclose(float(row["v"]), velocity)]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        y_raw = np.asarray([float(row["ratio_full_to_Reu0"]) for row in curve], dtype=float)
        mask = np.asarray([bool(row["masked"]) for row in curve], dtype=bool) if masked else np.zeros(len(curve), dtype=bool)
        if representation == "log10_ratio":
            y = np.where(y_raw > 0.0, np.log10(y_raw), np.nan)
        else:
            y = y_raw
        segmented_plot(ax, x, y, mask=mask, label=label, color=color)

    ax.set_xlim(30.0, 300.0)
    ax.set_xlabel(r"$M/m_\phi$")
    if representation == "log10_ratio":
        ax.set_ylabel(r"$\log_{10}\!\left(\sigma_{\rm el,full}^{(s)}/\sigma_{\rm el,\,Re\,u=0}^{(s)}\right)$")
        ax.axhline(0.0, color="0.45", linestyle="--", linewidth=1.1)
    else:
        ax.set_yscale("log")
        ax.set_ylabel(r"$\sigma_{\rm el,full}^{(s)}/\sigma_{\rm el,\,Re\,u=0}^{(s)}$")
        ax.axhline(1.0, color="0.45", linestyle="--", linewidth=1.1)
    ax.grid(True, which="major", linestyle=":", alpha=0.25)
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.8")
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return representation


def plot_absolute(rows: list[dict[str, Any]], out_pdf: Path, out_png: Path) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.axhspan(0.1, 1.0, color="#fdd9a0", alpha=0.28, zorder=0)
    for velocity in sorted(VELOCITY_STYLES):
        label, color = VELOCITY_STYLES[velocity]
        curve = [row for row in rows if math.isclose(float(row["v"]), velocity)]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        y = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
        segmented_plot(ax, x, y, mask=np.zeros(len(curve), dtype=bool), label=label, color=color)
    ax.set_xlim(30.0, 300.0)
    ax.set_yscale("log")
    ax.set_xlabel(r"$M/m_\phi$")
    ax.set_ylabel(r"$\sigma_{\rm el,full}^{(s)}/M\ [{\rm cm}^2\,{\rm g}^{-1}]$")
    ax.grid(True, which="major", linestyle=":", alpha=0.25)
    ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.8")
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = filter_main_rows(load_rows(args.input))
    ratio_mode = plot_ratio(rows, RATIO_PDF, RATIO_PNG, masked=True)
    plot_ratio(rows, UNMASKED_PDF, UNMASKED_PNG, masked=False)
    plot_absolute(rows, ABS_PDF, ABS_PNG)
    print(f"ratio representation = {ratio_mode}")
    print(f"wrote {RATIO_PDF}")
    print(f"wrote {ABS_PDF}")


if __name__ == "__main__":
    main()

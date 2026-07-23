#!/usr/bin/env python3
"""Plot the absolute elastic self-interaction scan versus mass hierarchy for multiple M values."""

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

DEFAULT_INPUT = REPO_ROOT / "outputs" / "self_interactions" / "self_interaction_absolute_vs_M.csv"
OUT_PDF = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy_Mscan.pdf"
OUT_PNG = REPO_ROOT / "figures" / "self_interaction_absolute_vs_mass_hierarchy_Mscan.png"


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
            "legend.fontsize": 8.7,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def valid_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        if str(row["validity_status"]) != "ok":
            continue
        if not math.isclose(float(row["v"]), 1.0e-4, rel_tol=0.0, abs_tol=1.0e-14):
            continue
        selected.append(
            {
                **row,
                "M_GeV": float(row["M_GeV"]),
                "M_over_mphi": float(row["M_over_mphi"]),
                "sigma_el_full_over_M_cm2_per_g": float(row["sigma_el_full_over_M_cm2_per_g"]),
            }
        )
    selected.sort(key=lambda row: (row["M_GeV"], row["M_over_mphi"]))
    return selected


def segmented_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, label: str, color: str) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & (y > 0.0)
    start = None
    first = True
    for idx, ok in enumerate(finite):
        if ok and start is None:
            start = idx
        if start is not None and ((not ok) or idx == len(finite) - 1):
            stop = idx + 1 if ok and idx == len(finite) - 1 else idx
            ax.plot(x[start:stop], y[start:stop], color=color, label=label if first else None)
            first = False
            start = None


def plot_rows(rows: list[dict[str, Any]], out_pdf: Path, out_png: Path) -> None:
    configure_matplotlib()
    masses = sorted({float(row["M_GeV"]) for row in rows})
    cmap = plt.get_cmap("viridis")
    colors = {mass: cmap(index) for mass, index in zip(masses, np.linspace(0.1, 0.95, len(masses)))}

    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
    ax.axhspan(0.1, 1.0, color="#f6d7a7", alpha=0.28, zorder=0)
    for mass in masses:
        curve = [row for row in rows if math.isclose(float(row["M_GeV"]), mass)]
        x = np.asarray([float(row["M_over_mphi"]) for row in curve], dtype=float)
        y = np.asarray([float(row["sigma_el_full_over_M_cm2_per_g"]) for row in curve], dtype=float)
        segmented_plot(ax, x, y, label=rf"$M={mass:.0f}\,\mathrm{{GeV}}$", color=colors[mass])
    ax.set_xlim(30.0, 300.0)
    ax.set_yscale("log")
    ax.set_xlabel(r"$M/m_\phi$")
    ax.set_ylabel(r"$\sigma_{\rm el,full}^{(s)}/M\ [{\rm cm}^2\,{\rm g}^{-1}]$")
    ax.grid(True, which="major", linestyle=":", alpha=0.24)
    ax.legend(loc="best", ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.8")
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = valid_rows(load_rows(args.input))
    plot_rows(rows, OUT_PDF, OUT_PNG)
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    main()

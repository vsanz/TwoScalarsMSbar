"""Shared helpers for phenomenology scan scripts."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from math import pi, sqrt
from pathlib import Path
from typing import Iterable

import numpy as np

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"


def ensure_environment() -> None:
    if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


DATA_DIR = REPO_ROOT / "data" / "phenomenology"
FIG_DIR = REPO_ROOT / "figures" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"

M_DEFAULT = 1000.0
LAMBDA_M_DEFAULT = 1.0
LAMBDA_H_DEFAULT = 0.1
LAMBDA_3_DEFAULT = 0.0
ETA_MAX_N = 8


def make_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)


def add_scan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pilot", action="store_true", help="Use a small pilot grid.")
    parser.add_argument("--resume", action="store_true", help="Skip points already present in the output CSV.")


def rgk_grid(pilot: bool) -> tuple[np.ndarray, np.ndarray, int, float]:
    if pilot:
        return np.logspace(-5, -1, 25), np.logspace(-3, 0, 25), 60, 1.0e4
    return np.logspace(-6, -1, 80), np.logspace(-3, 0, 90), 120, 1.0e5


def alpha_from_gk(gk: float) -> float:
    return gk**2 / (4.0 * pi)


def eta_from_r_gk(r: float, gk: float) -> float:
    return alpha_from_gk(gk) / r


def resonance_eta(n: int) -> float:
    return pi**2 * n**2 / 6.0


def resonance_gk(r: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(4.0 * pi * r * resonance_eta(n))


def validity_columns(lambda_h: float, lambda_m: float, alpha: float) -> dict[str, bool]:
    return {
        "stable_simple": lambda_h > 0.0,
        "perturbative_quartic": abs(lambda_h) <= 4.0 * pi and abs(lambda_m) <= 4.0 * pi,
        "alpha_lt_1": alpha < 1.0,
        "alpha_lt_03": alpha < 0.3,
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def existing_keys(path: Path, key_fields: Iterable[str]) -> set[tuple[str, ...]]:
    return {tuple(row[field] for field in key_fields) for row in read_csv_rows(path)}


def append_row(path: Path, row: dict[str, object], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_numeric_table(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    if data.shape == ():
        data = np.array([data], dtype=data.dtype)
    return {name: np.asarray(data[name]) for name in data.dtype.names}


def mesh_from_table(table: dict[str, np.ndarray], z_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_values = np.unique(table["r"].astype(float))
    gk_values = np.unique(table["gk"].astype(float))
    z = np.full((len(gk_values), len(r_values)), np.nan)
    r_index = {value: i for i, value in enumerate(r_values)}
    gk_index = {value: i for i, value in enumerate(gk_values)}
    for r, gk, value in zip(table["r"].astype(float), table["gk"].astype(float), table[z_name].astype(float)):
        z[gk_index[gk], r_index[r]] = value
    return r_values, gk_values, z


def _matches_grid(values: np.ndarray, grid: np.ndarray) -> int:
    count = 0
    for value in values:
        if np.any(np.isclose(value, grid, rtol=1.0e-10, atol=0.0)):
            count += 1
    return count


def completed_fraction_rgk(table: dict[str, np.ndarray]) -> tuple[float, int, int, str]:
    """Estimate completed fraction against the requested pilot or full r-gk grid."""
    pairs = {
        (float(r), float(gk))
        for r, gk in zip(table["r"].astype(float), table["gk"].astype(float))
        if np.isfinite(float(r)) and np.isfinite(float(gk))
    }
    completed = len(pairs)
    if completed == 0:
        return 0.0, 0, 0, "unknown"

    r_done = np.array([pair[0] for pair in pairs], dtype=float)
    gk_done = np.array([pair[1] for pair in pairs], dtype=float)
    pilot_r, pilot_gk, _, _ = rgk_grid(True)
    full_r, full_gk, _, _ = rgk_grid(False)
    pilot_matches = _matches_grid(r_done, pilot_r) + _matches_grid(gk_done, pilot_gk)
    full_matches = _matches_grid(r_done, full_r) + _matches_grid(gk_done, full_gk)
    if pilot_matches >= full_matches:
        requested = len(pilot_r) * len(pilot_gk)
        mode = "pilot"
    else:
        requested = len(full_r) * len(full_gk)
        mode = "full"
    return completed / requested, completed, requested, mode


def annotate_grid_completion(ax, fraction: float, completed: int, requested: int) -> None:
    text = f"completed grid: {100.0 * fraction:.1f}% ({completed}/{requested})"
    if fraction < 0.3:
        text = "PREVIEW ONLY: incomplete grid,\nnot for physics interpretation\n" + text
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="0.12",
        bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.88, "pad": 3.0},
        zorder=10,
    )


def configure_matplotlib() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def decorate_rgk_axes(ax, *, n_max: int = ETA_MAX_N) -> None:
    r_min, r_max = ax.get_xlim()
    gk_min, gk_max = ax.get_ylim()
    r_plot = np.logspace(np.log10(r_min), np.log10(r_max), 400)
    for n in range(1, n_max + 1):
        gk = resonance_gk(r_plot, n)
        mask = (gk >= gk_min) & (gk <= gk_max)
        if np.any(mask):
            ax.plot(r_plot[mask], gk[mask], color="0.35", linestyle="--", linewidth=0.7, alpha=0.7)
            idx = np.where(mask)[0][-1]
            ax.text(r_plot[idx], gk[idx], rf"$\eta_{n}$", fontsize=7, color="0.25")
    for alpha, label, color in [(0.3, r"$\alpha=0.3$", "#E69F00"), (1.0, r"$\alpha=1$", "#D55E00")]:
        gk = sqrt(4.0 * pi * alpha)
        if gk_min < gk < gk_max:
            ax.axhline(gk, color=color, linestyle=":", linewidth=1.2)
            ax.text(r_min * 1.2, gk * 1.03, label, fontsize=8, color=color)
    gk_alpha1 = sqrt(4.0 * pi)
    if gk_alpha1 < gk_max:
        ax.axhspan(gk_alpha1, gk_max, color="#D55E00", alpha=0.08, linewidth=0)

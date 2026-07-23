#!/usr/bin/env python3
"""Plot the cheap resonance diagnostic before the expensive scans."""

from __future__ import annotations

import argparse
import ast
import csv
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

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

DEFAULT_INPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    return parser.parse_args()


def load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        text = value.strip()
        if text in {"true", "false"}:
            parsed: Any = text == "true"
        else:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = text
        data[key.strip()] = parsed
    return data


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["alpha"]))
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
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.input_dir / "benchmark.yaml")
    rows = load_rows(args.input_dir / "alpha_resonance_diagnostic.csv")
    configure_matplotlib()

    alpha = np.asarray([float(row["alpha"]) for row in rows], dtype=float)
    s_standard = np.asarray([float(row["S_standard"]) for row in rows], dtype=float)
    bands = metadata["resonance_bands"]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(alpha, s_standard, color="#c51b7d", label=r"$S(v=10^{-4})$")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$S(v=10^{-4})$")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)

    for band in bands:
        ax.axvspan(float(band["alpha_left"]), float(band["alpha_right"]), color="#9ecae1", alpha=0.22, linewidth=0.0)
        ax.axvline(float(band["alpha_hulthen"]), color="0.45", linestyle="--", linewidth=0.85, alpha=0.8)
    label_heights = {1: 0.92, 2: 0.97, 3: 0.97}
    for band in bands:
        ax.text(
            float(band["alpha_peak"]),
            label_heights[int(band["n"])],
            rf"$n={int(band['n'])}$",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
        )

    text = (
        rf"$M={float(metadata['M']):.0f}\,\mathrm{{GeV}}$, "
        rf"$m_\phi={float(metadata['mphi']):.0f}\,\mathrm{{GeV}}$, "
        rf"$\rho={float(metadata['rho']):.3g}$"
    )
    ax.text(
        0.02,
        0.05,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.92, "pad": 3.0},
    )
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color="#c51b7d", linewidth=2.0, label=r"$S(v=10^{-4})$"),
        Patch(facecolor="#9ecae1", edgecolor="none", alpha=0.22, label="shaded bands: numerical resonance regions"),
        Line2D([0], [0], color="0.45", linestyle="--", linewidth=0.85, label="dashed lines: Hulthen estimates"),
    ]
    ax.legend(handles=handles, loc="upper right")

    out_pdf = args.input_dir / "alpha_resonance_diagnostic.pdf"
    out_png = args.input_dir / "alpha_resonance_diagnostic.png"
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")

    alpha_peak = float(metadata["alpha_peak"])
    alpha_left = float(metadata["alpha_left"])
    alpha_right = float(metadata["alpha_right"])
    criterion = str(metadata["left_right_criterion"])

    local_mask = (alpha >= alpha_left - 0.004) & (alpha <= alpha_right + 0.004)
    fig_verify, ax_verify = plt.subplots(figsize=(7.6, 4.6))
    ax_verify.plot(alpha[local_mask], s_standard[local_mask], color="#c51b7d")
    ax_verify.axvline(alpha_left, color="#1b9e77", linestyle="--", linewidth=1.2, label=r"$\alpha_{\rm left}$")
    ax_verify.axvline(alpha_peak, color="#d95f02", linestyle="-", linewidth=1.3, label=r"$\alpha_{\rm peak}$")
    ax_verify.axvline(alpha_right, color="#7570b3", linestyle="--", linewidth=1.2, label=r"$\alpha_{\rm right}$")
    ax_verify.set_xlabel(r"$\alpha$")
    ax_verify.set_ylabel(r"$S(v=10^{-4})$")
    ax_verify.set_yscale("log")
    ax_verify.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_verify.legend(loc="upper right")
    ax_verify.text(
        0.03,
        0.05,
        criterion,
        transform=ax_verify.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.92, "pad": 3.0},
    )
    verify_pdf = args.input_dir / "third_resonance_verification.pdf"
    verify_png = args.input_dir / "third_resonance_verification.png"
    fig_verify.savefig(verify_pdf, dpi=220, bbox_inches="tight")
    fig_verify.savefig(verify_png, dpi=220, bbox_inches="tight")
    plt.close(fig_verify)
    print(f"Wrote {verify_pdf}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Controlled eta_3 resonance diagnostic at v = 1e-4."""

from __future__ import annotations

import argparse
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
from simp.tree_level import sigma_ann_v_tree

MASS = 1000.0
MPHI = 10.0
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
MU = MASS
DEFAULT_VELOCITY = 1.0e-4
LAMBDA_M_VALUES = [1.0e-4, 1.0e-2, 1.0e-1, 1.0]
ETA_VALUES = np.linspace(12.0, 17.0, 1500)
ETA_3 = 9.0 * np.pi**2 / 6.0


def velocity_tag(v: float) -> str:
    return f"{v:.0e}"


def build_paths(v: float) -> tuple[Path, Path, Path, Path]:
    tag = velocity_tag(v).replace("+", "").replace("-", "m")
    return (
        REPO_ROOT / "data" / "physics" / f"eta3_zoom_v{tag}.csv",
        REPO_ROOT / "figures" / "physics" / f"eta3_zoom_v{tag}.pdf",
        REPO_ROOT / "figures" / "physics" / f"eta3_zoom_v{tag}.png",
        REPO_ROOT / "data" / "physics" / f"eta3_zoom_v{tag}_summary.txt",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v", type=float, default=DEFAULT_VELOCITY, help="single-particle velocity v")
    return parser.parse_args()


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for lambda_m in LAMBDA_M_VALUES:
        for eta in ETA_VALUES:
            alpha = eta * MPHI / MASS
            if alpha > 1.0:
                continue
            kappa = MASS * np.sqrt(4.0 * np.pi * alpha)
            kappa_over_M = kappa / MASS
            params = ModelParams(
                M=MASS,
                mphi=MPHI,
                kappa=float(kappa),
                lambda_h=LAMBDA_H,
                lambda_m=float(lambda_m),
                lambda_3=LAMBDA_3,
                mu=MU,
            )
            sigma_v_tree = sigma_ann_v_tree(params)
            enhancement = full_enhancement(params, VELOCITY)
            ratio = enhancement.S_full / enhancement.S_standard
            rows.append(
                {
                    "M": MASS,
                    "mphi": MPHI,
                    "lambda_h": LAMBDA_H,
                    "lambda_3": LAMBDA_3,
                    "mu": MU,
                    "v": VELOCITY,
                    "lambda_m": float(lambda_m),
                    "eta": float(eta),
                    "alpha": params.alpha,
                    "kappa": float(kappa),
                    "kappa_over_M": float(kappa_over_M),
                    "sigma_v_tree": sigma_v_tree,
                    "S_standard": enhancement.S_standard,
                    "S_full": enhancement.S_full,
                    "denominator_abs_squared": enhancement.denominator,
                    "ratio_full_to_standard": ratio,
                    "log10_ratio": np.log10(ratio),
                }
            )
    return rows


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: list[dict[str, float]]) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.0, 11.0),
        constrained_layout=True,
        sharex=True,
    )

    palette = plt.get_cmap("tab10")
    for index, lambda_m in enumerate(LAMBDA_M_VALUES):
        selection = [row for row in rows if np.isclose(row["lambda_m"], lambda_m)]
        selection.sort(key=lambda row: row["eta"])
        eta_values = np.array([row["eta"] for row in selection])
        s_standard = np.array([row["S_standard"] for row in selection])
        s_full = np.array([row["S_full"] for row in selection])
        denominator = np.array([row["denominator_abs_squared"] for row in selection])
        ratio = np.array([row["ratio_full_to_standard"] for row in selection])
        color = palette(index)

        axes[0].plot(
            eta_values,
            s_full,
            color=color,
            linestyle="-",
            label=f"S_full, lambda_m={lambda_m:g}",
        )
        axes[0].plot(
            eta_values,
            s_standard,
            color=color,
            linestyle="--",
            label=f"S_standard, lambda_m={lambda_m:g}",
        )
        axes[1].plot(eta_values, denominator, color=color, linestyle="-")
        axes[2].plot(eta_values, ratio, color=color, linestyle="-")

    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.axvline(ETA_3, color="black", linestyle="--", linewidth=1.0, label="eta_3" if ax is axes[0] else None)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("S(v)")
    axes[0].legend(fontsize="small", ncol=2, loc="upper left")
    axes[0].set_title("eta_3 resonance diagnostic, v = 1e-4")

    axes[1].set_ylabel("|1 + u G_MSbar|^2")
    axes[2].set_ylabel("S_full / S_standard")
    axes[2].set_xlabel("eta = alpha M / m_phi")

    axes[1].set_xlim(ETA_VALUES[0], ETA_VALUES[-1])
    axes[2].set_xlim(ETA_VALUES[0], ETA_VALUES[-1])

    PDF_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_FILE)
    fig.savefig(PNG_FILE, dpi=180)
    plt.close(fig)


def format_summary_section(rows: list[dict[str, float]], lambda_m: float) -> str:
    filtered = [row for row in rows if np.isclose(row["lambda_m"], lambda_m)]
    max_standard = max(filtered, key=lambda row: row["S_standard"])
    max_full = max(filtered, key=lambda row: row["S_full"])
    min_ratio = min(filtered, key=lambda row: row["ratio_full_to_standard"])
    max_ratio = max(filtered, key=lambda row: row["ratio_full_to_standard"])
    min_denominator = min(filtered, key=lambda row: row["denominator_abs_squared"])
    max_denominator = max(filtered, key=lambda row: row["denominator_abs_squared"])

    return (
        f"lambda_m = {lambda_m:g}\n"
        f"  max S_standard: eta={max_standard['eta']:.6f}, S_standard={max_standard['S_standard']:.6e}\n"
        f"  max S_full: eta={max_full['eta']:.6f}, S_full={max_full['S_full']:.6e}\n"
        f"  min ratio: eta={min_ratio['eta']:.6f}, ratio={min_ratio['ratio_full_to_standard']:.6e}\n"
        f"  max ratio: eta={max_ratio['eta']:.6f}, ratio={max_ratio['ratio_full_to_standard']:.6e}\n"
        f"  min denominator: eta={min_denominator['eta']:.6f}, denominator={min_denominator['denominator_abs_squared']:.6e}\n"
        f"  max denominator: eta={max_denominator['eta']:.6f}, denominator={max_denominator['denominator_abs_squared']:.6e}\n"
    )


def write_summary(rows: list[dict[str, float]]) -> None:
    summary_lines = ["eta_3 resonance zoom summary\n", "Fixed v = 1e-4\n"]
    for lambda_m in LAMBDA_M_VALUES:
        summary_lines.append(format_summary_section(rows, lambda_m))
        summary_lines.append("\n")

    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write("".join(summary_lines))

    print("".join(summary_lines))


def main() -> None:
    args = parse_args()
    csv_file, pdf_file, png_file, summary_file = build_paths(args.v)
    rows = compute_rows(args.v)
    if not rows:
        raise RuntimeError("No valid eta points were found for alpha <= 1.")
    save_csv(csv_file, rows)
    plot_results(rows, pdf_file, png_file)
    write_summary(rows, summary_file)
    print(f"wrote {csv_file}")
    print(f"wrote {pdf_file}")
    print(f"wrote {png_file}")
    print(f"wrote {summary_file}")


if __name__ == "__main__":
    main()

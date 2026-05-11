#!/usr/bin/env python3
"""Run a small diagnostic grid for full-vs-standard factorisation."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path


_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (REPO_ROOT / ".venv").resolve():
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
VELOCITY = 0.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=REPO_ROOT / "data" / "checks" / "mini_grid_factorisation_M1000_mphi10_v02.csv",
    )
    parser.add_argument(
        "--ratio-output",
        type=Path,
        default=REPO_ROOT / "figures" / "checks" / "mini_grid_log10_full_over_standard_v02.pdf",
    )
    parser.add_argument(
        "--denominator-output",
        type=Path,
        default=REPO_ROOT / "figures" / "checks" / "mini_grid_denominator_v02.pdf",
    )
    parser.add_argument("--n", type=int, default=20)
    return parser.parse_args()


def log_edges(values: np.ndarray) -> np.ndarray:
    """Return bin edges centered on logarithmically spaced grid values."""
    log_values = np.log10(values)
    log_edges_inner = 0.5 * (log_values[:-1] + log_values[1:])
    first = log_values[0] - 0.5 * (log_values[1] - log_values[0])
    last = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])
    return 10.0 ** np.concatenate(([first], log_edges_inner, [last]))


def save_heatmap(
    output: Path,
    x_values: np.ndarray,
    y_values: np.ndarray,
    z_values: np.ndarray,
    *,
    label: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.0), constrained_layout=True)
    mesh = ax.pcolormesh(
        log_edges(x_values),
        log_edges(y_values),
        z_values,
        shading="auto",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("lambda_m")
    ax.set_ylabel("kappa/M")
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, label=label)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def format_point(row: dict[str, float]) -> str:
    return (
        f"lambda_m={row['lambda_m']:.6e}, "
        f"kappa/M={row['kappa_over_M']:.6e}, "
        f"alpha={row['alpha']:.6e}, "
        f"ratio={row['ratio_full_to_standard']:.6e}, "
        f"denominator={row['denominator_abs_squared']:.6e}"
    )


def main() -> None:
    args = parse_args()
    lambda_m_values = np.logspace(-4.0, 0.0, args.n)
    kappa_over_m_values = np.logspace(-3.0, -0.05, args.n)

    rows: list[dict[str, float]] = []
    log10_ratio_grid = np.empty((args.n, args.n), dtype=float)
    denominator_grid = np.empty((args.n, args.n), dtype=float)

    for i, kappa_over_m in enumerate(kappa_over_m_values):
        for j, lambda_m in enumerate(lambda_m_values):
            params = ModelParams(
                M=MASS,
                mphi=MPHI,
                kappa=float(kappa_over_m * MASS),
                lambda_h=LAMBDA_H,
                lambda_m=float(lambda_m),
                lambda_3=LAMBDA_3,
                mu=MASS,
            )
            sigma_v_tree = sigma_ann_v_tree(params)
            enhancement = full_enhancement(params, VELOCITY)
            ratio = enhancement.S_full / enhancement.S_standard
            log10_ratio = np.log10(ratio)

            row = {
                "M": MASS,
                "mphi": MPHI,
                "lambda_h": LAMBDA_H,
                "lambda_3": LAMBDA_3,
                "mu": MASS,
                "v": VELOCITY,
                "lambda_m": float(lambda_m),
                "kappa_over_M": float(kappa_over_m),
                "kappa": float(kappa_over_m * MASS),
                "alpha": params.alpha,
                "sigma_v_tree": sigma_v_tree,
                "S_standard": enhancement.S_standard,
                "S_full": enhancement.S_full,
                "denominator_abs_squared": enhancement.denominator,
                "ratio_full_to_standard": ratio,
                "log10_ratio": log10_ratio,
            }
            rows.append(row)
            log10_ratio_grid[i, j] = log10_ratio
            denominator_grid[i, j] = enhancement.denominator

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    save_heatmap(
        args.ratio_output,
        lambda_m_values,
        kappa_over_m_values,
        log10_ratio_grid,
        label="log10(S_full / S_standard)",
        title="Full over standard enhancement at v = 0.2",
    )
    save_heatmap(
        args.denominator_output,
        lambda_m_values,
        kappa_over_m_values,
        denominator_grid,
        label="|1 + u G_MSbar|^2",
        title="Contact denominator at v = 0.2",
    )

    s_standard = np.asarray([row["S_standard"] for row in rows])
    s_full = np.asarray([row["S_full"] for row in rows])
    denominators = np.asarray([row["denominator_abs_squared"] for row in rows])
    ratios = np.asarray([row["ratio_full_to_standard"] for row in rows])
    min_ratio_row = min(rows, key=lambda row: row["ratio_full_to_standard"])
    max_ratio_row = max(rows, key=lambda row: row["ratio_full_to_standard"])

    print(f"wrote {args.csv_output}")
    print(f"wrote {args.ratio_output}")
    print(f"wrote {args.denominator_output}")
    print(f"min/max S_standard: {s_standard.min():.6e} / {s_standard.max():.6e}")
    print(f"min/max S_full: {s_full.min():.6e} / {s_full.max():.6e}")
    print(
        "min/max denominator_abs_squared: "
        f"{denominators.min():.6e} / {denominators.max():.6e}"
    )
    print(
        "min/max ratio_full_to_standard: "
        f"{ratios.min():.6e} / {ratios.max():.6e}"
    )
    print(f"smallest ratio point: {format_point(min_ratio_row)}")
    print(f"largest ratio point: {format_point(max_ratio_row)}")


if __name__ == "__main__":
    main()

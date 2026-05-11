#!/usr/bin/env python3
"""Save a mini-grid comparison of compact and amplitude tree formulas."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree_amplitude, sigma_ann_v_tree_compact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-output", type=Path, default=REPO_ROOT / "data" / "mini_grid_tree_check.csv")
    parser.add_argument("--heatmap-output", type=Path, default=REPO_ROOT / "figures" / "mini_grid_tree_check.png")
    parser.add_argument("--n", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mass = 2000.0
    r_values = np.geomspace(1.0e-4, 0.9, args.n)
    kappa_over_m_values = np.geomspace(1.0e-3, 0.5, args.n)
    lambda3_over_m_values = np.linspace(0.0, 0.5, args.n)
    rows = []
    heatmap = np.zeros((args.n, args.n))

    for i, r in enumerate(r_values):
        for j, kappa_over_m in enumerate(kappa_over_m_values):
            max_rel_error = 0.0
            for lambda3_over_m in lambda3_over_m_values:
                params = ModelParams(
                    M=mass,
                    mphi=float(r * mass),
                    kappa=float(kappa_over_m * mass),
                    lambda_h=0.1,
                    lambda_m=0.3,
                    lambda_3=float(lambda3_over_m * mass),
                    mu=mass,
                )
                amplitude_value = sigma_ann_v_tree_amplitude(params, n_angles=24)
                compact_value = sigma_ann_v_tree_compact(params)
                rel_error = abs(amplitude_value - compact_value) / abs(compact_value)
                max_rel_error = max(max_rel_error, rel_error)
                rows.append(
                    {
                        "mphi_over_M": r,
                        "kappa_over_M": kappa_over_m,
                        "lambda3_over_M": lambda3_over_m,
                        "sigma_v_amplitude": amplitude_value,
                        "sigma_v_compact": compact_value,
                        "relative_error": rel_error,
                    }
                )
            heatmap[i, j] = max_rel_error

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    image = ax.imshow(heatmap, origin="lower", aspect="auto")
    ax.set_xticks(range(args.n))
    ax.set_xticklabels([f"{x:.1e}" for x in kappa_over_m_values], rotation=45, ha="right")
    ax.set_yticks(range(args.n))
    ax.set_yticklabels([f"{x:.1e}" for x in r_values])
    ax.set_xlabel("kappa/M")
    ax.set_ylabel("mphi/M")
    ax.set_title("max relative error over lambda_3/M")
    fig.colorbar(image, ax=ax, label="relative error")
    fig.tight_layout()

    args.heatmap_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.heatmap_output, dpi=180)
    print(f"wrote {args.csv_output}")
    print(f"wrote {args.heatmap_output}")


if __name__ == "__main__":
    main()

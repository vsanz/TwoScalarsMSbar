#!/usr/bin/env python3
"""Heatmap of Omega_full/Omega_standard in the (r, kappa/M) plane."""

from __future__ import annotations

import csv
import math

import pheno_common as pc

pc.ensure_environment()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

IN_CSV = pc.DATA_DIR / "relic_contours_rgk.csv"
OUT_CSV = pc.DATA_DIR / "relic_ratio_rgk.csv"
OUT_PDF = pc.FIG_DIR / "relic_ratio_full_standard_rgk.pdf"
OUT_PNG = pc.FIG_DIR / "relic_ratio_full_standard_rgk.png"
PAPER_PDF = pc.PAPER_DIR / "relic_ratio_full_standard_rgk.pdf"
PAPER_PNG = pc.PAPER_DIR / "relic_ratio_full_standard_rgk.png"


def compute_ratio_csv() -> None:
    rows = pc.read_csv_rows(IN_CSV)
    if not rows:
        raise FileNotFoundError(f"No rows found in {IN_CSV}")
    fieldnames = list(rows[0].keys()) + ["ratio_full_standard", "log10_ratio_full_standard"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            try:
                full = float(row["omega_h2_full"])
                standard = float(row["omega_h2_standard"])
                ratio = full / standard if full > 0.0 and standard > 0.0 else math.nan
            except Exception:
                ratio = math.nan
            out = dict(row)
            out["ratio_full_standard"] = ratio
            out["log10_ratio_full_standard"] = math.log10(ratio) if ratio > 0.0 and math.isfinite(ratio) else math.nan
            writer.writerow(out)


def plot() -> None:
    pc.configure_matplotlib()
    table = pc.load_numeric_table(OUT_CSV)
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(table)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, log_ratio = pc.mesh_from_table(table, "log10_ratio_full_standard")
    _, _, omega_full = pc.mesh_from_table(table, "omega_h2_full")
    finite = log_ratio[np.isfinite(log_ratio)]
    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite)))) if finite.size else 1.0

    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        mesh = ax.pcolormesh(
            r_values,
            gk_values,
            log_ratio,
            shading="auto",
            cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        )
        try:
            ax.contour(r_values, gk_values, omega_full, levels=[0.12], colors="black", linewidths=2.0)
        except Exception:
            print("No Omega_full=0.12 contour available")
    else:
        mesh = ax.scatter(
            table["r"].astype(float),
            table["gk"].astype(float),
            c=table["log10_ratio_full_standard"].astype(float),
            cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            s=45,
        )
        ax.text(0.04, 0.95, "preview: incomplete grid", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    ax.set_xlim(r_values.min(), r_values.max())
    ax.set_ylim(gk_values.min(), gk_values.max())
    pc.decorate_rgk_axes(ax, n_max=8)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    colorbar = fig.colorbar(mesh, ax=ax)
    colorbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_PDF, bbox_inches="tight")
    fig.savefig(PAPER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    ratio = table["ratio_full_standard"].astype(float)
    valid = np.isfinite(ratio)
    if np.any(valid):
        max_index = np.nanargmax(ratio)
        min_index = np.nanargmin(ratio)
        print(
            "max ratio = "
            f"{ratio[max_index]:.6e} at r={float(table['r'][max_index]):.3e}, gk={float(table['gk'][max_index]):.3e}"
        )
        print(
            "min ratio = "
            f"{ratio[min_index]:.6e} at r={float(table['r'][min_index]):.3e}, gk={float(table['gk'][min_index]):.3e}"
        )
        print(f"fraction ratio > 1: {float(np.mean(ratio[valid] > 1.0)):.6f}")
        print(f"fraction ratio < 1: {float(np.mean(ratio[valid] < 1.0)):.6f}")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {PAPER_PDF}")


def main() -> None:
    compute_ratio_csv()
    plot()


if __name__ == "__main__":
    main()

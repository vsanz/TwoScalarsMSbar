#!/usr/bin/env python3
"""Late-time annihilation diagnostics on the relic scan grid."""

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

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa
from simp.tree_level import sigma_ann_v_tree

IN_CSV = pc.DATA_DIR / "relic_contours_rgk.csv"
OUT_CSV = pc.DATA_DIR / "late_time_annihilation_rgk.csv"
PLOTS = {
    "late_sigma_v_full_dwarf_rgk": ("log10_sigma_v_full_1e4", pc.FIG_DIR / "late_sigma_v_full_dwarf_rgk.pdf"),
    "late_ratio_full_standard_dwarf_rgk": ("log10_late_ratio_dwarf", pc.FIG_DIR / "late_ratio_full_standard_dwarf_rgk.pdf"),
    "late_sigma_v_full_mw_rgk": ("log10_sigma_v_full_1e3", pc.FIG_DIR / "late_sigma_v_full_mw_rgk.pdf"),
    "late_ratio_full_standard_mw_rgk": ("log10_late_ratio_mw", pc.FIG_DIR / "late_ratio_full_standard_mw_rgk.pdf"),
}
PAPER_PDF = pc.PAPER_DIR / "late_annihilation_relic_contour.pdf"
PAPER_PNG = pc.PAPER_DIR / "late_annihilation_relic_contour.png"


def params_from_row(row: dict[str, str]) -> ModelParams:
    return ModelParams(
        M=float(row["M"]),
        mphi=float(row["mphi"]),
        kappa=float(row["kappa"]),
        lambda_h=float(row["lambda_h"]),
        lambda_m=float(row["lambda_m"]),
        lambda_3=float(row["lambda_3"]),
        mu=float(row["mu"]),
    )


def compute() -> None:
    rows = pc.read_csv_rows(IN_CSV)
    fieldnames = list(rows[0].keys()) + [
        "sigma_v_tree",
        "sigma_v_standard_1e4",
        "sigma_v_full_1e4",
        "sigma_v_standard_1e3",
        "sigma_v_full_1e3",
        "late_ratio_dwarf",
        "late_ratio_mw",
        "log10_sigma_v_full_1e4",
        "log10_sigma_v_full_1e3",
        "log10_late_ratio_dwarf",
        "log10_late_ratio_mw",
        "success_late",
        "failure_late",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            if index == 1 or index % 50 == 0:
                print(f"late-time point {index}/{len(rows)}", flush=True)
            out = dict(row)
            try:
                params = params_from_row(row)
                tree = sigma_ann_v_tree(params)
                s_1e4 = tree * sommerfeld_factor_yukawa(params, 1.0e-4)
                f_1e4 = tree * full_enhancement(params, 1.0e-4).S_full
                s_1e3 = tree * sommerfeld_factor_yukawa(params, 1.0e-3)
                f_1e3 = tree * full_enhancement(params, 1.0e-3).S_full
                ratio_dwarf = f_1e4 / s_1e4
                ratio_mw = f_1e3 / s_1e3
                out.update(
                    {
                        "sigma_v_tree": tree,
                        "sigma_v_standard_1e4": s_1e4,
                        "sigma_v_full_1e4": f_1e4,
                        "sigma_v_standard_1e3": s_1e3,
                        "sigma_v_full_1e3": f_1e3,
                        "late_ratio_dwarf": ratio_dwarf,
                        "late_ratio_mw": ratio_mw,
                        "log10_sigma_v_full_1e4": math.log10(f_1e4) if f_1e4 > 0 else math.nan,
                        "log10_sigma_v_full_1e3": math.log10(f_1e3) if f_1e3 > 0 else math.nan,
                        "log10_late_ratio_dwarf": math.log10(ratio_dwarf) if ratio_dwarf > 0 else math.nan,
                        "log10_late_ratio_mw": math.log10(ratio_mw) if ratio_mw > 0 else math.nan,
                        "success_late": True,
                        "failure_late": "",
                    }
                )
            except Exception as exc:
                out.update(
                    {
                        "sigma_v_tree": math.nan,
                        "sigma_v_standard_1e4": math.nan,
                        "sigma_v_full_1e4": math.nan,
                        "sigma_v_standard_1e3": math.nan,
                        "sigma_v_full_1e3": math.nan,
                        "late_ratio_dwarf": math.nan,
                        "late_ratio_mw": math.nan,
                        "log10_sigma_v_full_1e4": math.nan,
                        "log10_sigma_v_full_1e3": math.nan,
                        "log10_late_ratio_dwarf": math.nan,
                        "log10_late_ratio_mw": math.nan,
                        "success_late": False,
                        "failure_late": f"{type(exc).__name__}: {exc}",
                    }
                )
            writer.writerow(out)


def plot_one(table: dict[str, np.ndarray], z_name: str, path) -> None:
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(table)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, z = pc.mesh_from_table(table, z_name)
    _, _, omega_full = pc.mesh_from_table(table, "omega_h2_full")
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    finite = z[np.isfinite(z)]
    if "ratio" in z_name and finite.size:
        vmax = max(abs(float(finite.min())), abs(float(finite.max())))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
        if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
            mesh = ax.pcolormesh(r_values, gk_values, z, shading="auto", cmap="coolwarm", norm=norm)
        else:
            mesh = ax.scatter(table["r"].astype(float), table["gk"].astype(float), c=table[z_name].astype(float), cmap="coolwarm", norm=norm, s=45)
    else:
        if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
            mesh = ax.pcolormesh(r_values, gk_values, z, shading="auto", cmap="viridis")
        else:
            mesh = ax.scatter(table["r"].astype(float), table["gk"].astype(float), c=table[z_name].astype(float), cmap="viridis", s=45)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        try:
            ax.contour(r_values, gk_values, omega_full, levels=[0.12], colors="black", linewidths=1.8)
        except Exception:
            pass
    else:
        ax.text(0.04, 0.95, "preview: incomplete grid", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    pc.decorate_rgk_axes(ax, n_max=8)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    fig.colorbar(mesh, ax=ax, label=z_name.replace("_", " "))
    fig.savefig(path, bbox_inches="tight")
    if path.name == "late_ratio_full_standard_dwarf_rgk.pdf":
        fig.savefig(PAPER_PDF, bbox_inches="tight")
        fig.savefig(PAPER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot() -> None:
    pc.configure_matplotlib()
    table = pc.load_numeric_table(OUT_CSV)
    for _, (z_name, path) in PLOTS.items():
        plot_one(table, z_name, path)
        print(f"wrote {path}")
    ratio = table["late_ratio_dwarf"].astype(float)
    sigma = table["sigma_v_full_1e4"].astype(float)
    if np.any(np.isfinite(sigma)):
        i = int(np.nanargmax(sigma))
        print(f"max dwarf sigma_v_full={sigma[i]:.6e} at r={float(table['r'][i]):.3e}, gk={float(table['gk'][i]):.3e}")
    if np.any(np.isfinite(ratio)):
        i = int(np.nanargmax(np.abs(np.log10(ratio))))
        print(f"largest dwarf full/standard deviation={ratio[i]:.6e} at r={float(table['r'][i]):.3e}, gk={float(table['gk'][i]):.3e}")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {PAPER_PDF}")


def main() -> None:
    compute()
    plot()


if __name__ == "__main__":
    main()

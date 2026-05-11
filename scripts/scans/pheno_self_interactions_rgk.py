#!/usr/bin/env python3
"""Self-interaction transfer cross section on the relic scan grid."""

from __future__ import annotations

import csv
import math

import pheno_common as pc

pc.ensure_environment()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.parameters import ModelParams
from simp.self_interactions import sigma_transfer_yukawa

IN_CSV = pc.DATA_DIR / "relic_contours_rgk.csv"
OUT_CSV = pc.DATA_DIR / "self_interactions_rgk.csv"
OVERLAY_PDF = pc.FIG_DIR / "self_interactions_overlay_rgk.pdf"
DWARF_PDF = pc.FIG_DIR / "sigmaT_over_M_dwarf_rgk.pdf"
MW_PDF = pc.FIG_DIR / "sigmaT_over_M_milkyway_rgk.pdf"
CLUSTER_PDF = pc.FIG_DIR / "sigmaT_over_M_cluster_rgk.pdf"
PAPER_PDF = pc.PAPER_DIR / "self_interaction_overlay.pdf"
PAPER_PNG = pc.PAPER_DIR / "self_interaction_overlay.png"

GEV2_TO_CM2 = 0.389379e-27
GEV_TO_G = 1.78266192e-24
VELOCITIES = {"dwarf": 1.0e-4, "milkyway": 1.0e-3, "cluster": 1.0e-2}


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


def sigma_over_m_cm2_g(params: ModelParams, v: float) -> float:
    sigma = sigma_transfer_yukawa(params, v=v)
    return sigma * GEV2_TO_CM2 / (params.M * GEV_TO_G)


def compute() -> None:
    rows = pc.read_csv_rows(IN_CSV)
    fieldnames = list(rows[0].keys())
    for name in VELOCITIES:
        fieldnames.extend([f"sigmaT_over_M_{name}", f"log10_sigmaT_over_M_{name}"])
    fieldnames.extend(["success_self", "failure_self"])
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            if index == 1 or index % 25 == 0:
                print(f"self-interaction point {index}/{len(rows)}", flush=True)
            out = dict(row)
            try:
                params = params_from_row(row)
                for name, v in VELOCITIES.items():
                    value = sigma_over_m_cm2_g(params, v)
                    out[f"sigmaT_over_M_{name}"] = value
                    out[f"log10_sigmaT_over_M_{name}"] = math.log10(value) if value > 0.0 else math.nan
                out["success_self"] = True
                out["failure_self"] = ""
            except Exception as exc:
                for name in VELOCITIES:
                    out[f"sigmaT_over_M_{name}"] = math.nan
                    out[f"log10_sigmaT_over_M_{name}"] = math.nan
                out["success_self"] = False
                out["failure_self"] = f"{type(exc).__name__}: {exc}"
            writer.writerow(out)


def heatmap(table: dict[str, np.ndarray], z_name: str, path) -> None:
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(table)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, z = pc.mesh_from_table(table, z_name)
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        mesh = ax.pcolormesh(r_values, gk_values, z, shading="auto", cmap="viridis")
    else:
        mesh = ax.scatter(table["r"].astype(float), table["gk"].astype(float), c=table[z_name].astype(float), cmap="viridis", s=45)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    pc.decorate_rgk_axes(ax, n_max=8)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    fig.colorbar(mesh, ax=ax, label=z_name.replace("_", " "))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def overlay(table: dict[str, np.ndarray]) -> None:
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(table)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, dwarf = pc.mesh_from_table(table, "sigmaT_over_M_dwarf")
    _, _, cluster = pc.mesh_from_table(table, "sigmaT_over_M_cluster")
    _, _, omega_full = pc.mesh_from_table(table, "omega_h2_full")
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        ax.contourf(r_values, gk_values, dwarf, levels=[0.1, 1.0], colors=["#009E73"], alpha=0.28)
        ax.contourf(r_values, gk_values, cluster, levels=[1.0, np.nanmax(cluster)], colors=["none"], hatches=["///"], alpha=0.0)
        try:
            ax.contour(r_values, gk_values, omega_full, levels=[0.12], colors="black", linewidths=2.0)
        except Exception:
            pass
    else:
        ax.scatter(table["r"].astype(float), table["gk"].astype(float), c=table["sigmaT_over_M_dwarf"].astype(float), cmap="viridis", s=45)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    pc.decorate_rgk_axes(ax, n_max=8)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    fig.savefig(OVERLAY_PDF, bbox_inches="tight")
    fig.savefig(PAPER_PDF, bbox_inches="tight")
    fig.savefig(PAPER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    compute()
    pc.configure_matplotlib()
    table = pc.load_numeric_table(OUT_CSV)
    heatmap(table, "log10_sigmaT_over_M_dwarf", DWARF_PDF)
    heatmap(table, "log10_sigmaT_over_M_milkyway", MW_PDF)
    heatmap(table, "log10_sigmaT_over_M_cluster", CLUSTER_PDF)
    overlay(table)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OVERLAY_PDF}")
    print(f"wrote {PAPER_PDF}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Combined relic, SIDM, validity, and resonance summary plot."""

from __future__ import annotations

import pheno_common as pc

pc.ensure_environment()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RELIC_CSV = pc.DATA_DIR / "relic_contours_rgk.csv"
SELF_CSV = pc.DATA_DIR / "self_interactions_rgk.csv"
LATE_CSV = pc.DATA_DIR / "late_time_annihilation_rgk.csv"
OUT_PDF = pc.PAPER_DIR / "pheno_viable_region_summary.pdf"
OUT_PNG = pc.PAPER_DIR / "pheno_viable_region_summary.png"


def main() -> None:
    pc.configure_matplotlib()
    relic = pc.load_numeric_table(RELIC_CSV)
    self_data = pc.load_numeric_table(SELF_CSV)
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(relic)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, omega_full = pc.mesh_from_table(relic, "omega_h2_full")
    _, _, omega_standard = pc.mesh_from_table(relic, "omega_h2_standard")
    _, _, dwarf = pc.mesh_from_table(self_data, "sigmaT_over_M_dwarf")
    _, _, cluster = pc.mesh_from_table(self_data, "sigmaT_over_M_cluster")

    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        ax.contourf(r_values, gk_values, dwarf, levels=[0.1, 1.0], colors=["#009E73"], alpha=0.28)
        ax.contourf(r_values, gk_values, cluster, levels=[1.0, np.nanmax(cluster)], colors=["none"], hatches=["///"], alpha=0.0)
        try:
            ax.contour(r_values, gk_values, omega_full, levels=[0.12], colors="black", linewidths=2.4)
        except Exception:
            print("No Omega_full=0.12 contour")
        try:
            ax.contour(r_values, gk_values, omega_standard, levels=[0.12], colors="0.45", linestyles="--", linewidths=2.0)
        except Exception:
            print("No Omega_standard=0.12 contour")
    else:
        ax.scatter(relic["r"].astype(float), relic["gk"].astype(float), c=relic["omega_h2_full"].astype(float), cmap="viridis", s=45)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    ax.set_xlim(r_values.min(), r_values.max())
    ax.set_ylim(gk_values.min(), gk_values.max())
    pc.decorate_rgk_axes(ax, n_max=6)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()

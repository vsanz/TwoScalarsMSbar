#!/usr/bin/env python3
"""Full-Boltzmann relic contours in the (r, kappa/M) plane."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pheno_common as pc

pc.ensure_environment()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.boltzmann import solve_boltzmann_relic
from simp.parameters import ModelParams

OUT_CSV = pc.DATA_DIR / "relic_contours_rgk.csv"
OUT_PDF = pc.FIG_DIR / "relic_contours_rgk.pdf"
OUT_PNG = pc.FIG_DIR / "relic_contours_rgk.png"
PAPER_PDF = pc.PAPER_DIR / "relic_contours_full_boltzmann.pdf"
PAPER_PNG = pc.PAPER_DIR / "relic_contours_full_boltzmann.png"

FIELDNAMES = [
    "r",
    "gk",
    "M",
    "mphi",
    "kappa",
    "lambda_m",
    "lambda_h",
    "lambda_3",
    "mu",
    "alpha",
    "eta",
    "stable_simple",
    "perturbative_quartic",
    "alpha_lt_1",
    "alpha_lt_03",
    "omega_h2_tree",
    "omega_h2_standard",
    "omega_h2_full",
    "Yinf_tree",
    "Yinf_standard",
    "Yinf_full",
    "success_tree",
    "success_standard",
    "success_full",
    "failure_tree",
    "failure_standard",
    "failure_full",
]


def make_params(r: float, gk: float) -> ModelParams:
    return ModelParams(
        M=pc.M_DEFAULT,
        mphi=r * pc.M_DEFAULT,
        kappa=gk * pc.M_DEFAULT,
        lambda_h=pc.LAMBDA_H_DEFAULT,
        lambda_m=pc.LAMBDA_M_DEFAULT,
        lambda_3=pc.LAMBDA_3_DEFAULT,
        mu=pc.M_DEFAULT,
    )


def solve_mode(params: ModelParams, mode: str, n_x_average: int, x_final: float) -> tuple[float, float, bool, str]:
    try:
        result = solve_boltzmann_relic(
            params,
            mode=mode,
            x_initial=1.0,
            x_final=x_final,
            n_x_average=n_x_average,
            gstar=90.0,
            gstar_s=90.0,
            rtol=1.0e-6,
            atol=1.0e-12,
            y_max=8.0,
            epsrel=1.0e-3,
            limit=50,
        )
        return float(result["omega_h2"]), float(result["Y_infinity"]), True, ""
    except Exception as exc:
        return math.nan, math.nan, False, f"{type(exc).__name__}: {exc}"


def compute(args: argparse.Namespace) -> None:
    pc.make_dirs()
    r_values, gk_values, n_x_average, x_final = pc.rgk_grid(args.pilot)
    done = pc.existing_keys(OUT_CSV, ["r", "gk"]) if args.resume else set()
    total = len(r_values) * len(gk_values)
    counter = 0

    for r in r_values:
        for gk in gk_values:
            counter += 1
            key = (f"{r}", f"{gk}")
            if key in done:
                continue
            alpha = pc.alpha_from_gk(float(gk))
            eta = pc.eta_from_r_gk(float(r), float(gk))
            params = make_params(float(r), float(gk))
            if counter == 1 or counter % 25 == 0:
                print(f"[{counter}/{total}] r={r:.3e}, gk={gk:.3e}, alpha={alpha:.3e}", flush=True)

            omega_tree, y_tree, ok_tree, fail_tree = solve_mode(params, "tree", n_x_average, x_final)
            omega_standard, y_standard, ok_standard, fail_standard = solve_mode(params, "standard", n_x_average, x_final)
            omega_full, y_full, ok_full, fail_full = solve_mode(params, "full", n_x_average, x_final)
            row: dict[str, object] = {
                "r": float(r),
                "gk": float(gk),
                "M": pc.M_DEFAULT,
                "mphi": params.mphi,
                "kappa": params.kappa,
                "lambda_m": pc.LAMBDA_M_DEFAULT,
                "lambda_h": pc.LAMBDA_H_DEFAULT,
                "lambda_3": pc.LAMBDA_3_DEFAULT,
                "mu": pc.M_DEFAULT,
                "alpha": alpha,
                "eta": eta,
                **pc.validity_columns(pc.LAMBDA_H_DEFAULT, pc.LAMBDA_M_DEFAULT, alpha),
                "omega_h2_tree": omega_tree,
                "omega_h2_standard": omega_standard,
                "omega_h2_full": omega_full,
                "Yinf_tree": y_tree,
                "Yinf_standard": y_standard,
                "Yinf_full": y_full,
                "success_tree": ok_tree,
                "success_standard": ok_standard,
                "success_full": ok_full,
                "failure_tree": fail_tree,
                "failure_standard": fail_standard,
                "failure_full": fail_full,
            }
            pc.append_row(OUT_CSV, row, FIELDNAMES)


def plot() -> None:
    pc.configure_matplotlib()
    table = pc.load_numeric_table(OUT_CSV)
    completed_fraction, completed, requested, grid_mode = pc.completed_fraction_rgk(table)
    print(f"completed_fraction={completed_fraction:.6f} ({completed}/{requested}, {grid_mode})")
    r_values, gk_values, omega_tree = pc.mesh_from_table(table, "omega_h2_tree")
    _, _, omega_standard = pc.mesh_from_table(table, "omega_h2_standard")
    _, _, omega_full = pc.mesh_from_table(table, "omega_h2_full")

    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    if completed_fraction >= 0.5 and len(r_values) >= 2 and len(gk_values) >= 2:
        styles = [
            (omega_tree, "tree", ":", "#0072B2"),
            (omega_standard, "standard", "--", "#009E73"),
            (omega_full, "full", "-", "#D55E00"),
        ]
        for omega, label, linestyle, color in styles:
            try:
                contour = ax.contour(r_values, gk_values, omega, levels=[0.12], colors=[color], linestyles=[linestyle], linewidths=2.0)
                contour.collections[0].set_label(label)
            except Exception:
                print(f"No omega=0.12 contour for {label}")
    else:
        scatter = ax.scatter(
            table["r"].astype(float),
            table["gk"].astype(float),
            c=table["omega_h2_full"].astype(float),
            cmap="viridis",
            s=45,
        )
        fig.colorbar(scatter, ax=ax, label=r"$\Omega_{\rm full}h^2$")
        ax.text(0.04, 0.95, "preview: incomplete grid", transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$g_\kappa=\kappa/M$")
    ax.set_xlim(r_values.min(), r_values.max())
    ax.set_ylim(gk_values.min(), gk_values.max())
    pc.decorate_rgk_axes(ax, n_max=8)
    pc.annotate_grid_completion(ax, completed_fraction, completed, requested)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, loc="best")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_PDF, bbox_inches="tight")
    fig.savefig(PAPER_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)

    valid = np.isfinite(omega_full)
    print(f"valid grid points with full result: {int(valid.sum())}/{omega_full.size}")
    for name, omega in [("tree", omega_tree), ("standard", omega_standard), ("full", omega_full)]:
        finite = omega[np.isfinite(omega)]
        if finite.size:
            exists = bool(np.nanmin(finite) <= 0.12 <= np.nanmax(finite))
            print(f"{name}: min={np.nanmin(finite):.6e}, max={np.nanmax(finite):.6e}, contour_0p12={exists}")
        else:
            print(f"{name}: no finite points")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {PAPER_PDF}")
    print(f"wrote {PAPER_PNG}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    pc.add_scan_args(parser)
    args = parser.parse_args()
    compute(args)
    plot()


if __name__ == "__main__":
    main()

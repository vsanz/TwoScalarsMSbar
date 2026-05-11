#!/usr/bin/env python3
"""Boltzmann convergence scan near Sommerfeld resonance curves."""

from __future__ import annotations

import argparse
import math
from math import pi, sqrt

import pheno_common as pc

pc.ensure_environment()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.boltzmann import solve_boltzmann_relic
from simp.parameters import ModelParams

OUT_CSV = pc.DATA_DIR / "boltzmann_convergence_rgk.csv"
OUT_PDF = pc.FIG_DIR / "boltzmann_convergence_rgk.pdf"

FIELDNAMES = [
    "n",
    "delta",
    "r",
    "eta",
    "gk",
    "alpha",
    "omega_full_x1e4",
    "omega_full_x1e5",
    "omega_full_x1e6",
    "rel_change_1e5_to_1e6",
    "success",
    "failure",
]


def solve_full(r: float, gk: float, x_final: float, n_x_average: int) -> float:
    params = ModelParams(
        M=pc.M_DEFAULT,
        mphi=r * pc.M_DEFAULT,
        kappa=gk * pc.M_DEFAULT,
        lambda_h=pc.LAMBDA_H_DEFAULT,
        lambda_m=pc.LAMBDA_M_DEFAULT,
        lambda_3=pc.LAMBDA_3_DEFAULT,
        mu=pc.M_DEFAULT,
    )
    result = solve_boltzmann_relic(
        params,
        mode="full",
        x_initial=1.0,
        x_final=x_final,
        n_x_average=n_x_average,
        gstar=90.0,
        gstar_s=90.0,
        epsrel=1.0e-3,
        limit=50,
    )
    return float(result["omega_h2"])


def compute(args: argparse.Namespace) -> None:
    pc.make_dirs()
    n_values = [1, 2, 3, 4, 5]
    r_values = np.logspace(-6, -1, 16 if args.pilot else 40)
    delta_values = [-0.03, -0.01, 0.0, 0.01, 0.03]
    done = pc.existing_keys(OUT_CSV, ["n", "delta", "r"]) if args.resume else set()
    total = len(n_values) * len(r_values) * len(delta_values)
    counter = 0
    n_x = 40 if args.pilot else 80

    for n in n_values:
        eta_n = pi**2 * n**2 / 6.0
        for r in r_values:
            for delta in delta_values:
                counter += 1
                key = (str(n), str(delta), f"{r}")
                if key in done:
                    continue
                eta = eta_n * (1.0 + delta)
                alpha = eta * r
                gk = sqrt(4.0 * pi * alpha)
                if gk > 1.0 or alpha >= 1.0:
                    continue
                if counter == 1 or counter % 20 == 0:
                    print(f"[{counter}/{total}] n={n}, delta={delta:+.2f}, r={r:.3e}", flush=True)
                try:
                    omega_1e4 = solve_full(float(r), float(gk), 1.0e4, n_x)
                    omega_1e5 = solve_full(float(r), float(gk), 1.0e5, n_x)
                    omega_1e6 = solve_full(float(r), float(gk), 1.0e6, n_x)
                    rel_change = abs(omega_1e6 - omega_1e5) / omega_1e6 if omega_1e6 != 0.0 else math.nan
                    success = True
                    failure = ""
                except Exception as exc:
                    omega_1e4 = omega_1e5 = omega_1e6 = rel_change = math.nan
                    success = False
                    failure = f"{type(exc).__name__}: {exc}"
                pc.append_row(
                    OUT_CSV,
                    {
                        "n": n,
                        "delta": delta,
                        "r": float(r),
                        "eta": eta,
                        "gk": gk,
                        "alpha": alpha,
                        "omega_full_x1e4": omega_1e4,
                        "omega_full_x1e5": omega_1e5,
                        "omega_full_x1e6": omega_1e6,
                        "rel_change_1e5_to_1e6": rel_change,
                        "success": success,
                        "failure": failure,
                    },
                    FIELDNAMES,
                )


def plot() -> None:
    pc.configure_matplotlib()
    table = pc.load_numeric_table(OUT_CSV)
    n_values = np.unique(table["n"].astype(int))
    fig, axes = plt.subplots(1, len(n_values), figsize=(13.5, 3.0), constrained_layout=True, sharey=True)
    if len(n_values) == 1:
        axes = [axes]
    image = None
    for ax, n in zip(axes, n_values):
        selected = table["n"].astype(int) == n
        r_values = np.unique(table["r"][selected].astype(float))
        delta_values = np.unique(table["delta"][selected].astype(float))
        z = np.full((len(delta_values), len(r_values)), np.nan)
        for r, delta, change in zip(table["r"][selected].astype(float), table["delta"][selected].astype(float), table["rel_change_1e5_to_1e6"][selected].astype(float)):
            i = np.where(delta_values == delta)[0][0]
            j = np.where(r_values == r)[0][0]
            z[i, j] = change
        image = ax.pcolormesh(r_values, delta_values, z, shading="auto", cmap="viridis")
        ax.set_xscale("log")
        ax.set_title(rf"$n={n}$")
        ax.set_xlabel(r"$r$")
        ax.grid(True, alpha=0.2)
    axes[0].set_ylabel(r"$\eta/\eta_n-1$")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes)
        colorbar.set_label(r"relative change $10^5\to10^6$")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    changes = table["rel_change_1e5_to_1e6"].astype(float)
    finite = changes[np.isfinite(changes)]
    if finite.size:
        worst = int(np.nanargmax(changes))
        print(
            "worst convergence: "
            f"rel_change={changes[worst]:.6e}, n={table['n'][worst]}, "
            f"delta={table['delta'][worst]}, r={float(table['r'][worst]):.3e}, gk={float(table['gk'][worst]):.3e}"
        )
        for threshold in [0.01, 0.05, 0.10]:
            print(f"fraction rel_change < {threshold:g}: {float(np.mean(finite < threshold)):.6f}")
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_PDF}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    pc.add_scan_args(parser)
    args = parser.parse_args()
    compute(args)
    plot()


if __name__ == "__main__":
    main()

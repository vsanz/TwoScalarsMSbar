#!/usr/bin/env python3
"""Scan the Sommerfeld resonance variable eta for diagnostic comparisons."""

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
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.tree_level import sigma_ann_v_tree


MASS = 1000.0
MPHI = 10.0
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
LAMBDA_M_VALUES = (1.0e-4, 1.0e-2, 1.0e-1, 1.0)
VELOCITIES = (0.2, 1.0e-2, 1.0e-3, 1.0e-4)
RESONANCE_ETAS = tuple(np.pi**2 * n**2 / 6.0 for n in (1, 2, 3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=400)
    return parser.parse_args()


def lambda_label(lambda_m: float) -> str:
    return f"lambda_m = {lambda_m:g}"


def velocity_label(v: float) -> str:
    return f"v = {v:g}"


def format_point(row: dict[str, float]) -> str:
    return (
        f"eta={row['eta']:.6e}, "
        f"kappa/M={row['kappa_over_M']:.6e}, "
        f"alpha={row['alpha']:.6e}, "
        f"S_standard={row['S_standard']:.6e}, "
        f"S_full={row['S_full']:.6e}, "
        f"denominator={row['denominator_abs_squared']:.6e}, "
        f"ratio={row['ratio_full_to_standard']:.6e}"
    )


def add_resonance_lines(ax: plt.Axes) -> None:
    y_min, y_max = ax.get_ylim()
    for i, eta in enumerate(RESONANCE_ETAS, start=1):
        ax.axvline(eta, color="0.25", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.text(
            eta,
            y_max,
            f" eta_{i}",
            rotation=90,
            ha="left",
            va="top",
            fontsize=8,
            color="0.25",
        )
    ax.set_ylim(y_min, y_max)


def save_panel_plot(
    rows: list[dict[str, float]],
    output: Path,
    *,
    value_key: str,
    ylabel: str,
    title: str,
    yscale: str = "linear",
) -> None:
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(11.0, 7.5),
        sharex=True,
        constrained_layout=True,
    )
    for ax, lambda_m in zip(axes.flat, LAMBDA_M_VALUES):
        lambda_rows = [row for row in rows if row["lambda_m"] == lambda_m]
        for v in VELOCITIES:
            curve_rows = sorted(
                (row for row in lambda_rows if row["v"] == v),
                key=lambda row: row["eta"],
            )
            ax.plot(
                [row["eta"] for row in curve_rows],
                [row[value_key] for row in curve_rows],
                label=velocity_label(v),
                linewidth=1.3,
            )
        ax.set_xscale("log")
        ax.set_yscale(yscale)
        ax.set_title(lambda_label(lambda_m))
        ax.grid(True, which="both", alpha=0.3)
        add_resonance_lines(ax)

    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :]:
        ax.set_xlabel("eta = alpha M / mphi")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def evaluate_scan(eta_values: np.ndarray) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []

    for v in VELOCITIES:
        print(f"evaluating v = {v:.6e}", flush=True)
        for eta in eta_values:
            alpha = float(eta * MPHI / MASS)
            if alpha > 1.0:
                continue

            kappa_over_m = float(np.sqrt(4.0 * np.pi * alpha))
            kappa = kappa_over_m * MASS

            # The long-distance solve and G_MSbar are independent of lambda_m
            # for this diagnostic point; only the contact matching changes.
            base_params = ModelParams(
                M=MASS,
                mphi=MPHI,
                kappa=kappa,
                lambda_h=LAMBDA_H,
                lambda_m=LAMBDA_M_VALUES[0],
                lambda_3=LAMBDA_3,
                mu=MASS,
            )
            solution = solve_sommerfeld_yukawa(base_params, v)
            G_msbar = G_MSbar_zero_E(base_params, v, solution=solution)

            for lambda_m in LAMBDA_M_VALUES:
                params = ModelParams(
                    M=MASS,
                    mphi=MPHI,
                    kappa=kappa,
                    lambda_h=LAMBDA_H,
                    lambda_m=lambda_m,
                    lambda_3=LAMBDA_3,
                    mu=MASS,
                )
                sigma_v_tree = sigma_ann_v_tree(params)
                u_msbar = contact_coupling_u_msbar(params)
                denominator = float(abs(1.0 + u_msbar * G_msbar) ** 2)
                s_full = solution.S / denominator
                ratio = s_full / solution.S

                rows.append(
                    {
                        "M": MASS,
                        "mphi": MPHI,
                        "lambda_h": LAMBDA_H,
                        "lambda_3": LAMBDA_3,
                        "mu": MASS,
                        "v": v,
                        "lambda_m": lambda_m,
                        "eta": float(eta),
                        "alpha": alpha,
                        "kappa": kappa,
                        "kappa_over_M": kappa_over_m,
                        "sigma_v_tree": sigma_v_tree,
                        "S_standard": solution.S,
                        "S_full": s_full,
                        "denominator_abs_squared": denominator,
                        "ratio_full_to_standard": ratio,
                        "log10_ratio": float(np.log10(ratio)),
                    }
                )

    return rows


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, float]]) -> None:
    for lambda_m in LAMBDA_M_VALUES:
        for v in VELOCITIES:
            subset = [
                row
                for row in rows
                if row["lambda_m"] == lambda_m and row["v"] == v
            ]
            max_standard_row = max(subset, key=lambda row: row["S_standard"])
            min_ratio_row = min(subset, key=lambda row: row["ratio_full_to_standard"])
            max_ratio_row = max(subset, key=lambda row: row["ratio_full_to_standard"])

            print(f"\nlambda_m = {lambda_m:.6e}, v = {v:.6e}")
            print(f"largest S_standard point: {format_point(max_standard_row)}")
            print(f"smallest ratio point: {format_point(min_ratio_row)}")
            print(f"largest ratio point: {format_point(max_ratio_row)}")


def main() -> None:
    args = parse_args()
    eta_values = np.logspace(np.log10(0.2), np.log10(20.0), args.n)
    rows = evaluate_scan(eta_values)

    csv_path = REPO_ROOT / "data" / "checks" / "eta_resonance_scan.csv"
    sstandard_path = REPO_ROOT / "figures" / "checks" / "eta_scan_Sstandard.pdf"
    ratio_path = REPO_ROOT / "figures" / "checks" / "eta_scan_ratio_full_standard.pdf"
    denominator_path = REPO_ROOT / "figures" / "checks" / "eta_scan_denominator.pdf"

    save_csv(csv_path, rows)
    save_panel_plot(
        rows,
        sstandard_path,
        value_key="S_standard",
        ylabel="S_standard",
        title="Standard Sommerfeld factor versus eta",
        yscale="log",
    )
    save_panel_plot(
        rows,
        ratio_path,
        value_key="ratio_full_to_standard",
        ylabel="S_full / S_standard",
        title="Full over standard enhancement versus eta",
    )
    save_panel_plot(
        rows,
        denominator_path,
        value_key="denominator_abs_squared",
        ylabel="|1 + u G_MSbar|^2",
        title="Contact denominator versus eta",
    )

    print(f"\nwrote {csv_path}")
    print(f"wrote {sstandard_path}")
    print(f"wrote {ratio_path}")
    print(f"wrote {denominator_path}")
    print_summary(rows)


if __name__ == "__main__":
    main()

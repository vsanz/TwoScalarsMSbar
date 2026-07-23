#!/usr/bin/env python3
"""Run low-velocity mini-grid diagnostics for factorisation breakdown."""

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
VELOCITIES = (0.2, 1.0e-2, 1.0e-3, 1.0e-4)
PAPER_DIR = REPO_ROOT / "figures" / "paper"
FIG5_COMBINED_PDF = PAPER_DIR / "fig5_combined.pdf"
FIG5_PANEL_PDFS = tuple(PAPER_DIR / f"fig5_panel_{letter}.pdf" for letter in ("a", "b", "c", "d"))
RESONANCE_ETAS = (
    np.pi**2 / 6.0,
    4.0 * np.pi**2 / 6.0,
    9.0 * np.pi**2 / 6.0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=30)
    return parser.parse_args()


def velocity_tag(v: float) -> str:
    return f"{v:g}".replace(".", "p")


def log_edges(values: np.ndarray) -> np.ndarray:
    """Return bin edges centered on logarithmically spaced grid values."""
    log_values = np.log10(values)
    log_edges_inner = 0.5 * (log_values[:-1] + log_values[1:])
    first = log_values[0] - 0.5 * (log_values[1] - log_values[0])
    last = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])
    return 10.0 ** np.concatenate(([first], log_edges_inner, [last]))


def save_heatmap(
    output: Path,
    eta_values: np.ndarray,
    lambda_m_values: np.ndarray,
    z_values: np.ndarray,
    *,
    label: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    mesh = ax.pcolormesh(
        log_edges(eta_values),
        log_edges(lambda_m_values),
        z_values,
        shading="auto",
    )
    for eta in RESONANCE_ETAS:
        ax.axvline(eta, color="white", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axvline(eta, color="black", linestyle="--", linewidth=0.45, alpha=0.65)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eta = alpha M / mphi")
    ax.set_ylabel("lambda_m")
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, label=label)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def draw_ratio_heatmap(
    ax: plt.Axes,
    eta_values: np.ndarray,
    lambda_m_values: np.ndarray,
    z_values: np.ndarray,
    *,
    title: str,
) -> None:
    mesh = ax.pcolormesh(
        log_edges(eta_values),
        log_edges(lambda_m_values),
        z_values,
        shading="auto",
    )
    for eta in RESONANCE_ETAS:
        ax.axvline(eta, color="white", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.axvline(eta, color="black", linestyle="--", linewidth=0.45, alpha=0.65)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\eta=\alpha M/m_\phi$")
    ax.set_ylabel(r"$\lambda_m$")
    ax.set_title(title)
    return mesh


def save_combined_ratio_figure(
    ratio_payloads: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.0), constrained_layout=True, sharex=True, sharey=True)
    meshes = []
    for ax, payload in zip(axes.flat, ratio_payloads):
        v, eta_values, lambda_m_values, log10_ratio_grid = payload
        mesh = draw_ratio_heatmap(
            ax,
            eta_values,
            lambda_m_values,
            log10_ratio_grid,
            title=rf"$v={v:g}$",
        )
        meshes.append(mesh)
    cbar = fig.colorbar(meshes[-1], ax=axes)
    cbar.set_label("log10(S_full / S_standard)")
    fig.savefig(FIG5_COMBINED_PDF)
    plt.close(fig)

    for path, payload in zip(FIG5_PANEL_PDFS, ratio_payloads):
        v, eta_values, lambda_m_values, log10_ratio_grid = payload
        fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
        mesh = draw_ratio_heatmap(
            ax,
            eta_values,
            lambda_m_values,
            log10_ratio_grid,
            title=rf"$v={v:g}$",
        )
        fig.colorbar(mesh, ax=ax, label="log10(S_full / S_standard)")
        fig.savefig(path)
        plt.close(fig)


def format_point(row: dict[str, float]) -> str:
    return (
        f"lambda_m={row['lambda_m']:.6e}, "
        f"kappa/M={row['kappa_over_M']:.6e}, "
        f"alpha={row['alpha']:.6e}, "
        f"eta={row['eta']:.6e}, "
        f"S_standard={row['S_standard']:.6e}, "
        f"S_full={row['S_full']:.6e}, "
        f"denominator={row['denominator_abs_squared']:.6e}, "
        f"ratio={row['ratio_full_to_standard']:.6e}, "
    )


def evaluate_velocity(
    v: float,
    lambda_m_values: np.ndarray,
    kappa_over_m_values: np.ndarray,
) -> tuple[
    list[dict[str, float]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    rows: list[dict[str, float]] = []
    eta_values = np.empty_like(kappa_over_m_values)
    log10_ratio_grid = np.empty((len(lambda_m_values), len(kappa_over_m_values)))
    denominator_grid = np.empty_like(log10_ratio_grid)
    s_standard_grid = np.empty_like(log10_ratio_grid)

    for i, lambda_m in enumerate(lambda_m_values):
        for j, kappa_over_m in enumerate(kappa_over_m_values):
            params = ModelParams(
                M=MASS,
                mphi=MPHI,
                kappa=float(kappa_over_m * MASS),
                lambda_h=LAMBDA_H,
                lambda_m=float(lambda_m),
                lambda_3=LAMBDA_3,
                mu=MASS,
            )
            eta = params.alpha * params.M / params.mphi
            eta_values[j] = eta
            sigma_v_tree = sigma_ann_v_tree(params)
            enhancement = full_enhancement(params, v)
            ratio = enhancement.S_full / enhancement.S_standard
            log10_ratio = np.log10(ratio)

            row = {
                "M": MASS,
                "mphi": MPHI,
                "lambda_h": LAMBDA_H,
                "lambda_3": LAMBDA_3,
                "mu": MASS,
                "v": v,
                "lambda_m": float(lambda_m),
                "kappa_over_M": float(kappa_over_m),
                "kappa": float(kappa_over_m * MASS),
                "alpha": params.alpha,
                "eta": eta,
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
            s_standard_grid[i, j] = enhancement.S_standard

    return rows, eta_values, log10_ratio_grid, denominator_grid, s_standard_grid


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(v: float, rows: list[dict[str, float]]) -> None:
    s_standard = np.asarray([row["S_standard"] for row in rows])
    s_full = np.asarray([row["S_full"] for row in rows])
    denominators = np.asarray([row["denominator_abs_squared"] for row in rows])
    ratios = np.asarray([row["ratio_full_to_standard"] for row in rows])
    min_ratio_row = min(rows, key=lambda row: row["ratio_full_to_standard"])
    max_ratio_row = max(rows, key=lambda row: row["ratio_full_to_standard"])
    max_standard_row = max(rows, key=lambda row: row["S_standard"])
    min_denominator_row = min(rows, key=lambda row: row["denominator_abs_squared"])
    max_denominator_row = max(rows, key=lambda row: row["denominator_abs_squared"])

    print(f"\nv = {v:.6e}")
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
    print(f"largest S_standard point: {format_point(max_standard_row)}")
    print(f"smallest ratio point: {format_point(min_ratio_row)}")
    print(f"largest ratio point: {format_point(max_ratio_row)}")
    print(f"smallest denominator point: {format_point(min_denominator_row)}")
    print(f"largest denominator point: {format_point(max_denominator_row)}")


def main() -> None:
    args = parse_args()
    lambda_m_values = np.logspace(-4.0, 0.0, args.n)
    kappa_over_m_values = np.logspace(-3.0, 0.0, args.n)
    csv_dir = REPO_ROOT / "data" / "checks"
    figure_dir = REPO_ROOT / "figures" / "checks"
    ratio_payloads: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    for v in VELOCITIES:
        tag = velocity_tag(v)
        print(f"evaluating v = {v:.6e}")
        rows, eta_values, log10_ratio_grid, denominator_grid, s_standard_grid = evaluate_velocity(
            v,
            lambda_m_values,
            kappa_over_m_values,
        )

        csv_path = csv_dir / f"mini_grid_factorisation_M1000_mphi10_v{tag}.csv"
        ratio_path = figure_dir / f"mini_grid_log10_full_over_standard_v{tag}.pdf"
        denominator_path = figure_dir / f"mini_grid_denominator_v{tag}.pdf"
        sstandard_path = figure_dir / f"mini_grid_Sstandard_v{tag}.pdf"

        save_csv(csv_path, rows)
        save_heatmap(
            ratio_path,
            eta_values,
            lambda_m_values,
            log10_ratio_grid,
            label="log10(S_full / S_standard)",
            title=f"Full over standard enhancement at v = {v:g}",
        )
        ratio_payloads.append((v, eta_values.copy(), lambda_m_values.copy(), log10_ratio_grid.copy()))
        save_heatmap(
            denominator_path,
            eta_values,
            lambda_m_values,
            denominator_grid,
            label="|1 + u G_MSbar|^2",
            title=f"Contact denominator at v = {v:g}",
        )
        save_heatmap(
            sstandard_path,
            eta_values,
            lambda_m_values,
            s_standard_grid,
            label="S_standard",
            title=f"Standard Sommerfeld factor at v = {v:g}",
        )

        print(f"wrote {csv_path}")
        print(f"wrote {ratio_path}")
        print(f"wrote {denominator_path}")
        print(f"wrote {sstandard_path}")
        print_summary(v, rows)

    save_combined_ratio_figure(ratio_payloads)
    print(f"wrote {FIG5_COMBINED_PDF}")
    for path in FIG5_PANEL_PDFS:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

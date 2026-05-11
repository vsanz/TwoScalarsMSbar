#!/usr/bin/env python3
"""Resonance band 2D scan of the ratio R(gk, r; v) = S_full / S_standard for lambda_m = 1."""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa
from simp.tree_level import sigma_ann_v_tree

MASS = 1000.0
LAMBDA_H = 0.1
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU = MASS

N_VALUES = list(range(1, 11))
ETA_NS = [(n, math.pi**2 * n**2 / 6.0) for n in N_VALUES]
R_VALUES = np.logspace(-6.0, -1.0, 20)
DELTA_VALUES = np.linspace(-0.05, 0.05, 31)
VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
VELOCITY_LABELS = ["freezeout", "cluster", "milkyway", "dwarf"]

CSV_FILE = REPO_ROOT / "data" / "physics" / "resonance_band_scan_lambda_m1.csv"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "resonance_band_scan_summary.txt"


def compute_scan_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    total = len(VELOCITIES) * len(ETA_NS) * len(R_VALUES) * len(DELTA_VALUES)
    count = 0
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for n, eta_n in ETA_NS:
            for r in R_VALUES:
                for delta in DELTA_VALUES:
                    count += 1
                    if count % 500 == 0:
                        print(f"Progress: {count}/{total}", flush=True)
                    eta = eta_n * (1.0 + delta)
                    alpha = eta * r
                    # Apply masks early to skip expensive computations
                    if alpha >= 1.0:
                        continue
                    gk = math.sqrt(4.0 * math.pi * alpha)
                    if gk > 1.0:
                        continue
                    mphi = r * MASS
                    kappa = gk * MASS
                    params = ModelParams(
                        M=MASS,
                        mphi=mphi,
                        kappa=kappa,
                        lambda_h=LAMBDA_H,
                        lambda_m=LAMBDA_M,
                        lambda_3=LAMBDA_3,
                        mu=MU,
                    )
                    try:
                        s_standard = sommerfeld_factor_yukawa(params, float(v))
                        enhancement = full_enhancement(params, float(v))
                        sigma_v_tree_val = sigma_ann_v_tree(params)
                    except Exception:
                        continue
                    if s_standard <= 0.0 or not np.isfinite(s_standard):
                        continue
                    if enhancement.S_full <= 0.0 or not np.isfinite(enhancement.S_full):
                        continue
                    if enhancement.denominator <= 0.0 or not np.isfinite(enhancement.denominator):
                        continue
                    ratio = enhancement.S_full / s_standard
                    if not np.isfinite(ratio) or ratio <= 0.0:
                        continue
                    rows.append(
                        {
                            "n": int(n),
                            "eta_n": float(eta_n),
                            "r": float(r),
                            "delta": float(delta),
                            "eta": float(eta),
                            "alpha": float(alpha),
                            "gk": float(gk),
                            "mphi": float(mphi),
                            "kappa": float(kappa),
                            "velocity_label": label,
                            "v": float(v),
                            "S_standard": float(s_standard),
                            "S_full": float(enhancement.S_full),
                            "ratio": float(ratio),
                            "log10_ratio": float(math.log10(ratio)),
                            "denominator_abs_squared": float(enhancement.denominator),
                            "sigma_v_tree": float(sigma_v_tree_val),
                        }
                    )
    return rows


def save_csv(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_min_max_by_n(rows: list[dict[str, float]], min_or_max: str) -> None:
    assert min_or_max in ("min", "max")
    cmap = plt.get_cmap("RdBu_r")
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        subset = [row for row in rows if row["velocity_label"] == label]
        if not subset:
            continue
        n_unique = sorted(set(row["n"] for row in subset))
        r_unique = sorted(set(row["r"] for row in subset))
        grid = np.full((len(n_unique), len(r_unique)), np.nan)
        for i, n in enumerate(n_unique):
            for j, r in enumerate(r_unique):
                ratios = [row["log10_ratio"] for row in subset if row["n"] == n and row["r"] == r]
                if ratios:
                    grid[i, j] = (min if min_or_max == "min" else max)(ratios)
        vmin = np.nanmin(grid)
        vmax = np.nanmax(grid)
        if vmin < 0 < vmax:
            norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
        else:
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
        fig, ax = plt.subplots(figsize=(8, 6))
        mesh = ax.pcolormesh(
            np.log10(r_unique),
            n_unique,
            grid,
            cmap=cmap,
            norm=norm,
            shading="auto",
        )
        ax.set_xlabel(r"$\log_{10}(r)$")
        ax.set_ylabel("n")
        ax.set_title(f"{min_or_max.capitalize()} log10(ratio) over delta, {label}, v={v:g}")
        ax.grid(True, alpha=0.3)
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(r"$\log_{10}(S_{\mathrm{full}} / S_{\mathrm{standard}})$")
        path = REPO_ROOT / "figures" / "physics" / f"resonance_band_{min_or_max}_ratio_by_n_v{v}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix('.png'))
        plt.close(fig)


def plot_detail_n(rows: list[dict[str, float]], selected_ns: list[int]) -> None:
    cmap = plt.get_cmap("RdBu_r")
    for n in selected_ns:
        n_rows = [row for row in rows if row["n"] == n]
        if not n_rows:
            continue
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 10), constrained_layout=True)
        meshes = []
        for ax, label, v in zip(axes.ravel(), VELOCITY_LABELS, VELOCITIES):
            subset = [row for row in n_rows if row["velocity_label"] == label]
            if not subset:
                ax.axis("off")
                continue
            r_unique = sorted(set(row["r"] for row in subset))
            delta_unique = sorted(set(row["delta"] for row in subset))
            grid = np.full((len(delta_unique), len(r_unique)), np.nan)
            for i, delta in enumerate(delta_unique):
                for j, r in enumerate(r_unique):
                    ratios = [row["log10_ratio"] for row in subset if row["delta"] == delta and row["r"] == r]
                    if ratios:
                        grid[i, j] = ratios[0]  # should be one
            vmin = np.nanmin(grid)
            vmax = np.nanmax(grid)
            if vmin < 0 < vmax:
                norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
            else:
                norm = plt.Normalize(vmin=vmin, vmax=vmax)
            mesh = ax.pcolormesh(
                np.log10(r_unique),
                delta_unique,
                grid,
                cmap=cmap,
                norm=norm,
                shading="auto",
            )
            meshes.append(mesh)
            ax.set_xlabel(r"$\log_{10}(r)$")
            ax.set_ylabel(r"$\delta = \eta / \eta_n - 1$")
            ax.set_title(f"n={n}, {label}, v={v:g}")
            ax.grid(True, alpha=0.3)
        if meshes:
            cbar = fig.colorbar(meshes[-1], ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
            cbar.set_label(r"$\log_{10}(S_{\mathrm{full}} / S_{\mathrm{standard}})$")
        path = REPO_ROOT / "figures" / "physics" / f"resonance_band_detail_n{n}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix('.png'))
        plt.close(fig)


def summarize_rows(rows: list[dict[str, float]]) -> str:
    lines = ["Resonance band scan summary\n"]
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for n, eta_n in ETA_NS:
            subset = [row for row in rows if row["velocity_label"] == label and row["n"] == n]
            if not subset:
                continue
            min_ratio_row = min(subset, key=lambda row: row["ratio"])
            max_ratio_row = max(subset, key=lambda row: row["ratio"])
            max_standard_row = max(subset, key=lambda row: row["S_standard"])
            max_full_row = max(subset, key=lambda row: row["S_full"])
            lines.append(f"v={v:g} ({label}), n={n}, eta_n={eta_n:.6e}\n")
            lines.append(f"  min ratio={min_ratio_row['ratio']:.6e} at r={min_ratio_row['r']:.6e}, delta={min_ratio_row['delta']:.6e}, gk={min_ratio_row['gk']:.6e}, alpha={min_ratio_row['alpha']:.6e}, eta={min_ratio_row['eta']:.6e}\n")
            lines.append(f"  max ratio={max_ratio_row['ratio']:.6e} at r={max_ratio_row['r']:.6e}, delta={max_ratio_row['delta']:.6e}, gk={max_ratio_row['gk']:.6e}, alpha={max_ratio_row['alpha']:.6e}, eta={max_ratio_row['eta']:.6e}\n")
            lines.append(f"  max S_standard={max_standard_row['S_standard']:.6e} at r={max_standard_row['r']:.6e}, delta={max_standard_row['delta']:.6e}, gk={max_standard_row['gk']:.6e}, alpha={max_standard_row['alpha']:.6e}, eta={max_standard_row['eta']:.6e}\n")
            lines.append(f"  max S_full={max_full_row['S_full']:.6e} at r={max_full_row['r']:.6e}, delta={max_full_row['delta']:.6e}, gk={max_full_row['gk']:.6e}, alpha={max_full_row['alpha']:.6e}, eta={max_full_row['eta']:.6e}\n")
            lines.append("\n")
    return "".join(lines)


def main() -> None:
    rows = compute_scan_rows()
    if not rows:
        raise RuntimeError("No valid rows were computed.")
    save_csv(rows, CSV_FILE)

    plot_min_max_by_n(rows, "min")
    plot_min_max_by_n(rows, "max")
    plot_detail_n(rows, [3, 5, 8])

    summary_text = summarize_rows(rows)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary_text)
    print(summary_text)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {SUMMARY_FILE}")
    print("wrote figures/physics/resonance_band_min_ratio_by_n_v*.pdf")
    print("wrote figures/physics/resonance_band_max_ratio_by_n_v*.pdf")
    print("wrote figures/physics/resonance_band_detail_n*.pdf")


if __name__ == "__main__":
    main()

def compute_scan_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for n, eta_n in ETA_NS:
            for r in R_VALUES:
                for delta in DELTA_VALUES:
                    eta = eta_n * (1.0 + delta)
                    alpha = eta * r
                    # if alpha >= 1.0:
                    #     continue
                    gk = math.sqrt(4.0 * math.pi * alpha)
                    # if gk > 1.0:
                    #     continue
                    mphi = r * MASS
                    kappa = gk * MASS
                    params = ModelParams(
                        M=MASS,
                        mphi=mphi,
                        kappa=kappa,
                        lambda_h=LAMBDA_H,
                        lambda_m=LAMBDA_M,
                        lambda_3=LAMBDA_3,
                        mu=MU,
                    )
                    try:
                        s_standard = sommerfeld_factor_yukawa(params, float(v))
                        enhancement = full_enhancement(params, float(v))
                        sigma_v_tree_val = sigma_ann_v_tree(params)
                    except Exception:
                        continue
                    rows.append(
                        {
                            "n": int(n),
                            "eta_n": float(eta_n),
                            "r": float(r),
                            "delta": float(delta),
                            "eta": float(eta),
                            "alpha": float(alpha),
                            "gk": float(gk),
                            "mphi": float(mphi),
                            "kappa": float(kappa),
                            "velocity_label": label,
                            "v": float(v),
                            "S_standard": float(s_standard),
                            "S_full": float(enhancement.S_full),
                            "ratio": float(ratio),
                            "log10_ratio": float(math.log10(ratio)),
                            "denominator_abs_squared": float(enhancement.denominator),
                            "sigma_v_tree": float(sigma_v_tree_val),
                        }
                    )
def plot_min_max_by_n(rows: list[dict[str, float]], min_or_max: str) -> None:
    assert min_or_max in ("min", "max")
    cmap = plt.get_cmap("RdBu_r")
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        subset = [row for row in rows if row["velocity_label"] == label]
        if not subset:
            continue
        n_unique = sorted(set(row["n"] for row in subset))
        r_unique = sorted(set(row["r"] for row in subset))
        grid = np.full((len(n_unique), len(r_unique)), np.nan)
        for i, n in enumerate(n_unique):
            for j, r in enumerate(r_unique):
                ratios = [row["log10_ratio"] for row in subset if row["n"] == n and row["r"] == r]
                if ratios:
                    grid[i, j] = (min if min_or_max == "min" else max)(ratios)
        vmin = np.nanmin(grid)
        vmax = np.nanmax(grid)
        if vmin < 0 < vmax:
            norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
        else:
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
        fig, ax = plt.subplots(figsize=(8, 6))
        mesh = ax.pcolormesh(
            np.log10(r_unique),
            n_unique,
            grid,
            cmap=cmap,
            norm=norm,
            shading="auto",
        )
        ax.set_xlabel(r"$\log_{10}(r)$")
        ax.set_ylabel("n")
        ax.set_title(f"{min_or_max.capitalize()} log10(ratio) over delta, {label}, v={v:g}")
        ax.grid(True, alpha=0.3)
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(r"$\log_{10}(S_{\mathrm{full}} / S_{\mathrm{standard}})$")
        path = REPO_ROOT / "figures" / "physics" / f"resonance_band_{min_or_max}_ratio_by_n_v{v}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix('.png'))
def plot_detail_n(rows: list[dict[str, float]], selected_ns: list[int]) -> None:
    cmap = plt.get_cmap("RdBu_r")
    for n in selected_ns:
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 10), constrained_layout=True)
        for ax, label, v in zip(axes.ravel(), VELOCITY_LABELS, VELOCITIES):
            subset = [row for row in rows if row["velocity_label"] == label and row["n"] == n]
            if not subset:
                continue
            r_unique = sorted(set(row["r"] for row in subset))
            delta_unique = sorted(set(row["delta"] for row in subset))
            grid = np.full((len(delta_unique), len(r_unique)), np.nan)
            for i, delta in enumerate(delta_unique):
                for j, r in enumerate(r_unique):
                    ratios = [row["log10_ratio"] for row in subset if row["delta"] == delta and row["r"] == r]
                    if ratios:
                        grid[i, j] = ratios[0]  # should be one
            vmin = np.nanmin(grid)
            vmax = np.nanmax(grid)
            if vmin < 0 < vmax:
                norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
            else:
                norm = plt.Normalize(vmin=vmin, vmax=vmax)
            mesh = ax.pcolormesh(
                np.log10(r_unique),
                delta_unique,
                grid,
                cmap=cmap,
                norm=norm,
                shading="auto",
            )
            ax.set_xlabel(r"$\log_{10}(r)$")
            ax.set_ylabel(r"$\delta = \eta / \eta_n - 1$")
            ax.set_title(f"n={n}, {label}, v={v:g}")
            ax.grid(True, alpha=0.3)
        cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
        cbar.set_label(r"$\log_{10}(S_{\mathrm{full}} / S_{\mathrm{standard}})$")
        path = REPO_ROOT / "figures" / "physics" / f"resonance_band_detail_n{n}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix('.png'))
def summarize_rows(rows: list[dict[str, float]]) -> str:
    lines = ["Resonance band scan summary\n"]
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for n, eta_n in ETA_NS:
            subset = [row for row in rows if row["velocity_label"] == label and row["n"] == n]
            if not subset:
                continue
            min_ratio_row = min(subset, key=lambda row: row["ratio"])
            max_ratio_row = max(subset, key=lambda row: row["ratio"])
            max_standard_row = max(subset, key=lambda row: row["S_standard"])
            max_full_row = max(subset, key=lambda row: row["S_full"])
            lines.append(f"v={v:g} ({label}), n={n}, eta_n={eta_n:.6e}\n")
            lines.append(f"  min ratio={min_ratio_row['ratio']:.6e} at r={min_ratio_row['r']:.6e}, delta={min_ratio_row['delta']:.6e}, gk={min_ratio_row['gk']:.6e}, alpha={min_ratio_row['alpha']:.6e}, eta={min_ratio_row['eta']:.6e}\n")
            lines.append(f"  max ratio={max_ratio_row['ratio']:.6e} at r={max_ratio_row['r']:.6e}, delta={max_ratio_row['delta']:.6e}, gk={max_ratio_row['gk']:.6e}, alpha={max_ratio_row['alpha']:.6e}, eta={max_ratio_row['eta']:.6e}\n")
            lines.append(f"  max S_standard={max_standard_row['S_standard']:.6e} at r={max_standard_row['r']:.6e}, delta={max_standard_row['delta']:.6e}, gk={max_standard_row['gk']:.6e}, alpha={max_standard_row['alpha']:.6e}, eta={max_standard_row['eta']:.6e}\n")
            lines.append(f"  max S_full={max_full_row['S_full']:.6e} at r={max_full_row['r']:.6e}, delta={max_full_row['delta']:.6e}, gk={max_full_row['gk']:.6e}, alpha={max_full_row['alpha']:.6e}, eta={max_full_row['eta']:.6e}\n")
            lines.append("\n")
    return "".join(lines)


def main() -> None:
    rows = compute_scan_rows()
    if not rows:
        raise RuntimeError("No valid rows were computed.")
    save_csv(rows, CSV_FILE)

    plot_min_max_by_n(rows, "min")
    plot_min_max_by_n(rows, "max")
    plot_detail_n(rows, [3, 5, 8])

    summary_text = summarize_rows(rows)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary_text)
    print(summary_text)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {SUMMARY_FILE}")
    print("wrote figures/physics/resonance_band_min_ratio_by_n_v*.pdf")
    print("wrote figures/physics/resonance_band_max_ratio_by_n_v*.pdf")
    print("wrote figures/physics/resonance_band_detail_n*_v*.pdf")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""2D scan of the ratio R(gk, r; v) = S_full / S_standard for lambda_m = 1."""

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
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np
from scipy.interpolate import griddata

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa

MASS = 1000.0
LAMBDA_H = 0.1
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU = MASS

GK_COARSE = np.logspace(-3.0, 0.0, 30)  # further reduced
R_COARSE = np.logspace(-6.0, -1.0, 45)  # further reduced
DELTA_EXCESS = np.linspace(-0.12, 0.12, 31)
ETA_NS = [(n, math.pi**2 * n**2 / 6.0) for n in range(1, 11)]
VELOCITIES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
VELOCITY_LABELS = ["freezeout", "cluster", "milkyway", "dwarf"]

CSV_FILE = REPO_ROOT / "data" / "physics" / "ratio_2d_gk_r_lambda_m1.csv"
PDF_FILE = REPO_ROOT / "figures" / "physics" / "ratio_2d_gk_r_lambda_m1.pdf"
PDF_RAW_FILE = REPO_ROOT / "figures" / "physics" / "ratio_2d_gk_r_lambda_m1_raw.pdf"
PNG_FILE = REPO_ROOT / "figures" / "physics" / "ratio_2d_gk_r_lambda_m1.png"
PNG_RAW_FILE = REPO_ROOT / "figures" / "physics" / "ratio_2d_gk_r_lambda_m1_raw.png"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "ratio_2d_gk_r_lambda_m1_summary.txt"


class ScanConfig:
    def __init__(self) -> None:
        self.gk_min: float = 1.0e-3
        self.gk_max: float = 1.0
        self.r_min: float = 1.0e-6
        self.r_max: float = 1.0e-1
        self.gk_coarse: np.ndarray = GK_COARSE
        self.r_coarse: np.ndarray = R_COARSE


def log_edges(values: np.ndarray) -> np.ndarray:
    log_values = np.log10(values)
    inner = 0.5 * (log_values[:-1] + log_values[1:])
    first = log_values[0] - 0.5 * (log_values[1] - log_values[0])
    last = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])
    return 10.0 ** np.concatenate(([first], inner, [last]))


def build_r_for_gk(gk: float, config: ScanConfig) -> np.ndarray:
    r_values = [config.r_coarse]
    for n, eta_n in ETA_NS:
        r_n = gk**2 / (4.0 * math.pi * eta_n)
        if not (config.r_min <= r_n <= config.r_max):
            continue
        refined = r_n * 10.0 ** DELTA_EXCESS
        refined = refined[(refined >= config.r_min) & (refined <= config.r_max)]
        r_values.append(refined)
    merged = np.unique(np.concatenate(r_values))
    return merged


def compute_scan_rows(config: ScanConfig) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        for gk in config.gk_coarse:
            r_values = build_r_for_gk(gk, config)
            for r in r_values:
                alpha = gk**2 / (4.0 * math.pi * r)
                if alpha >= 1.0:
                    continue
                params = ModelParams(
                    M=MASS,
                    mphi=float(r * MASS),
                    kappa=float(gk * MASS),
                    lambda_h=LAMBDA_H,
                    lambda_m=LAMBDA_M,
                    lambda_3=LAMBDA_3,
                    mu=MU,
                )
                try:
                    s_standard = sommerfeld_factor_yukawa(params, float(v))
                    enhancement = full_enhancement(params, float(v))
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
                        "gk": float(gk),
                        "r": float(r),
                        "alpha": float(alpha),
                        "eta": float(alpha / r),
                        "velocity_label": label,
                        "v": float(v),
                        "S_standard": float(s_standard),
                        "S_full": float(enhancement.S_full),
                        "ratio": float(ratio),
                        "log10_ratio": float(math.log10(ratio)),
                        "denominator_abs_squared": float(enhancement.denominator),
                    }
                )
    return rows


def save_csv(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_regular_grid(config: ScanConfig, n_r: int = 50, n_gk: int = 50) -> tuple[np.ndarray, np.ndarray]:
    r_grid = np.logspace(math.log10(config.r_min), math.log10(config.r_max), n_r)
    gk_grid = np.logspace(math.log10(config.gk_min), math.log10(config.gk_max), n_gk)
    return r_grid, gk_grid


def interpolate_to_grid(rows: list[dict[str, float]], r_grid: np.ndarray, gk_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.vstack(
        (
            np.log10(np.array([row["r"] for row in rows])),
            np.log10(np.array([row["gk"] for row in rows])),
        )
    ).T
    log10_ratio = np.array([row["log10_ratio"] for row in rows])
    raw_ratio = np.array([row["ratio"] for row in rows])

    grid_x, grid_y = np.meshgrid(np.log10(r_grid), np.log10(gk_grid))
    grid_points = np.vstack((grid_x.ravel(), grid_y.ravel())).T
    grid_log10_ratio = griddata(points, log10_ratio, grid_points, method="linear", fill_value=np.nan)
    grid_ratio = griddata(points, raw_ratio, grid_points, method="linear", fill_value=np.nan)

    mask_nan = np.isnan(grid_log10_ratio)
    if np.any(mask_nan):
        grid_log10_ratio[mask_nan] = griddata(points, log10_ratio, grid_points[mask_nan], method="nearest")
    mask_nan = np.isnan(grid_ratio)
    if np.any(mask_nan):
        grid_ratio[mask_nan] = griddata(points, raw_ratio, grid_points[mask_nan], method="nearest")

    return grid_log10_ratio.reshape(grid_x.shape), grid_ratio.reshape(grid_x.shape)


def plot_panels(
    path: Path,
    r_grid: np.ndarray,
    gk_grid: np.ndarray,
    log10_ratio_grid: np.ndarray,
    ratio_grid: np.ndarray,
    config: ScanConfig,
) -> None:
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12.0, 10.0), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r")

    for ax, label, v in zip(axes.ravel(), VELOCITY_LABELS, VELOCITIES):
        rows = [row for row in rows_all if row["velocity_label"] == label]
        if not rows:
            continue
        log10_ratio_grid_sub, _ = interpolate_to_grid(rows, r_grid, gk_grid)
        vmin = np.nanmin(log10_ratio_grid_sub)
        vmax = np.nanmax(log10_ratio_grid_sub)
        if vmin < 0 < vmax:
            norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
        else:
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
        mesh = ax.pcolormesh(
            log_edges(r_grid),
            log_edges(gk_grid),
            log10_ratio_grid_sub,
            cmap=cmap,
            norm=norm,
            shading="auto",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r = m_{\phi} / M")
        ax.set_ylabel("gk = \kappa / M")
        ax.set_title(f"{label}, v={v:g}")
        ax.grid(True, which="both", alpha=0.3)
        for n, eta_n in ETA_NS:
            if n > 10:
                continue
            r_plot = np.logspace(math.log10(config.r_min), math.log10(config.r_max), 400)
            gk_curve = np.sqrt(4.0 * math.pi * r_plot * eta_n)
            mask = (gk_curve >= config.gk_min) & (gk_curve <= config.gk_max)
            if not np.any(mask):
                continue
            ax.plot(r_plot[mask], gk_curve[mask], color="white", linestyle="--", linewidth=1.0)
            if n <= 5 and np.any(mask):
                mid = np.searchsorted(r_plot[mask], 10**((math.log10(config.r_min) + math.log10(config.r_max)) / 2.0))
                idx = min(mid, len(r_plot[mask]) - 1)
                ax.text(
                    r_plot[mask][idx],
                    gk_curve[mask][idx],
                    rf"$\eta_{{{n}}}$",
                    color="white",
                    fontsize=8,
                    ha="center",
                    va="bottom",
                )
        gk_alpha_03 = math.sqrt(4.0 * math.pi * 0.3)
        if config.gk_min <= gk_alpha_03 <= config.gk_max:
            ax.axhline(gk_alpha_03, color="yellow", linestyle="-.", linewidth=1.0)
            ax.text(config.r_min * 1.2, gk_alpha_03, r"$\,\alpha=0.3$", color="yellow", fontsize=8, va="bottom")
        gk_alpha_1 = math.sqrt(4.0 * math.pi * 1.0)
        if config.gk_min <= gk_alpha_1 <= config.gk_max:
            ax.axhline(gk_alpha_1, color="orange", linestyle="-.", linewidth=1.0)
            ax.text(config.r_min * 1.2, gk_alpha_1, r"$\,\alpha=1$", color="orange", fontsize=8, va="bottom")

    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.set_label(r"$\,\log_{10}(S_{\mathrm{full}} / S_{\mathrm{standard}})$")
    fig.savefig(path)
    fig.savefig(path.with_suffix('.png'))
    plt.close(fig)


def plot_raw_panels(path: Path, r_grid: np.ndarray, gk_grid: np.ndarray, ratio_grid: np.ndarray, config: ScanConfig) -> None:
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12.0, 10.0), constrained_layout=True)
    norm = LogNorm(vmin=np.nanmax([np.nanmin(ratio_grid), 1e-6]), vmax=np.nanmax(ratio_grid))

    for ax, label, v in zip(axes.ravel(), VELOCITY_LABELS, VELOCITIES):
        rows = [row for row in rows_all if row["velocity_label"] == label]
        if not rows:
            continue
        _, ratio_grid_sub = interpolate_to_grid(rows, r_grid, gk_grid)
        mesh = ax.pcolormesh(
            log_edges(r_grid),
            log_edges(gk_grid),
            ratio_grid_sub,
            cmap="viridis",
            norm=norm,
            shading="auto",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r = m_{\phi} / M")
        ax.set_ylabel("gk = \kappa / M")
        ax.set_title(f"{label}, v={v:g}")
        ax.grid(True, which="both", alpha=0.3)
        for n, eta_n in ETA_NS:
            r_plot = np.logspace(math.log10(config.r_min), math.log10(config.r_max), 400)
            gk_curve = np.sqrt(4.0 * math.pi * r_plot * eta_n)
            mask = (gk_curve >= config.gk_min) & (gk_curve <= config.gk_max)
            if not np.any(mask):
                continue
            ax.plot(r_plot[mask], gk_curve[mask], color="white", linestyle="--", linewidth=1.0)
            if n <= 5 and np.any(mask):
                mid = np.searchsorted(r_plot[mask], 10**((math.log10(config.r_min) + math.log10(config.r_max)) / 2.0))
                idx = min(mid, len(r_plot[mask]) - 1)
                ax.text(
                    r_plot[mask][idx],
                    gk_curve[mask][idx],
                    rf"$\eta_{{{n}}}$",
                    color="white",
                    fontsize=8,
                    ha="center",
                    va="bottom",
                )
        gk_alpha_03 = math.sqrt(4.0 * math.pi * 0.3)
        if config.gk_min <= gk_alpha_03 <= config.gk_max:
            ax.axhline(gk_alpha_03, color="yellow", linestyle="-.", linewidth=1.0)
            ax.text(config.r_min * 1.2, gk_alpha_03, r"$\,\alpha=0.3$", color="yellow", fontsize=8, va="bottom")
        gk_alpha_1 = math.sqrt(4.0 * math.pi * 1.0)
        if config.gk_min <= gk_alpha_1 <= config.gk_max:
            ax.axhline(gk_alpha_1, color="orange", linestyle="-.", linewidth=1.0)
            ax.text(config.r_min * 1.2, gk_alpha_1, r"$\,\alpha=1$", color="orange", fontsize=8, va="bottom")

    cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.set_label(r"$S_{\mathrm{full}} / S_{\mathrm{standard}}$")
    fig.savefig(path)
    fig.savefig(path.with_suffix('.png'))
    plt.close(fig)


def summarize_rows(rows: list[dict[str, float]]) -> str:
    lines = ["2D ratio scan summary\n"]
    for label, v in zip(VELOCITY_LABELS, VELOCITIES):
        subset = [row for row in rows if row["velocity_label"] == label]
        if not subset:
            continue
        ratios = np.array([row["ratio"] for row in subset])
        s_standard = np.array([row["S_standard"] for row in subset])
        s_full = np.array([row["S_full"] for row in subset])
        min_ratio_row = min(subset, key=lambda row: row["ratio"])
        max_ratio_row = max(subset, key=lambda row: row["ratio"])
        max_standard_row = max(subset, key=lambda row: row["S_standard"])
        max_full_row = max(subset, key=lambda row: row["S_full"])
        lines.append(f"v={v:g} ({label})\n")
        lines.append(f"  min ratio={min_ratio_row['ratio']:.6e} at gk={min_ratio_row['gk']:.6e}, r={min_ratio_row['r']:.6e}, eta={min_ratio_row['eta']:.6e}\n")
        lines.append(f"  max ratio={max_ratio_row['ratio']:.6e} at gk={max_ratio_row['gk']:.6e}, r={max_ratio_row['r']:.6e}, eta={max_ratio_row['eta']:.6e}\n")
        lines.append(f"  max S_standard={max_standard_row['S_standard']:.6e} at gk={max_standard_row['gk']:.6e}, r={max_standard_row['r']:.6e}, eta={max_standard_row['eta']:.6e}\n")
        lines.append(f"  max S_full={max_full_row['S_full']:.6e} at gk={max_full_row['gk']:.6e}, r={max_full_row['r']:.6e}, eta={max_full_row['eta']:.6e}\n")
        lines.append("\n")
    return "".join(lines)


def main() -> None:
    config = ScanConfig()
    global rows_all
    rows_all = compute_scan_rows(config)
    if not rows_all:
        raise RuntimeError("No valid rows were computed.")
    save_csv(rows_all, CSV_FILE)

    r_grid, gk_grid = build_regular_grid(config)
    log10_ratio_grid, ratio_grid = interpolate_to_grid(rows_all, r_grid, gk_grid)

    plot_panels(PDF_FILE, r_grid, gk_grid, log10_ratio_grid, ratio_grid, config)
    plot_raw_panels(PDF_RAW_FILE, r_grid, gk_grid, ratio_grid, config)
    fig_raw_png = PNG_RAW_FILE
    fig_png = PNG_FILE
    Path(fig_png).parent.mkdir(parents=True, exist_ok=True)
    Path(fig_raw_png).parent.mkdir(parents=True, exist_ok=True)
    plt.close("all")

    summary_text = summarize_rows(rows_all)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(summary_text)
    print(summary_text)
    print(f"wrote {CSV_FILE}")
    print(f"wrote {PDF_FILE}")
    print(f"wrote {PNG_FILE}")
    print(f"wrote {PDF_RAW_FILE}")
    print(f"wrote {PNG_RAW_FILE}")
    print(f"wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

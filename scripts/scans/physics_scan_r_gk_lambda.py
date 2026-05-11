#!/usr/bin/env python3
"""Scan the physical parameters r, gk, and lambda_m in the Sommerfeld model."""

from __future__ import annotations

import argparse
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
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement
from simp.tree_level import sigma_ann_v_tree

MASS = 1000.0
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
MU = MASS
R_VALUES = np.logspace(-4.0, -1.0, 80)
GK_VALUES = np.logspace(-3.0, math.log10(2.5), 100)
LAMBDA_M_VALUES = [1.0e-4, 1.0e-2, 1.0e-1, 1.0, 4.0 * math.pi]
V_VALUES = [0.2, 1.0e-2, 1.0e-3, 1.0e-4]
ETA_NS = [(1, math.pi**2 / 6.0), (2, 4.0 * math.pi**2 / 6.0), (3, 9.0 * math.pi**2 / 6.0), (4, 16.0 * math.pi**2 / 6.0)]

SUMMARY_PATH = REPO_ROOT / "data" / "physics" / "scan_r_gk_summary.txt"


def lambda_m_tag(lambda_m: float) -> str:
    if np.isclose(lambda_m, 4.0 * math.pi):
        return "4pi"
    return f"{lambda_m:.0e}".replace("+", "")


def velocity_tag(v: float) -> str:
    return f"{v:.0e}".replace("+", "")


def build_paths(lambda_m: float, v: float) -> tuple[Path, Path, Path, Path]:
    lm_tag = lambda_m_tag(lambda_m)
    v_tag = velocity_tag(v)
    return (
        REPO_ROOT / "data" / "physics" / f"scan_r_gk_lambdam{lm_tag}_v{v_tag}.csv",
        REPO_ROOT / "figures" / "physics" / f"scan_r_gk_ratio_lambdam{lm_tag}_v{v_tag}.pdf",
        REPO_ROOT / "figures" / "physics" / f"scan_r_gk_Sstandard_lambdam{lm_tag}_v{v_tag}.pdf",
        REPO_ROOT / "figures" / "physics" / f"scan_r_gk_denominator_lambdam{lm_tag}_v{v_tag}.pdf",
    )


def log_edges(values: np.ndarray) -> np.ndarray:
    log_values = np.log10(values)
    inner = 0.5 * (log_values[:-1] + log_values[1:])
    first = log_values[0] - 0.5 * (log_values[1] - log_values[0])
    last = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])
    return 10.0 ** np.concatenate(([first], inner, [last]))


def compute_grid(lambda_m: float, v: float) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows: list[dict[str, float]] = []
    s_standard = np.full((len(GK_VALUES), len(R_VALUES)), np.nan)
    s_full = np.full_like(s_standard, np.nan)
    denominator = np.full_like(s_standard, np.nan)
    ratio = np.full_like(s_standard, np.nan)
    log10_ratio = np.full_like(s_standard, np.nan)

    for i, gk in enumerate(GK_VALUES):
        for j, r in enumerate(R_VALUES):
            alpha = gk**2 / (4.0 * math.pi * r)
            if alpha >= 1.0:
                continue
            params = ModelParams(
                M=MASS,
                mphi=float(r * MASS),
                kappa=float(gk * MASS),
                lambda_h=LAMBDA_H,
                lambda_m=float(lambda_m),
                lambda_3=LAMBDA_3,
                mu=MU,
            )
            try:
                enhancement = full_enhancement(params, float(v))
            except Exception:
                continue

            if not np.isfinite(enhancement.S_standard) or enhancement.S_standard <= 0.0:
                continue
            if not np.isfinite(enhancement.S_full) or enhancement.S_full <= 0.0:
                continue
            if not np.isfinite(enhancement.denominator) or enhancement.denominator <= 0.0:
                continue

            ratio_val = enhancement.S_full / enhancement.S_standard
            if not np.isfinite(ratio_val) or ratio_val <= 0.0:
                continue

            row = {
                "M": MASS,
                "lambda_h": LAMBDA_H,
                "lambda_3": LAMBDA_3,
                "mu": MU,
                "v": float(v),
                "lambda_m": float(lambda_m),
                "r": float(r),
                "gk": float(gk),
                "mphi": float(r * MASS),
                "kappa": float(gk * MASS),
                "alpha": float(alpha),
                "eta": float(alpha / r),
                "sigma_v_tree": float(sigma_ann_v_tree(params)),
                "S_standard": float(enhancement.S_standard),
                "S_full": float(enhancement.S_full),
                "denominator_abs_squared": float(enhancement.denominator),
                "ratio_full_to_standard": float(ratio_val),
                "log10_ratio": float(math.log10(ratio_val)),
            }
            rows.append(row)
            s_standard[i, j] = enhancement.S_standard
            s_full[i, j] = enhancement.S_full
            denominator[i, j] = enhancement.denominator
            ratio[i, j] = ratio_val
            log10_ratio[i, j] = math.log10(ratio_val)

    return rows, s_standard, s_full, denominator, ratio, log10_ratio


def save_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmap(
    path: Path,
    x_values: np.ndarray,
    y_values: np.ndarray,
    z_values: np.ndarray,
    title: str,
    label: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.5), constrained_layout=True)
    x_edges = log_edges(x_values)
    y_edges = log_edges(y_values)
    mesh = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(z_values), shading="auto")

    alpha_grid = (y_values[:, None] ** 2) / (4.0 * math.pi * x_values[None, :])
    ax.contourf(
        x_values,
        y_values,
        alpha_grid,
        levels=[0.3, 1.0, np.nanmax(alpha_grid)],
        colors=[(1.0, 0.8, 0.6, 0.35), (1.0, 0.6, 0.6, 0.35)],
        extend="max",
    )
    ax.contour(
        x_values,
        y_values,
        alpha_grid,
        levels=[0.3, 1.0],
        colors=["orange", "red"],
        linestyles=["--", "-"],
        linewidths=1.0,
    )

    for n, eta_n in ETA_NS:
        curve = np.sqrt(4.0 * math.pi * x_values * eta_n)
        ax.plot(x_values, curve, color="white", linestyle="--", linewidth=1.0, label=f"eta_{n}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("r = mphi/M")
    ax.set_ylabel("gk = kappa/M")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize="x-small", loc="upper left")
    ax.text(0.00015, 2.2, "strong Sommerfeld coupling: alpha > 0.3", color="brown", fontsize=8)
    ax.text(0.00015, 1.4, "excluded region: alpha > 1", color="darkred", fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.colorbar(mesh, ax=ax, label=label)
    fig.savefig(path)
    plt.close(fig)


def summarize_rows(rows: list[dict[str, float]], lambda_m: float, v: float) -> str:
    s_standard = np.array([row["S_standard"] for row in rows])
    s_full = np.array([row["S_full"] for row in rows])
    denominators = np.array([row["denominator_abs_squared"] for row in rows])
    ratios = np.array([row["ratio_full_to_standard"] for row in rows])

    summary = [f"lambda_m={lambda_m:g}, v={v:g}\n"]
    summary.append(f"  S_standard: min={s_standard.min():.6e}, max={s_standard.max():.6e}\n")
    summary.append(f"  S_full: min={s_full.min():.6e}, max={s_full.max():.6e}\n")
    summary.append(
        f"  denominator_abs_squared: min={denominators.min():.6e}, max={denominators.max():.6e}\n"
    )
    summary.append(f"  ratio_full_to_standard: min={ratios.min():.6e}, max={ratios.max():.6e}\n")

    max_standard = max(rows, key=lambda row: row["S_standard"])
    min_ratio = min(rows, key=lambda row: row["ratio_full_to_standard"])
    max_ratio = max(rows, key=lambda row: row["ratio_full_to_standard"])
    min_denominator = min(rows, key=lambda row: row["denominator_abs_squared"])
    max_denominator = max(rows, key=lambda row: row["denominator_abs_squared"])

    summary.append(
        f"  max S_standard point: r={max_standard['r']:.6e}, gk={max_standard['gk']:.6e}, eta={max_standard['eta']:.6e}, S_standard={max_standard['S_standard']:.6e}\n"
    )
    summary.append(
        f"  min ratio point: r={min_ratio['r']:.6e}, gk={min_ratio['gk']:.6e}, eta={min_ratio['eta']:.6e}, ratio={min_ratio['ratio_full_to_standard']:.6e}\n"
    )
    summary.append(
        f"  max ratio point: r={max_ratio['r']:.6e}, gk={max_ratio['gk']:.6e}, eta={max_ratio['eta']:.6e}, ratio={max_ratio['ratio_full_to_standard']:.6e}\n"
    )
    summary.append(
        f"  min denominator point: r={min_denominator['r']:.6e}, gk={min_denominator['gk']:.6e}, denominator={min_denominator['denominator_abs_squared']:.6e}\n"
    )
    summary.append(
        f"  max denominator point: r={max_denominator['r']:.6e}, gk={max_denominator['gk']:.6e}, denominator={max_denominator['denominator_abs_squared']:.6e}\n"
    )
    summary.append("\n")
    return "".join(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=SUMMARY_PATH,
    )
    args = parser.parse_args()

    summary_lines = [
        "Scan of r, gk, lambda_m and velocities\n",
        f"M = {MASS}, lambda_h = {LAMBDA_H}, lambda_3 = {LAMBDA_3}, mu = {MU}\n",
        "Mask applied: alpha < 1.0, lambda_m <= 4*pi, r < 0.1, finite positive outputs only.\n\n",
    ]

    combined = []
    for lambda_m in LAMBDA_M_VALUES:
        if lambda_m > 4.0 * math.pi:
            continue
        for v in V_VALUES:
            print(f"Scanning lambda_m={lambda_m:g}, v={v:g}")
            rows, s_standard, s_full, denominator, ratio, log10_ratio = compute_grid(lambda_m, v)
            if not rows:
                print(f"  no valid points for lambda_m={lambda_m:g}, v={v:g}")
                continue

            csv_path, ratio_path, sstandard_path, denominator_path = build_paths(lambda_m, v)
            save_csv(csv_path, rows)
            plot_heatmap(
                ratio_path,
                R_VALUES,
                GK_VALUES,
                ratio,
                title=f"S_full / S_standard for lambda_m={lambda_m:g}, v={v:g}",
                label="S_full / S_standard",
            )
            plot_heatmap(
                sstandard_path,
                R_VALUES,
                GK_VALUES,
                s_standard,
                title=f"S_standard for lambda_m={lambda_m:g}, v={v:g}",
                label="S_standard",
            )
            plot_heatmap(
                denominator_path,
                R_VALUES,
                GK_VALUES,
                denominator,
                title=f"|1 + u G_MSbar|^2 for lambda_m={lambda_m:g}, v={v:g}",
                label="|1 + u G_MSbar|^2",
            )

            print(f"  wrote {csv_path}")
            print(f"  wrote {ratio_path}")
            print(f"  wrote {sstandard_path}")
            print(f"  wrote {denominator_path}")
            block = summarize_rows(rows, lambda_m, v)
            print(block)
            summary_lines.append(block)
            combined.append((lambda_m, v, rows, s_standard, s_full, denominator, ratio))

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_output.open("w", encoding="utf-8") as handle:
        handle.write("".join(summary_lines))

    print(f"wrote {args.summary_output}")


if __name__ == "__main__":
    main()

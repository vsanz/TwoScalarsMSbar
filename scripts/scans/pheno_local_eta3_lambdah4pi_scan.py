#!/usr/bin/env python3
"""Local high-resolution eta_3 scan for lambda_h=4*pi."""

from __future__ import annotations

import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from pheno_large_lambdah_resonance_band import FIELDNAMES, solve_group

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
FIG_DIR = REPO_ROOT / "figures" / "phenomenology"
OUT_CSV = DATA_DIR / "local_eta3_lambdah4pi_scan.csv"
RATIO_PDF = FIG_DIR / "local_eta3_lambdah4pi_ratio.pdf"
OMEGA_PDF = FIG_DIR / "local_eta3_lambdah4pi_omega_full.pdf"

M = 1000.0
N = 3
LAMBDA_H = 4.0 * math.pi
X_FINAL = 1.0e5
N_X_AVERAGE = 120


def build_candidates() -> list[dict[str, object]]:
    eta_n = math.pi**2 * N**2 / 6.0
    r_values = np.logspace(math.log10(6.0e-3), math.log10(3.0e-2), 10)
    delta_values = np.linspace(-0.1, 0.1, 20)
    candidates: list[dict[str, object]] = []
    for r in r_values:
        for delta in delta_values:
            eta = eta_n * (1.0 + float(delta))
            alpha = eta * float(r)
            if alpha >= 1.0:
                continue
            gk = math.sqrt(4.0 * math.pi * alpha)
            candidates.append(
                {
                    "M": M,
                    "n": N,
                    "r": float(r),
                    "delta": float(delta),
                    "eta_n": float(eta_n),
                    "eta": float(eta),
                    "eta_over_eta_n": float(1.0 + delta),
                    "alpha": float(alpha),
                    "gk": float(gk),
                    "x_final": X_FINAL,
                    "n_x_average": N_X_AVERAGE,
                }
            )
    return candidates


def write_rows(rows: list[dict[str, object]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in FIELDNAMES} for row in rows])


def run_scan(workers: int = 4) -> list[dict[str, object]]:
    candidates = build_candidates()
    print(f"candidate points: {len(candidates)}", flush=True)
    rows: list[dict[str, object]] = []

    def run_with(executor_cls) -> None:
        completed = 0
        with executor_cls(max_workers=workers) as pool:
            futures = [pool.submit(solve_group, candidate, [LAMBDA_H]) for candidate in candidates]
            for future in as_completed(futures):
                rows.extend(future.result())
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    print(f"completed {completed}/{len(candidates)}", flush=True)

    if workers > 1:
        try:
            run_with(ProcessPoolExecutor)
        except PermissionError:
            print("ProcessPool unavailable; falling back to threads.", flush=True)
            run_with(ThreadPoolExecutor)
    else:
        for index, candidate in enumerate(candidates, start=1):
            rows.extend(solve_group(candidate, [LAMBDA_H]))
            if index == 1 or index % 10 == 0:
                print(f"completed {index}/{len(candidates)}", flush=True)
    write_rows(rows)
    return rows


def grid(rows: list[dict[str, object]], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = [row for row in rows if bool(row["success"])]
    r_values = np.unique([float(row["r"]) for row in valid])
    delta_values = np.unique([float(row["delta"]) for row in valid])
    z = np.full((len(delta_values), len(r_values)), np.nan)
    for row in valid:
        i = np.where(delta_values == float(row["delta"]))[0][0]
        j = np.where(r_values == float(row["r"]))[0][0]
        z[i, j] = float(row[key])
    return r_values, delta_values, z


def plot(rows: list[dict[str, object]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r_values, delta_values, ratio = grid(rows, "ratio_full_standard")
    log_ratio = np.where(ratio > 0.0, np.log10(ratio), np.nan)
    finite = log_ratio[np.isfinite(log_ratio)]
    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite)))) if finite.size else 1.0
    fig, ax = plt.subplots(figsize=(6.6, 4.6), constrained_layout=True)
    mesh = ax.pcolormesh(
        r_values,
        delta_values,
        log_ratio,
        shading="auto",
        cmap="coolwarm",
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$\eta/\eta_3-1$")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(RATIO_PDF, bbox_inches="tight")
    plt.close(fig)

    _, _, omega = grid(rows, "omega_h2_full")
    fig, ax = plt.subplots(figsize=(6.6, 4.6), constrained_layout=True)
    mesh = ax.pcolormesh(
        r_values,
        delta_values,
        np.where(omega > 0.0, np.log10(omega), np.nan),
        shading="auto",
        cmap="viridis",
    )
    try:
        ax.contour(r_values, delta_values, omega, levels=[0.12], colors="white", linewidths=1.6)
    except Exception:
        pass
    ax.set_xscale("log")
    ax.set_xlabel(r"$r=m_\phi/M$")
    ax.set_ylabel(r"$\eta/\eta_3-1$")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}h^2)$")
    fig.savefig(OMEGA_PDF, bbox_inches="tight")
    plt.close(fig)


def summarize(rows: list[dict[str, object]]) -> None:
    valid = [
        row
        for row in rows
        if bool(row["success"])
        and float(row["ratio_full_standard"]) > 0.0
        and float(row["omega_h2_full"]) > 0.0
    ]
    failed = len(rows) - len(valid)
    ratios = np.array([float(row["ratio_full_standard"]) for row in valid])
    omega = np.array([float(row["omega_h2_full"]) for row in valid])
    max_row = valid[int(np.nanargmax(ratios))]
    min_row = valid[int(np.nanargmin(ratios))]
    near = [row for row in valid if abs(float(row["omega_h2_full"]) - 0.12) / 0.12 < 0.25]
    print(f"completed valid points: {len(valid)}")
    print(f"failed/nonpositive points: {failed}")
    print(
        "max ratio = "
        f"{np.nanmax(ratios):.8e} at r={float(max_row['r']):.6e}, "
        f"delta={float(max_row['delta']):+.6f}, alpha={float(max_row['alpha']):.6e}, "
        f"gk={float(max_row['gk']):.6e}, omega_full={float(max_row['omega_h2_full']):.8e}"
    )
    print(
        "min ratio = "
        f"{np.nanmin(ratios):.8e} at r={float(min_row['r']):.6e}, "
        f"delta={float(min_row['delta']):+.6f}, alpha={float(min_row['alpha']):.6e}, "
        f"gk={float(min_row['gk']):.6e}, omega_full={float(min_row['omega_h2_full']):.8e}"
    )
    print(f"omega_full range = {np.nanmin(omega):.8e} to {np.nanmax(omega):.8e}")
    print(f"points within 25% of Omega_full h^2=0.12: {len(near)}")
    if near:
        best = min(near, key=lambda row: abs(float(row["omega_h2_full"]) - 0.12))
        print(
            "nearest omega=0.12 point: "
            f"r={float(best['r']):.6e}, delta={float(best['delta']):+.6f}, "
            f"omega_full={float(best['omega_h2_full']):.8e}, "
            f"ratio={float(best['ratio_full_standard']):.8e}"
        )
    print(f"wrote {OUT_CSV}")
    print(f"wrote {RATIO_PDF}")
    print(f"wrote {OMEGA_PDF}")


def main() -> None:
    rows = run_scan(workers=4)
    plot(rows)
    summarize(rows)


if __name__ == "__main__":
    main()

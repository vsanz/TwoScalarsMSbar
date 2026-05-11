#!/usr/bin/env python3
"""Targeted full-Boltzmann relic scan around Sommerfeld resonance bands."""

from __future__ import annotations

import argparse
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from simp.boltzmann import solve_boltzmann_relic
from simp.parameters import ModelParams

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
FIG_DIR = REPO_ROOT / "figures" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
OUT_CSV = DATA_DIR / "relic_resonance_band.csv"
SUMMARY_FILE = DATA_DIR / "relic_resonance_band_summary.txt"
PAPER_SUMMARY_PDF = PAPER_DIR / "relic_resonance_band_summary.pdf"

M = 1000.0
LAMBDA_M = 1.0
LAMBDA_H = 0.1
LAMBDA_3 = 0.0
MU = M

FIELDNAMES = [
    "n",
    "r",
    "delta",
    "eta",
    "eta_n",
    "eta_over_eta_n",
    "M",
    "mphi",
    "kappa",
    "gk",
    "alpha",
    "lambda_h",
    "lambda_m",
    "lambda_3",
    "mu",
    "stable_simple",
    "alpha_lt_03",
    "alpha_lt_1",
    "omega_h2_tree",
    "omega_h2_standard",
    "omega_h2_full",
    "ratio_standard_tree",
    "ratio_full_standard",
    "ratio_full_tree",
    "Yinf_tree",
    "Yinf_standard",
    "Yinf_full",
    "success",
    "failure",
]


def eta_n_value(n: int) -> float:
    return math.pi**2 * n**2 / 6.0


def point_key(row: dict[str, object]) -> tuple[str, str, str, str, str, str]:
    return (
        str(row["n"]),
        f"{float(row['r']):.16e}",
        f"{float(row['delta']):.16e}",
        f"{float(row['eta']):.16e}",
        f"{float(row['lambda_h']):.16e}",
        f"{float(row['lambda_m']):.16e}",
    )


def existing_keys() -> set[tuple[str, str, str, str, str, str]]:
    if not OUT_CSV.exists():
        return set()
    keys: set[tuple[str, str, str, str, str, str]] = set()
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            keys.add(point_key(row))
    return keys


def build_candidates(pilot: bool) -> list[dict[str, float | int]]:
    if pilot:
        n_values = [1, 2, 3]
        r_values = np.logspace(-6, -1, 10)
        delta_values = np.linspace(-0.05, 0.05, 7)
    else:
        n_values = [1, 2, 3, 4, 5]
        r_values = np.logspace(-6, -1, 35)
        delta_values = np.linspace(-0.08, 0.08, 25)

    candidates: list[dict[str, float | int]] = []
    for n in n_values:
        eta_n = eta_n_value(n)
        for r in r_values:
            for delta in delta_values:
                eta = eta_n * (1.0 + float(delta))
                alpha = eta * float(r)
                gk = math.sqrt(4.0 * math.pi * alpha)
                if alpha >= 1.0 or gk > 1.0:
                    continue
                candidates.append(
                    {
                        "n": n,
                        "r": float(r),
                        "delta": float(delta),
                        "eta": float(eta),
                        "eta_n": float(eta_n),
                        "eta_over_eta_n": float(1.0 + delta),
                        "alpha": float(alpha),
                        "gk": float(gk),
                    }
                )
    return candidates


def solve_point(candidate: dict[str, float | int], x_final: float, n_x_average: int) -> dict[str, object]:
    r = float(candidate["r"])
    gk = float(candidate["gk"])
    params = ModelParams(
        M=M,
        mphi=r * M,
        kappa=gk * M,
        lambda_h=LAMBDA_H,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=MU,
    )
    base: dict[str, object] = {
        **candidate,
        "M": M,
        "mphi": params.mphi,
        "kappa": params.kappa,
        "lambda_h": LAMBDA_H,
        "lambda_m": LAMBDA_M,
        "lambda_3": LAMBDA_3,
        "mu": MU,
        "stable_simple": LAMBDA_H > 0.0,
        "alpha_lt_03": float(candidate["alpha"]) < 0.3,
        "alpha_lt_1": float(candidate["alpha"]) < 1.0,
    }

    try:
        results = {}
        for mode in ["tree", "standard", "full"]:
            results[mode] = solve_boltzmann_relic(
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
        omega_tree = float(results["tree"]["omega_h2"])
        omega_standard = float(results["standard"]["omega_h2"])
        omega_full = float(results["full"]["omega_h2"])
        base.update(
            {
                "omega_h2_tree": omega_tree,
                "omega_h2_standard": omega_standard,
                "omega_h2_full": omega_full,
                "ratio_standard_tree": omega_standard / omega_tree,
                "ratio_full_standard": omega_full / omega_standard,
                "ratio_full_tree": omega_full / omega_tree,
                "Yinf_tree": float(results["tree"]["Y_infinity"]),
                "Yinf_standard": float(results["standard"]["Y_infinity"]),
                "Yinf_full": float(results["full"]["Y_infinity"]),
                "success": True,
                "failure": "",
            }
        )
    except Exception as exc:
        for key in [
            "omega_h2_tree",
            "omega_h2_standard",
            "omega_h2_full",
            "ratio_standard_tree",
            "ratio_full_standard",
            "ratio_full_tree",
            "Yinf_tree",
            "Yinf_standard",
            "Yinf_full",
        ]:
            base[key] = math.nan
        base["success"] = False
        base["failure"] = f"{type(exc).__name__}: {exc}"
    return base


def append_rows(rows: list[dict[str, object]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    exists = OUT_CSV.exists()
    with OUT_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDNAMES})


def run_scan(args: argparse.Namespace) -> None:
    x_final = 1.0e4 if args.pilot else 1.0e5
    n_x_average = 50 if args.pilot else 100
    candidates = build_candidates(args.pilot)
    if args.resume:
        done = existing_keys()
        candidates = [candidate for candidate in candidates if point_key({**candidate, "lambda_h": LAMBDA_H, "lambda_m": LAMBDA_M}) not in done]

    print(f"candidate points to run: {len(candidates)}", flush=True)
    if not candidates:
        return

    def submit_with(executor_cls):
        completed = 0
        with executor_cls(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(solve_point, candidate, x_final, n_x_average) for candidate in candidates]
            batch: list[dict[str, object]] = []
            for future in as_completed(futures):
                row = future.result()
                batch.append(row)
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    print(f"completed {completed}/{len(candidates)}", flush=True)
                if len(batch) >= 5:
                    append_rows(batch)
                    batch.clear()
            if batch:
                append_rows(batch)

    if args.workers > 1:
        try:
            submit_with(ProcessPoolExecutor)
        except PermissionError:
            print("ProcessPool unavailable in this environment; falling back to threads.", flush=True)
            submit_with(ThreadPoolExecutor)
    else:
        rows: list[dict[str, object]] = []
        for index, candidate in enumerate(candidates, start=1):
            rows.append(solve_point(candidate, x_final, n_x_average))
            if index == 1 or index % 5 == 0:
                print(f"completed {index}/{len(candidates)}", flush=True)
            if len(rows) >= 5:
                append_rows(rows)
                rows.clear()
        if rows:
            append_rows(rows)


def load_rows() -> list[dict[str, float | bool | str]]:
    if not OUT_CSV.exists():
        return []
    rows: list[dict[str, float | bool | str]] = []
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, float | bool | str] = {}
            for key, value in raw.items():
                if key in {"success", "stable_simple", "alpha_lt_03", "alpha_lt_1"}:
                    row[key] = value == "True"
                elif key == "failure":
                    row[key] = value
                else:
                    row[key] = float(value) if value != "" else math.nan
            rows.append(row)
    return rows


def grid_for_n(rows: list[dict[str, float | bool | str]], n: int, z_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [row for row in rows if int(float(row["n"])) == n]
    r_values = np.unique([float(row["r"]) for row in selected])
    delta_values = np.unique([float(row["delta"]) for row in selected])
    z = np.full((len(delta_values), len(r_values)), np.nan)
    for row in selected:
        i = np.where(delta_values == float(row["delta"]))[0][0]
        j = np.where(r_values == float(row["r"]))[0][0]
        z[i, j] = float(row[z_key])
    return r_values, delta_values, z


def plot_heatmaps(rows: list[dict[str, float | bool | str]]) -> None:
    if not rows:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    n_values = sorted({int(float(row["n"])) for row in rows})

    for n in n_values:
        r_values, delta_values, ratio = grid_for_n(rows, n, "ratio_full_standard")
        log_ratio = np.log10(ratio)
        finite = log_ratio[np.isfinite(log_ratio)]
        vmax = max(abs(float(finite.min())), abs(float(finite.max()))) if finite.size else 1.0
        fig, ax = plt.subplots(figsize=(6.2, 4.3), constrained_layout=True)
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
        ax.set_ylabel(r"$\eta/\eta_n-1$")
        fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
        out = FIG_DIR / f"relic_band_ratio_n{n}.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)

        _, _, omega = grid_for_n(rows, n, "omega_h2_full")
        log_omega = np.log10(omega)
        fig, ax = plt.subplots(figsize=(6.2, 4.3), constrained_layout=True)
        mesh = ax.pcolormesh(r_values, delta_values, log_omega, shading="auto", cmap="viridis")
        try:
            ax.contour(r_values, delta_values, omega, levels=[0.12], colors="white", linewidths=1.5)
        except Exception:
            pass
        ax.set_xscale("log")
        ax.set_xlabel(r"$r=m_\phi/M$")
        ax.set_ylabel(r"$\eta/\eta_n-1$")
        fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}h^2)$")
        out = FIG_DIR / f"relic_band_omega_full_n{n}.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(n_values), figsize=(3.0 * len(n_values), 3.0), constrained_layout=True, sharey=True)
    if len(n_values) == 1:
        axes = [axes]
    image = None
    all_log_ratios = []
    for n in n_values:
        _, _, ratio = grid_for_n(rows, n, "ratio_full_standard")
        all_log_ratios.extend(np.log10(ratio[np.isfinite(ratio) & (ratio > 0.0)]))
    vmax = max(abs(float(np.nanmin(all_log_ratios))), abs(float(np.nanmax(all_log_ratios)))) if all_log_ratios else 1.0
    for ax, n in zip(axes, n_values):
        r_values, delta_values, ratio = grid_for_n(rows, n, "ratio_full_standard")
        image = ax.pcolormesh(
            r_values,
            delta_values,
            np.log10(ratio),
            shading="auto",
            cmap="coolwarm",
            norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
        )
        ax.set_xscale("log")
        ax.set_title(rf"$n={n}$")
        ax.set_xlabel(r"$r$")
    axes[0].set_ylabel(r"$\eta/\eta_n-1$")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes)
        cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(PAPER_SUMMARY_PDF, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows: list[dict[str, float | bool | str]]) -> str:
    completed = [row for row in rows if bool(row["success"])]
    failed = [row for row in rows if not bool(row["success"])]
    lines = [
        "Relic resonance-band scan summary\n",
        "=================================\n\n",
        f"completed points: {len(completed)}\n",
        f"failed points: {len(failed)}\n",
    ]
    if completed:
        ratios = np.array([float(row["ratio_full_standard"]) for row in completed])
        omega = np.array([float(row["omega_h2_full"]) for row in completed])
        max_ratio_row = completed[int(np.nanargmax(ratios))]
        min_ratio_row = completed[int(np.nanargmin(ratios))]
        max_omega_row = completed[int(np.nanargmax(omega))]
        min_omega_row = completed[int(np.nanargmin(omega))]
        lines.extend(
            [
                f"max ratio_full_standard: {np.nanmax(ratios):.8e} at n={int(max_ratio_row['n'])}, r={float(max_ratio_row['r']):.3e}, delta={float(max_ratio_row['delta']):+.4f}\n",
                f"min ratio_full_standard: {np.nanmin(ratios):.8e} at n={int(min_ratio_row['n'])}, r={float(min_ratio_row['r']):.3e}, delta={float(min_ratio_row['delta']):+.4f}\n",
                f"max omega_full: {np.nanmax(omega):.8e} at n={int(max_omega_row['n'])}, r={float(max_omega_row['r']):.3e}, delta={float(max_omega_row['delta']):+.4f}\n",
                f"min omega_full: {np.nanmin(omega):.8e} at n={int(min_omega_row['n'])}, r={float(min_omega_row['r']):.3e}, delta={float(min_omega_row['delta']):+.4f}\n",
                f"fraction Omega_full > Omega_standard: {float(np.mean(ratios > 1.0)):.6f}\n",
                f"fraction Omega_full < Omega_standard: {float(np.mean(ratios < 1.0)):.6f}\n",
            ]
        )
        for n in sorted({int(float(row["n"])) for row in completed}):
            omega_n = np.array([float(row["omega_h2_full"]) for row in completed if int(float(row["n"])) == n])
            crossed = bool(np.nanmin(omega_n) <= 0.12 <= np.nanmax(omega_n)) if omega_n.size else False
            lines.append(f"Omega_full h^2=0.12 crossed for n={n}: {crossed}\n")
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(lines)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run_scan(args)
    rows = load_rows()
    plot_heatmaps(rows)
    summary = write_summary(rows)
    print(summary)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {SUMMARY_FILE}")
    print(f"wrote {PAPER_SUMMARY_PDF}")


if __name__ == "__main__":
    main()

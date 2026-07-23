#!/usr/bin/env python3
"""Relic rescue scan comparing standard and contact-resummed abundances."""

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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.special import kn

from simp.boltzmann import solve_boltzmann_relic
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa
from simp.tree_level import sigma_ann_v_tree

DATA_DIR = REPO_ROOT / "data" / "phenomenology"
FIG_DIR = REPO_ROOT / "figures" / "phenomenology"
PAPER_DIR = REPO_ROOT / "figures" / "paper"
OUT_CSV = DATA_DIR / "relic_rescue_scan.csv"
SUMMARY_FILE = DATA_DIR / "relic_rescue_scan_summary.txt"
CONVERGENCE_FILE = DATA_DIR / "relic_rescue_convergence.txt"
PAPER_SUMMARY_PDF = PAPER_DIR / "relic_rescue_summary.pdf"
FIG5_COMBINED_PDF = PAPER_DIR / "fig5_combined.pdf"

LAMBDA_3 = 0.0
OMEGA_LOW = 0.09
OMEGA_OBS = 0.12
OMEGA_HIGH = 0.15
MPL = 1.2209e19
S0 = 2891.2
RHO_CRIT_OVER_H2 = 1.05375e-5
GCHI = 1.0
Y_MAX = 8.0
N_Y_NODES = 36
RHO_LABEL = r"$\rho=m_\phi/M$"
RHO_SHORT_LABEL = r"$\rho$"
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"

FIELDNAMES = [
    "M",
    "mphi",
    "r",
    "gk",
    "alpha",
    "eta",
    "n",
    "eta_n",
    "eta_over_eta_n",
    "delta",
    "lambda_h",
    "lambda_m",
    "lambda_3",
    "omega_standard",
    "omega_full",
    "ratio_full_standard",
    "log10_ratio_full_standard",
    "standard_status",
    "full_status",
    "rescue_class",
    "Yinf_standard",
    "Yinf_full",
    "alpha_lt_03",
    "alpha_lt_1",
    "gk_lt_1",
    "x_final",
    "n_x_average",
    "success",
    "failure",
]


def eta_n_value(n: int) -> float:
    return math.pi**2 * n**2 / 6.0


def lambda_label(value: float) -> str:
    if math.isclose(value, 4.0 * math.pi):
        return "4pi"
    return f"{value:g}".replace("-", "m").replace(".", "p")


def status(omega: float) -> str:
    if not math.isfinite(omega) or omega <= 0.0:
        return "invalid"
    if omega < OMEGA_LOW:
        return "underabundant"
    if omega > OMEGA_HIGH:
        return "overabundant"
    return "viable"


def classify(omega_standard: float, omega_full: float) -> tuple[str, str, str]:
    standard_status = status(omega_standard)
    full_status = status(omega_full)
    standard_viable = standard_status == "viable"
    full_viable = full_status == "viable"
    if standard_viable and full_viable:
        rescue = "both_viable"
    elif omega_standard < OMEGA_LOW and full_viable:
        rescue = "full_rescues_underabundant_standard"
    elif omega_standard > OMEGA_HIGH and full_viable:
        rescue = "full_rescues_overabundant_standard"
    elif standard_viable and omega_full < OMEGA_LOW:
        rescue = "standard_viable_full_underabundant"
    elif standard_viable and omega_full > OMEGA_HIGH:
        rescue = "standard_viable_full_overabundant"
    else:
        rescue = "neither_viable"
    return standard_status, full_status, rescue


def scan_definition(pilot: bool):
    if pilot:
        return (
            [1000.0, 3000.0],
            [1.0, 4.0 * math.pi],
            [0.3, 1.0],
            [3],
            np.logspace(-5, -1.5, 18),
            np.linspace(-0.08, 0.08, 17),
            1.0e4,
            60,
        )
    return (
        [1000.0, 3000.0, 10000.0],
        [1.0, 3.0, 4.0 * math.pi],
        [0.1, 0.3, 1.0],
        [2, 3, 4],
        np.logspace(-5, -1.5, 45),
        np.linspace(-0.10, 0.10, 41),
        1.0e5,
        100,
    )


def group_key(row: dict[str, object]) -> tuple[str, ...]:
    return (
        f"{float(row['M']):.16e}",
        f"{float(row['lambda_h']):.16e}",
        f"{float(row['lambda_m']):.16e}",
        str(int(float(row["n"]))),
        f"{float(row['r']):.16e}",
        f"{float(row['delta']):.16e}",
        f"{float(row['x_final']):.16e}",
        str(int(float(row["n_x_average"]))),
    )


def existing_keys() -> set[tuple[str, ...]]:
    if not OUT_CSV.exists():
        return set()
    keys = set()
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            keys.add(group_key(row))
    return keys


def build_groups(pilot: bool) -> list[dict[str, object]]:
    M_values, lambda_h_values, lambda_m_values, n_values, r_values, delta_values, x_final, n_x_average = scan_definition(pilot)
    groups = []
    for M in M_values:
        for lambda_m in lambda_m_values:
            for n in n_values:
                eta_n = eta_n_value(n)
                for r in r_values:
                    for delta in delta_values:
                        eta = eta_n * (1.0 + float(delta))
                        alpha = eta * float(r)
                        if alpha >= 1.0:
                            continue
                        gk = math.sqrt(4.0 * math.pi * alpha)
                        groups.append(
                            {
                                "M": float(M),
                                "lambda_m": float(lambda_m),
                                "n": int(n),
                                "r": float(r),
                                "delta": float(delta),
                                "eta_n": float(eta_n),
                                "eta": float(eta),
                                "eta_over_eta_n": float(1.0 + delta),
                                "alpha": float(alpha),
                                "gk": float(gk),
                                "x_final": float(x_final),
                                "n_x_average": int(n_x_average),
                                "_lambda_h_values": list(lambda_h_values),
                            }
                        )
    return groups


def entropy_density(T: float) -> float:
    return 2.0 * math.pi**2 / 45.0 * 90.0 * T**3


def hubble_rate(T: float) -> float:
    return math.sqrt(4.0 * math.pi**3 * 90.0 / 45.0) * T**2 / MPL


def equilibrium_yield(x: float) -> float:
    return 45.0 / (4.0 * math.pi**4) * GCHI / 90.0 * x**2 * kn(2, x)


def solve_from_grid(params: ModelParams, x_grid: np.ndarray, sigma_grid: np.ndarray) -> tuple[float, float]:
    log_x = np.log(x_grid)
    interp = PchipInterpolator(log_x, np.log(sigma_grid), extrapolate=True)

    def rhs(logx: float, Y: np.ndarray) -> list[float]:
        x = float(np.exp(logx))
        T = params.M / x
        sigma = float(np.exp(interp(logx)))
        return [-entropy_density(T) * sigma / hubble_rate(T) * (Y[0] ** 2 - equilibrium_yield(x) ** 2)]

    sol = solve_ivp(
        rhs,
        (log_x[0], log_x[-1]),
        [equilibrium_yield(float(x_grid[0]))],
        t_eval=log_x,
        method="Radau",
        rtol=1.0e-6,
        atol=1.0e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    yinf = max(float(sol.y[0, -1]), 0.0)
    return float(params.M * S0 * yinf / RHO_CRIT_OVER_H2), yinf


def solve_group(group: dict[str, object]) -> list[dict[str, object]]:
    M = float(group["M"])
    r = float(group["r"])
    gk = float(group["gk"])
    lambda_m = float(group["lambda_m"])
    lambda_h_values = list(group["_lambda_h_values"])
    x_grid = np.logspace(0.0, math.log10(float(group["x_final"])), int(group["n_x_average"]))
    yn, yw = np.polynomial.legendre.leggauss(N_Y_NODES)
    y_nodes = 0.5 * Y_MAX * (yn + 1.0)
    y_weights = 0.5 * Y_MAX * yw

    base = ModelParams(M=M, mphi=r * M, kappa=gk * M, lambda_h=0.0, lambda_m=lambda_m, lambda_3=LAMBDA_3, mu=M)
    tree_rate = sigma_ann_v_tree(base)
    params_by_lh = [
        ModelParams(M=M, mphi=r * M, kappa=gk * M, lambda_h=lh, lambda_m=lambda_m, lambda_3=LAMBDA_3, mu=M)
        for lh in lambda_h_values
    ]
    u_values = np.array([contact_coupling_u_msbar(params) for params in params_by_lh], dtype=complex)
    standard_grid = []
    full_grids = {lh: [] for lh in lambda_h_values}

    for x in x_grid:
        inv_sqrt_x = 1.0 / math.sqrt(float(x))
        standard_integral = 0.0
        full_integral = np.zeros(len(lambda_h_values), dtype=float)
        for y, weight in zip(y_nodes, y_weights):
            v = float(y * inv_sqrt_x)
            if v <= 0.0:
                continue
            solution = solve_sommerfeld_yukawa(base, v)
            G = G_MSbar_zero_E(base, v, solution=solution)
            kernel = float(weight * y**2 * np.exp(-y**2))
            standard_integral += kernel * tree_rate * solution.S
            full_integral += kernel * tree_rate * solution.S / (np.abs(1.0 + u_values * G) ** 2)
        norm = 4.0 / math.sqrt(math.pi)
        standard_grid.append(norm * standard_integral)
        for lh, value in zip(lambda_h_values, norm * full_integral):
            full_grids[lh].append(float(value))

    rows = []
    try:
        omega_standard, yinf_standard = solve_from_grid(base, x_grid, np.array(standard_grid, dtype=float))
    except Exception as exc:
        omega_standard = yinf_standard = math.nan
        standard_failure = f"{type(exc).__name__}: {exc}"
    else:
        standard_failure = ""

    for params, lambda_h in zip(params_by_lh, lambda_h_values):
        row = {
            "M": M,
            "mphi": r * M,
            "r": r,
            "gk": gk,
            "alpha": float(group["alpha"]),
            "eta": float(group["eta"]),
            "n": int(group["n"]),
            "eta_n": float(group["eta_n"]),
            "eta_over_eta_n": float(group["eta_over_eta_n"]),
            "delta": float(group["delta"]),
            "lambda_h": float(lambda_h),
            "lambda_m": lambda_m,
            "lambda_3": LAMBDA_3,
            "alpha_lt_03": float(group["alpha"]) < 0.3,
            "alpha_lt_1": float(group["alpha"]) < 1.0,
            "gk_lt_1": gk < 1.0,
            "x_final": float(group["x_final"]),
            "n_x_average": int(group["n_x_average"]),
        }
        try:
            if not math.isfinite(omega_standard) or omega_standard <= 0.0:
                raise RuntimeError(standard_failure or "standard abundance invalid")
            omega_full, yinf_full = solve_from_grid(params, x_grid, np.array(full_grids[lambda_h], dtype=float))
            ratio = omega_full / omega_standard if omega_full > 0.0 else math.nan
            standard_status, full_status, rescue_class = classify(omega_standard, omega_full)
            row.update(
                {
                    "omega_standard": omega_standard,
                    "omega_full": omega_full,
                    "ratio_full_standard": ratio,
                    "log10_ratio_full_standard": math.log10(ratio) if ratio > 0.0 else math.nan,
                    "standard_status": standard_status,
                    "full_status": full_status,
                    "rescue_class": rescue_class,
                    "Yinf_standard": yinf_standard,
                    "Yinf_full": yinf_full,
                    "success": True,
                    "failure": "",
                }
            )
        except Exception as exc:
            for key in ["omega_standard", "omega_full", "ratio_full_standard", "log10_ratio_full_standard", "Yinf_standard", "Yinf_full"]:
                row[key] = math.nan
            row["standard_status"] = "invalid"
            row["full_status"] = "invalid"
            row["rescue_class"] = "neither_viable"
            row["success"] = False
            row["failure"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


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
    groups = build_groups(args.pilot)
    if args.resume and OUT_CSV.exists():
        done = existing_keys()
        remaining = []
        for group in groups:
            needed = []
            for lh in group["_lambda_h_values"]:
                key = group_key({**group, "lambda_h": lh})
                if key not in done:
                    needed.append(lh)
            if needed:
                new = dict(group)
                new["_lambda_h_values"] = needed
                remaining.append(new)
        groups = remaining
    rows_total = sum(len(group["_lambda_h_values"]) for group in groups)
    print(f"candidate physical groups to run: {len(groups)} ({rows_total} lambda_h rows)", flush=True)
    if not groups:
        return

    def run_with(executor_cls):
        completed = 0
        batch = []
        with executor_cls(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(solve_group, group) for group in groups]
            for future in as_completed(futures):
                batch.extend(future.result())
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    print(f"completed {completed}/{len(groups)} groups", flush=True)
                if len(batch) >= 8:
                    append_rows(batch)
                    batch.clear()
            if batch:
                append_rows(batch)

    if args.workers > 1:
        try:
            run_with(ProcessPoolExecutor)
        except PermissionError:
            print("ProcessPool unavailable; falling back to threads.", flush=True)
            run_with(ThreadPoolExecutor)
    else:
        batch = []
        for i, group in enumerate(groups, start=1):
            batch.extend(solve_group(group))
            if i == 1 or i % 5 == 0:
                print(f"completed {i}/{len(groups)} groups", flush=True)
            if len(batch) >= 8:
                append_rows(batch)
                batch.clear()
        if batch:
            append_rows(batch)


def existing_keys() -> set[tuple[str, ...]]:
    if not OUT_CSV.exists():
        return set()
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        return {group_key(row) for row in csv.DictReader(handle)}


def load_rows() -> list[dict[str, float | bool | str]]:
    if not OUT_CSV.exists():
        return []
    rows = []
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key in {"alpha_lt_03", "alpha_lt_1", "gk_lt_1", "success"}:
                    row[key] = value == "True"
                elif key in {"standard_status", "full_status", "rescue_class", "failure"}:
                    row[key] = value
                else:
                    row[key] = float(value) if value != "" else math.nan
            rows.append(row)
    return rows


def current_rows(rows: list[dict[str, float | bool | str]], pilot: bool) -> list[dict[str, float | bool | str]]:
    *_, x_final, n_x_average = scan_definition(pilot)
    return [
        row
        for row in rows
        if math.isclose(float(row["x_final"]), x_final)
        and int(float(row["n_x_average"])) == n_x_average
    ]


def grid(rows, M, lh, lm, n, key):
    selected = [
        row
        for row in rows
        if math.isclose(float(row["M"]), M)
        and math.isclose(float(row["lambda_h"]), lh)
        and math.isclose(float(row["lambda_m"]), lm)
        and int(float(row["n"])) == n
        and bool(row["success"])
    ]
    r_values = np.unique([float(row["r"]) for row in selected])
    delta_values = np.unique([float(row["delta"]) for row in selected])
    z = np.full((len(delta_values), len(r_values)), np.nan)
    for row in selected:
        i = np.where(delta_values == float(row["delta"]))[0][0]
        j = np.where(r_values == float(row["r"]))[0][0]
        value = row[key]
        if isinstance(value, str):
            value = CLASS_TO_INT[value]
        z[i, j] = float(value)
    return r_values, delta_values, z


CLASS_TO_INT = {
    "both_viable": 0,
    "full_rescues_underabundant_standard": 1,
    "full_rescues_overabundant_standard": 2,
    "standard_viable_full_underabundant": 3,
    "standard_viable_full_overabundant": 4,
    "neither_viable": 5,
}


def slice_name(M, lh, lm, n) -> str:
    return f"M{M:g}_lh{lambda_label(lh)}_lm{lambda_label(lm)}_n{n}"


def plot_slice(rows, M, lh, lm, n) -> None:
    r_values, delta_values, log_ratio = grid(rows, M, lh, lm, n, "log10_ratio_full_standard")
    if r_values.size == 0:
        return
    _, _, omega_full = grid(rows, M, lh, lm, n, "omega_full")
    _, _, omega_standard = grid(rows, M, lh, lm, n, "omega_standard")
    finite = log_ratio[np.isfinite(log_ratio)]
    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite)))) if finite.size else 1.0
    fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
    mesh = ax.pcolormesh(r_values, delta_values, log_ratio, shading="auto", cmap="coolwarm", norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax))
    try:
        ax.contour(r_values, delta_values, omega_full, levels=[OMEGA_LOW, OMEGA_HIGH], colors="black", linewidths=0.7, alpha=0.7)
        ax.contour(r_values, delta_values, omega_full, levels=[OMEGA_OBS], colors="black", linewidths=1.8)
    except Exception:
        pass
    try:
        ax.contour(r_values, delta_values, omega_standard, levels=[OMEGA_OBS], colors="0.45", linestyles="--", linewidths=1.8)
    except Exception:
        pass
    ax.set_xscale("log")
    ax.set_xlabel(RHO_LABEL)
    ax.set_ylabel(r"$\eta/\eta_n-1$")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    path = FIG_DIR / f"rescue_contours_{slice_name(M, lh, lm, n)}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    _, _, classes = grid(rows, M, lh, lm, n, "rescue_class")
    cmap = ListedColormap(["#0072B2", "#009E73", "#56B4E9", "#D55E00", "#CC79A7", "0.85"])
    fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
    mesh = ax.pcolormesh(r_values, delta_values, classes, shading="auto", cmap=cmap, vmin=-0.5, vmax=5.5)
    ax.set_xscale("log")
    ax.set_xlabel(RHO_LABEL)
    ax.set_ylabel(r"$\eta/\eta_n-1$")
    cbar = fig.colorbar(mesh, ax=ax, ticks=list(CLASS_TO_INT.values()))
    cbar.ax.set_yticklabels(list(CLASS_TO_INT.keys()), fontsize=7)
    path = FIG_DIR / f"rescue_classes_{slice_name(M, lh, lm, n)}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows) -> str:
    valid = [row for row in rows if bool(row["success"]) and float(row["omega_full"]) > 0.0 and float(row["omega_standard"]) > 0.0]
    lines = ["Relic rescue scan summary\n", "=========================\n\n"]
    combos = sorted({(float(r["M"]), float(r["lambda_h"]), float(r["lambda_m"]), int(float(r["n"]))) for r in rows})
    for M, lh, lm, n in combos:
        subset = [r for r in valid if math.isclose(float(r["M"]), M) and math.isclose(float(r["lambda_h"]), lh) and math.isclose(float(r["lambda_m"]), lm) and int(float(r["n"])) == n]
        if not subset:
            continue
        ratios = np.array([float(r["ratio_full_standard"]) for r in subset])
        max_row = subset[int(np.nanargmax(ratios))]
        min_row = subset[int(np.nanargmin(ratios))]
        full_close = min(subset, key=lambda r: abs(float(r["omega_full"]) - OMEGA_OBS))
        standard_close = min(subset, key=lambda r: abs(float(r["omega_standard"]) - OMEGA_OBS))
        lines.extend(
            [
                f"M={M:g}, lambda_h={lh:.8e}, lambda_m={lm:g}, n={n}\n",
                f"  valid points: {len(subset)}\n",
                f"  standard_viable points: {sum(r['standard_status'] == 'viable' for r in subset)}\n",
                f"  full_viable points: {sum(r['full_status'] == 'viable' for r in subset)}\n",
                f"  full_rescues_underabundant_standard points: {sum(r['rescue_class'] == 'full_rescues_underabundant_standard' for r in subset)}\n",
                f"  full_rescues_overabundant_standard points: {sum(r['rescue_class'] == 'full_rescues_overabundant_standard' for r in subset)}\n",
                f"  max ratio: {np.nanmax(ratios):.8e} at r={float(max_row['r']):.3e}, delta={float(max_row['delta']):+.4f}\n",
                f"  min ratio: {np.nanmin(ratios):.8e} at r={float(min_row['r']):.3e}, delta={float(min_row['delta']):+.4f}\n",
                f"  closest full to 0.12: omega={float(full_close['omega_full']):.8e}, r={float(full_close['r']):.3e}, delta={float(full_close['delta']):+.4f}, class={full_close['rescue_class']}\n",
                f"  closest standard to 0.12: omega={float(standard_close['omega_standard']):.8e}, r={float(standard_close['r']):.3e}, delta={float(standard_close['delta']):+.4f}, class={standard_close['rescue_class']}\n",
            ]
        )
    text = "".join(lines)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def convergence_candidates(rows, max_points: int = 3):
    rescue_rows = [
        row
        for row in rows
        if bool(row["success"])
        and str(row["rescue_class"]).startswith("full_rescues_")
        and math.isfinite(float(row["omega_full"]))
    ]
    if not rescue_rows:
        rescue_rows = [
            row
            for row in rows
            if bool(row["success"]) and math.isfinite(float(row["omega_full"]))
        ]
    ranked = sorted(
        rescue_rows,
        key=lambda row: (
            abs(float(row["omega_full"]) - OMEGA_OBS),
            -abs(math.log10(float(row["ratio_full_standard"]))) if float(row["ratio_full_standard"]) > 0.0 else 0.0,
        ),
    )
    selected = []
    keys = set()
    for row in ranked:
        key = (
            round(float(row["M"]), 10),
            round(float(row["lambda_h"]), 10),
            round(float(row["lambda_m"]), 10),
            int(float(row["n"])),
            round(float(row["r"]), 16),
            round(float(row["delta"]), 16),
        )
        if key in keys:
            continue
        selected.append(row)
        keys.add(key)
        if len(selected) >= max_points:
            break
    return selected


def write_convergence(rows) -> None:
    selected = convergence_candidates(rows)
    lines = ["Relic rescue convergence diagnostics\n", "====================================\n\n"]
    if not selected:
        lines.append("No successful rows available for convergence diagnostics.\n")
        CONVERGENCE_FILE.write_text("".join(lines), encoding="utf-8")
        return

    for row in selected:
        params = ModelParams(
            M=float(row["M"]),
            mphi=float(row["mphi"]),
            kappa=float(row["gk"]) * float(row["M"]),
            lambda_h=float(row["lambda_h"]),
            lambda_m=float(row["lambda_m"]),
            lambda_3=LAMBDA_3,
            mu=float(row["M"]),
        )
        n_x_average = int(float(row["n_x_average"]))
        lines.extend(
            [
                f"M={float(row['M']):g}, lambda_h={float(row['lambda_h']):.8e}, "
                f"lambda_m={float(row['lambda_m']):g}, n={int(float(row['n']))}, "
                f"r={float(row['r']):.8e}, delta={float(row['delta']):+.6f}, "
                f"class={row['rescue_class']}\n",
            ]
        )
        values = {}
        for x_final in [1.0e4, 1.0e5, 1.0e6]:
            values[x_final] = {}
            for mode in ["standard", "full"]:
                try:
                    result = solve_boltzmann_relic(
                        params,
                        mode=mode,
                        x_initial=1.0,
                        x_final=x_final,
                        n_x_average=n_x_average,
                    )
                    omega = float(result["omega_h2"])
                    values[x_final][mode] = omega
                    lines.append(f"  {mode:8s} x_final={x_final:.0e}: omega={omega:.8e}\n")
                except Exception as exc:
                    values[x_final][mode] = math.nan
                    lines.append(f"  {mode:8s} x_final={x_final:.0e}: FAILED {type(exc).__name__}: {exc}\n")
        for mode in ["standard", "full"]:
            o5 = values[1.0e5][mode]
            o6 = values[1.0e6][mode]
            rel = abs(o6 - o5) / abs(o6) if math.isfinite(o5) and math.isfinite(o6) and o6 != 0.0 else math.nan
            lines.append(f"  {mode:8s} relative change 1e5 -> 1e6: {rel:.8e}\n")
        lines.append("\n")
    CONVERGENCE_FILE.write_text("".join(lines), encoding="utf-8")


def plot_summary_panel(ax, rows, row):
    M, lh, lm, n = float(row["M"]), float(row["lambda_h"]), float(row["lambda_m"]), int(float(row["n"]))
    r_values, delta_values, log_ratio = grid(rows, M, lh, lm, n, "log10_ratio_full_standard")
    _, _, omega_full = grid(rows, M, lh, lm, n, "omega_full")
    _, _, omega_standard = grid(rows, M, lh, lm, n, "omega_standard")
    finite = log_ratio[np.isfinite(log_ratio)]
    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite)))) if finite.size else 1.0
    mesh = ax.pcolormesh(
        r_values,
        delta_values,
        log_ratio,
        shading="auto",
        cmap="coolwarm",
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
    )
    try:
        ax.contour(r_values, delta_values, omega_full, levels=[OMEGA_OBS], colors="black", linewidths=1.8)
        ax.contour(r_values, delta_values, omega_standard, levels=[OMEGA_OBS], colors="0.45", linestyles="--", linewidths=1.6)
    except Exception:
        pass
    ax.set_xscale("log")
    ax.set_title(rf"$M={M/1000:g}\,$TeV, $\lambda_h={lambda_label(lh)}$, $\lambda_m={lm:g}$")
    ax.set_xlabel(RHO_SHORT_LABEL)
    return mesh


def save_summary_panel_exports(rows, chosen) -> list[Path]:
    paths: list[Path] = []
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(chosen):
        letter = PANEL_LETTERS[index]
        path = PAPER_DIR / f"fig5_panel_{letter}.pdf"
        fig, ax = plt.subplots(figsize=(4.8, 3.8), constrained_layout=True)
        mesh = plot_summary_panel(ax, rows, row)
        ax.set_ylabel(r"$\eta/\eta_n-1$")
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_all(rows, pilot: bool) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    M_values, lambda_h_values, lambda_m_values, n_values, *_ = scan_definition(pilot)
    for M in M_values:
        for lh in lambda_h_values:
            for lm in lambda_m_values:
                for n in n_values:
                    plot_slice(rows, M, lh, lm, n)

    # Pick up to three representative panels by rescue class preference.
    valid = [row for row in rows if bool(row["success"])]
    targets = [
        "full_rescues_underabundant_standard",
        "full_rescues_overabundant_standard",
        "both_viable",
    ]
    chosen = []
    for target in targets:
        candidates = [row for row in valid if row["rescue_class"] == target]
        if candidates:
            chosen.append(min(candidates, key=lambda r: abs(float(r["omega_full"]) - OMEGA_OBS)))
    if not chosen:
        chosen = sorted(valid, key=lambda r: abs(float(r["omega_full"]) - OMEGA_OBS))[:3]
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.0 * len(chosen), 3.4), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, row in zip(axes, chosen):
        mesh = plot_summary_panel(ax, rows, row)
    axes[0].set_ylabel(r"$\eta/\eta_n-1$")
    cbar = fig.colorbar(mesh, ax=axes)
    cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(PAPER_SUMMARY_PDF, bbox_inches="tight")
    fig.savefig(FIG5_COMBINED_PDF, bbox_inches="tight")
    plt.close(fig)
    return save_summary_panel_exports(rows, chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-convergence", action="store_true")
    args = parser.parse_args()

    run_scan(args)
    rows = current_rows(load_rows(), args.pilot)
    panel_paths = plot_all(rows, args.pilot)
    summary = write_summary(rows)
    if not args.skip_convergence:
        write_convergence(rows)
    print(summary)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {SUMMARY_FILE}")
    if not args.skip_convergence:
        print(f"wrote {CONVERGENCE_FILE}")
    print(f"wrote {PAPER_SUMMARY_PDF}")
    print(f"wrote {FIG5_COMBINED_PDF}")
    for path in panel_paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

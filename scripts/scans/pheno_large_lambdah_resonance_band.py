#!/usr/bin/env python3
"""Targeted resonance-band relic scan for sizeable positive lambda_h."""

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

OUT_CSV = DATA_DIR / "relic_large_lambdah_resonance_band.csv"
SUMMARY_FILE = DATA_DIR / "relic_large_lambdah_resonance_band_summary.txt"
CONVERGENCE_FILE = DATA_DIR / "relic_large_lambdah_convergence.txt"
SUMMARY_PDF = PAPER_DIR / "large_lambdah_resonance_summary.pdf"
CONTOURS_PDF = PAPER_DIR / "large_lambdah_relic_contours.pdf"

M_DEFAULT = 1000.0
LAMBDA_M = 1.0
LAMBDA_3 = 0.0
MU_DEFAULT = M_DEFAULT
MPL = 1.2209e19
S0 = 2891.2
RHO_CRIT_OVER_H2 = 1.05375e-5
GCHI = 1.0
Y_MAX = 8.0
N_Y_NODES = 40

FIELDNAMES = [
    "M",
    "mphi",
    "r",
    "lambda_h",
    "lambda_m",
    "lambda_3",
    "n",
    "eta_n",
    "eta",
    "eta_over_eta_n",
    "delta",
    "alpha",
    "gk",
    "kappa",
    "omega_h2_standard",
    "omega_h2_full",
    "omega_h2_tree",
    "ratio_full_standard",
    "Yinf_standard",
    "Yinf_full",
    "Re_u",
    "Im_u",
    "abs_u",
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


def lambda_h_label(lambda_h: float) -> str:
    if math.isclose(lambda_h, 4.0 * math.pi):
        return "4pi"
    return f"{lambda_h:g}".replace("-", "m").replace(".", "p")


def point_key(row: dict[str, object]) -> tuple[str, ...]:
    return (
        f"{float(row['M']):.16e}",
        f"{float(row['lambda_h']):.16e}",
        str(int(float(row["n"]))),
        f"{float(row['r']):.16e}",
        f"{float(row['delta']):.16e}",
        f"{float(row['x_final']):.16e}",
        str(int(float(row["n_x_average"]))),
    )


def existing_keys() -> set[tuple[str, ...]]:
    if not OUT_CSV.exists():
        return set()
    keys: set[tuple[str, ...]] = set()
    with OUT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            keys.add(point_key(row))
    return keys


def scan_definition(pilot: bool) -> tuple[list[float], list[int], np.ndarray, np.ndarray, float, int]:
    if pilot:
        return (
            [1.0, 4.0 * math.pi],
            [3],
            np.logspace(-4, -1.5, 12),
            np.linspace(-0.06, 0.06, 9),
            1.0e4,
            60,
        )
    return (
        [1.0, 3.0, 4.0 * math.pi],
        [2, 3, 4],
        np.logspace(-5, -1.5, 36),
        np.linspace(-0.08, 0.08, 33),
        1.0e5,
        100,
    )


def build_candidates(pilot: bool) -> list[dict[str, object]]:
    lambda_h_values, n_values, r_values, delta_values, x_final, n_x_average = scan_definition(pilot)
    candidates: list[dict[str, object]] = []
    for lambda_h in lambda_h_values:
        for n in n_values:
            eta_n = eta_n_value(n)
            for r in r_values:
                for delta in delta_values:
                    eta = eta_n * (1.0 + float(delta))
                    alpha = eta * float(r)
                    if alpha >= 1.0:
                        continue
                    gk = math.sqrt(4.0 * math.pi * alpha)
                    candidates.append(
                        {
                            "M": M_DEFAULT,
                            "lambda_h": float(lambda_h),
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
                        }
                    )
    return candidates


def solve_point(candidate: dict[str, object]) -> dict[str, object]:
    M = float(candidate["M"])
    r = float(candidate["r"])
    gk = float(candidate["gk"])
    lambda_h = float(candidate["lambda_h"])
    params = ModelParams(
        M=M,
        mphi=r * M,
        kappa=gk * M,
        lambda_h=lambda_h,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=M,
    )
    row: dict[str, object] = {
        **candidate,
        "mphi": params.mphi,
        "lambda_m": LAMBDA_M,
        "lambda_3": LAMBDA_3,
        "kappa": params.kappa,
        "alpha_lt_03": float(candidate["alpha"]) < 0.3,
        "alpha_lt_1": float(candidate["alpha"]) < 1.0,
        "gk_lt_1": gk < 1.0,
    }
    u = contact_coupling_u_msbar(params)
    row["Re_u"] = float(u.real)
    row["Im_u"] = float(u.imag)
    row["abs_u"] = float(abs(u))

    try:
        results = {}
        for mode in ["standard", "full"]:
            results[mode] = solve_boltzmann_relic(
                params,
                mode=mode,
                x_initial=1.0,
                x_final=float(candidate["x_final"]),
                n_x_average=int(candidate["n_x_average"]),
                gstar=90.0,
                gstar_s=90.0,
                rtol=1.0e-6,
                atol=1.0e-12,
                y_max=8.0,
                epsrel=1.0e-3,
                limit=50,
            )
        omega_standard = float(results["standard"]["omega_h2"])
        omega_full = float(results["full"]["omega_h2"])
        row.update(
            {
                "omega_h2_standard": omega_standard,
                "omega_h2_full": omega_full,
                "omega_h2_tree": math.nan,
                "ratio_full_standard": omega_full / omega_standard,
                "Yinf_standard": float(results["standard"]["Y_infinity"]),
                "Yinf_full": float(results["full"]["Y_infinity"]),
                "success": True,
                "failure": "",
            }
        )
    except Exception as exc:
        for key in [
            "omega_h2_standard",
            "omega_h2_full",
            "omega_h2_tree",
            "ratio_full_standard",
            "Yinf_standard",
            "Yinf_full",
        ]:
            row[key] = math.nan
        row["success"] = False
        row["failure"] = f"{type(exc).__name__}: {exc}"
    return row


def entropy_density(T: float) -> float:
    return 2.0 * math.pi**2 / 45.0 * 90.0 * T**3


def hubble_rate(T: float) -> float:
    return math.sqrt(4.0 * math.pi**3 * 90.0 / 45.0) * T**2 / MPL


def equilibrium_yield(x: float) -> float:
    return 45.0 / (4.0 * math.pi**4) * GCHI / 90.0 * x**2 * kn(2, x)


def solve_from_thermal_grid(params: ModelParams, x_grid: np.ndarray, sigma_grid: np.ndarray) -> tuple[float, float]:
    log_x = np.log(x_grid)
    interp = PchipInterpolator(log_x, np.log(sigma_grid), extrapolate=True)

    def rhs(logx: float, Y: np.ndarray) -> list[float]:
        x = float(np.exp(logx))
        T = params.M / x
        sigma_v = float(np.exp(interp(logx)))
        return [-entropy_density(T) * sigma_v / hubble_rate(T) * (Y[0] ** 2 - equilibrium_yield(x) ** 2)]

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


def solve_group(candidate_group: dict[str, object], lambda_h_values: list[float]) -> list[dict[str, object]]:
    M = float(candidate_group["M"])
    r = float(candidate_group["r"])
    gk = float(candidate_group["gk"])
    x_final = float(candidate_group["x_final"])
    n_x_average = int(candidate_group["n_x_average"])
    x_grid = np.logspace(0.0, np.log10(x_final), n_x_average)
    y_nodes_raw, y_weights_raw = np.polynomial.legendre.leggauss(N_Y_NODES)
    y_nodes = 0.5 * Y_MAX * (y_nodes_raw + 1.0)
    y_weights = 0.5 * Y_MAX * y_weights_raw

    base_params = ModelParams(
        M=M,
        mphi=r * M,
        kappa=gk * M,
        lambda_h=0.0,
        lambda_m=LAMBDA_M,
        lambda_3=LAMBDA_3,
        mu=M,
    )
    tree_rate = sigma_ann_v_tree(base_params)
    params_by_lambda = [
        ModelParams(M=M, mphi=r * M, kappa=gk * M, lambda_h=lh, lambda_m=LAMBDA_M, lambda_3=LAMBDA_3, mu=M)
        for lh in lambda_h_values
    ]
    u_values = np.array([contact_coupling_u_msbar(params) for params in params_by_lambda], dtype=complex)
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
            solution = solve_sommerfeld_yukawa(base_params, v)
            G = G_MSbar_zero_E(base_params, v, solution=solution)
            kernel = float(weight * y**2 * np.exp(-y**2))
            standard_integral += kernel * tree_rate * solution.S
            full_integral += kernel * tree_rate * solution.S / (np.abs(1.0 + u_values * G) ** 2)
        norm = 4.0 / math.sqrt(math.pi)
        standard_grid.append(norm * standard_integral)
        for lh, value in zip(lambda_h_values, norm * full_integral):
            full_grids[lh].append(float(value))

    rows: list[dict[str, object]] = []
    try:
        omega_standard, yinf_standard = solve_from_thermal_grid(base_params, x_grid, np.array(standard_grid, dtype=float))
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        for params, lambda_h in zip(params_by_lambda, lambda_h_values):
            row = {
                **candidate_group,
                "lambda_h": float(lambda_h),
                "mphi": params.mphi,
                "lambda_m": LAMBDA_M,
                "lambda_3": LAMBDA_3,
                "kappa": params.kappa,
                "alpha_lt_03": float(candidate_group["alpha"]) < 0.3,
                "alpha_lt_1": float(candidate_group["alpha"]) < 1.0,
                "gk_lt_1": gk < 1.0,
                "omega_h2_standard": math.nan,
                "omega_h2_full": math.nan,
                "omega_h2_tree": math.nan,
                "ratio_full_standard": math.nan,
                "Yinf_standard": math.nan,
                "Yinf_full": math.nan,
                "success": False,
                "failure": failure,
            }
            u = contact_coupling_u_msbar(params)
            row["Re_u"] = float(u.real)
            row["Im_u"] = float(u.imag)
            row["abs_u"] = float(abs(u))
            rows.append(row)
        return rows
    for params, lambda_h in zip(params_by_lambda, lambda_h_values):
        row = {
            **candidate_group,
            "lambda_h": float(lambda_h),
            "mphi": params.mphi,
            "lambda_m": LAMBDA_M,
            "lambda_3": LAMBDA_3,
            "kappa": params.kappa,
            "alpha_lt_03": float(candidate_group["alpha"]) < 0.3,
            "alpha_lt_1": float(candidate_group["alpha"]) < 1.0,
            "gk_lt_1": gk < 1.0,
        }
        u = contact_coupling_u_msbar(params)
        row["Re_u"] = float(u.real)
        row["Im_u"] = float(u.imag)
        row["abs_u"] = float(abs(u))
        try:
            omega_full, yinf_full = solve_from_thermal_grid(params, x_grid, np.array(full_grids[lambda_h], dtype=float))
            row.update(
                {
                    "omega_h2_standard": omega_standard,
                    "omega_h2_full": omega_full,
                    "omega_h2_tree": math.nan,
                    "ratio_full_standard": omega_full / omega_standard,
                    "Yinf_standard": yinf_standard,
                    "Yinf_full": yinf_full,
                    "success": True,
                    "failure": "",
                }
            )
        except Exception as exc:
            for key in ["omega_h2_standard", "omega_h2_full", "omega_h2_tree", "ratio_full_standard", "Yinf_standard", "Yinf_full"]:
                row[key] = math.nan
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
    candidates = build_candidates(args.pilot)
    lambda_h_values, *_ = scan_definition(args.pilot)
    grouped: dict[tuple[float, int, float, float], dict[str, object]] = {}
    for candidate in candidates:
        key = (
            float(candidate["r"]),
            int(candidate["n"]),
            float(candidate["delta"]),
            float(candidate["x_final"]),
        )
        group = dict(candidate)
        group.pop("lambda_h", None)
        grouped[key] = group
    group_candidates = list(grouped.values())
    if args.resume:
        done = existing_keys()
        remaining_groups = []
        for group in group_candidates:
            needed = []
            for lambda_h in lambda_h_values:
                key = point_key({**group, "lambda_h": lambda_h})
                if key not in done:
                    needed.append(lambda_h)
            if needed:
                group = dict(group)
                group["_lambda_h_values"] = needed
                remaining_groups.append(group)
        group_candidates = remaining_groups
    else:
        for group in group_candidates:
            group["_lambda_h_values"] = lambda_h_values

    n_rows = sum(len(group["_lambda_h_values"]) for group in group_candidates)
    print(f"candidate physical groups to run: {len(group_candidates)} ({n_rows} lambda_h rows)", flush=True)
    if not group_candidates:
        return

    def run_executor(executor_cls) -> None:
        completed = 0
        batch: list[dict[str, object]] = []
        with executor_cls(max_workers=max(1, args.workers)) as pool:
            futures = [
                pool.submit(solve_group, {key: value for key, value in group.items() if key != "_lambda_h_values"}, list(group["_lambda_h_values"]))
                for group in group_candidates
            ]
            for future in as_completed(futures):
                batch.extend(future.result())
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    print(f"completed {completed}/{len(group_candidates)} groups", flush=True)
                if len(batch) >= 5:
                    append_rows(batch)
                    batch.clear()
            if batch:
                append_rows(batch)

    if args.workers > 1:
        try:
            run_executor(ProcessPoolExecutor)
        except PermissionError:
            print("ProcessPool unavailable; falling back to threads.", flush=True)
            run_executor(ThreadPoolExecutor)
    else:
        rows = []
        for index, group in enumerate(group_candidates, start=1):
            rows.extend(solve_group({key: value for key, value in group.items() if key != "_lambda_h_values"}, list(group["_lambda_h_values"])))
            if index == 1 or index % 5 == 0:
                print(f"completed {index}/{len(group_candidates)} groups", flush=True)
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
                if key in {"success", "alpha_lt_03", "alpha_lt_1", "gk_lt_1"}:
                    row[key] = value == "True"
                elif key == "failure":
                    row[key] = value
                else:
                    row[key] = float(value) if value != "" else math.nan
            rows.append(row)
    return rows


def rows_for_current_mode(rows: list[dict[str, float | bool | str]], pilot: bool) -> list[dict[str, float | bool | str]]:
    _, _, _, _, x_final, n_x_average = scan_definition(pilot)
    return [
        row
        for row in rows
        if math.isclose(float(row["x_final"]), x_final)
        and int(float(row["n_x_average"])) == n_x_average
    ]


def grid(rows: list[dict[str, float | bool | str]], lambda_h: float, n: int, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = [
        row
        for row in rows
        if math.isclose(float(row["lambda_h"]), lambda_h)
        and int(float(row["n"])) == n
        and bool(row["success"])
    ]
    r_values = np.unique([float(row["r"]) for row in selected])
    delta_values = np.unique([float(row["delta"]) for row in selected])
    z = np.full((len(delta_values), len(r_values)), np.nan)
    for row in selected:
        i = np.where(delta_values == float(row["delta"]))[0][0]
        j = np.where(r_values == float(row["r"]))[0][0]
        z[i, j] = float(row[key])
    return r_values, delta_values, z


def plot(rows: list[dict[str, float | bool | str]], pilot: bool) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    lambda_h_values, n_values, *_ = scan_definition(pilot)

    all_logs: list[float] = []
    for lambda_h in lambda_h_values:
        for n in n_values:
            _, _, ratio = grid(rows, lambda_h, n, "ratio_full_standard")
            values = np.log10(ratio[np.isfinite(ratio) & (ratio > 0.0)])
            all_logs.extend(values.tolist())
    vmax = max(abs(float(np.nanmin(all_logs))), abs(float(np.nanmax(all_logs)))) if all_logs else 1.0

    for lambda_h in lambda_h_values:
        for n in n_values:
            r_values, delta_values, ratio = grid(rows, lambda_h, n, "ratio_full_standard")
            if r_values.size == 0:
                continue
            fig, ax = plt.subplots(figsize=(6.2, 4.3), constrained_layout=True)
            mesh = ax.pcolormesh(
                r_values,
                delta_values,
                np.where(ratio > 0.0, np.log10(ratio), np.nan),
                shading="auto",
                cmap="coolwarm",
                norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
            )
            ax.set_xscale("log")
            ax.set_xlabel(r"$r=m_\phi/M$")
            ax.set_ylabel(r"$\eta/\eta_n-1$")
            fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
            path = FIG_DIR / f"large_lambdah_ratio_lh{lambda_h_label(lambda_h)}_n{n}.pdf"
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)

            r_values, delta_values, omega = grid(rows, lambda_h, n, "omega_h2_full")
            fig, ax = plt.subplots(figsize=(6.2, 4.3), constrained_layout=True)
            mesh = ax.pcolormesh(r_values, delta_values, np.where(omega > 0.0, np.log10(omega), np.nan), shading="auto", cmap="viridis")
            try:
                ax.contour(r_values, delta_values, omega, levels=[0.12], colors="white", linewidths=1.5)
            except Exception:
                pass
            ax.set_xscale("log")
            ax.set_xlabel(r"$r=m_\phi/M$")
            ax.set_ylabel(r"$\eta/\eta_n-1$")
            fig.colorbar(mesh, ax=ax, label=r"$\log_{10}(\Omega_{\rm full}h^2)$")
            path = FIG_DIR / f"large_lambdah_omega_full_lh{lambda_h_label(lambda_h)}_n{n}.pdf"
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)

    fig, axes = plt.subplots(
        len(lambda_h_values),
        len(n_values),
        figsize=(3.1 * len(n_values), 2.6 * len(lambda_h_values)),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(len(lambda_h_values), len(n_values))
    image = None
    for i, lambda_h in enumerate(lambda_h_values):
        for j, n in enumerate(n_values):
            ax = axes[i, j]
            r_values, delta_values, ratio = grid(rows, lambda_h, n, "ratio_full_standard")
            if r_values.size == 0:
                continue
            image = ax.pcolormesh(
                r_values,
                delta_values,
                np.where(ratio > 0.0, np.log10(ratio), np.nan),
                shading="auto",
                cmap="coolwarm",
                norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
            )
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(rf"$n={n}$")
            if j == 0:
                ax.set_ylabel(rf"$\lambda_h={lambda_h_label(lambda_h)}$" + "\n" + r"$\eta/\eta_n-1$")
            if i == len(lambda_h_values) - 1:
                ax.set_xlabel(r"$r$")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes)
        cbar.set_label(r"$\log_{10}(\Omega_{\rm full}/\Omega_{\rm standard})$")
    fig.savefig(SUMMARY_PDF, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(lambda_h_values), figsize=(3.6 * len(lambda_h_values), 3.2), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, lambda_h in zip(axes, lambda_h_values):
        for n in n_values:
            r_values, delta_values, omega = grid(rows, lambda_h, n, "omega_h2_full")
            if r_values.size == 0:
                continue
            try:
                contour = ax.contour(r_values, delta_values, omega, levels=[0.12], linewidths=1.8)
                contour.collections[0].set_label(rf"$n={n}$")
            except Exception:
                pass
        ax.set_xscale("log")
        ax.set_title(rf"$\lambda_h={lambda_h_label(lambda_h)}$")
        ax.set_xlabel(r"$r$")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\eta/\eta_n-1$")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(CONTOURS_PDF, bbox_inches="tight")
    plt.close(fig)


def crossing_exists(rows: list[dict[str, float | bool | str]], lambda_h: float, mask_key: str | None = None) -> bool:
    selected = [
        row
        for row in rows
        if math.isclose(float(row["lambda_h"]), lambda_h)
        and bool(row["success"])
        and (mask_key is None or bool(row[mask_key]))
    ]
    if not selected:
        return False
    omega = np.array([float(row["omega_h2_full"]) for row in selected])
    return bool(np.nanmin(omega) <= 0.12 <= np.nanmax(omega))


def write_summary(rows: list[dict[str, float | bool | str]], pilot: bool) -> str:
    completed = [
        row
        for row in rows
        if bool(row["success"])
        and float(row["omega_h2_full"]) > 0.0
        and float(row["omega_h2_standard"]) > 0.0
        and float(row["ratio_full_standard"]) > 0.0
    ]
    failed = [row for row in rows if row not in completed]
    lambda_h_values, *_ = scan_definition(pilot)
    lines = [
        "Large-lambda_h resonance-band relic scan summary\n",
        "===============================================\n\n",
        f"completed points: {len(completed)}\n",
        f"failed points: {len(failed)}\n",
    ]
    if completed:
        ratios = np.array([float(row["ratio_full_standard"]) for row in completed])
        max_row = completed[int(np.nanargmax(ratios))]
        min_row = completed[int(np.nanargmin(ratios))]
        lines.extend(
            [
                f"maximum Omega_full/Omega_standard: {np.nanmax(ratios):.8e} at lambda_h={float(max_row['lambda_h']):.8e}, n={int(float(max_row['n']))}, r={float(max_row['r']):.3e}, delta={float(max_row['delta']):+.4f}\n",
                f"minimum Omega_full/Omega_standard: {np.nanmin(ratios):.8e} at lambda_h={float(min_row['lambda_h']):.8e}, n={int(float(min_row['n']))}, r={float(min_row['r']):.3e}, delta={float(min_row['delta']):+.4f}\n\n",
            ]
        )
        for lambda_h in lambda_h_values:
            subset = [row for row in completed if math.isclose(float(row["lambda_h"]), lambda_h)]
            if not subset:
                continue
            subset_ratios = np.array([float(row["ratio_full_standard"]) for row in subset])
            lines.extend(
                [
                    f"lambda_h = {lambda_h:.8e}\n",
                    f"  max ratio: {np.nanmax(subset_ratios):.8e}\n",
                    f"  min ratio: {np.nanmin(subset_ratios):.8e}\n",
                    f"  Omega_full h^2=0.12 crossed: {crossing_exists(completed, lambda_h)}\n",
                    f"  crossing with alpha<1: {crossing_exists(completed, lambda_h, 'alpha_lt_1')}\n",
                    f"  crossing with alpha<0.3: {crossing_exists(completed, lambda_h, 'alpha_lt_03')}\n",
                    f"  crossing with gk<1: {crossing_exists(completed, lambda_h, 'gk_lt_1')}\n",
                ]
            )
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(lines)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def run_convergence(rows: list[dict[str, float | bool | str]]) -> str:
    completed = [row for row in rows if bool(row["success"])]
    top = sorted(completed, key=lambda row: float(row["ratio_full_standard"]), reverse=True)[:5]
    lines = ["Large-lambda_h resonance-band convergence\n", "=========================================\n\n"]
    for row in top:
        params_base = {
            "M": float(row["M"]),
            "r": float(row["r"]),
            "gk": float(row["gk"]),
            "lambda_h": float(row["lambda_h"]),
        }
        lines.append(
            f"lambda_h={params_base['lambda_h']:.8e}, n={int(float(row['n']))}, r={params_base['r']:.8e}, delta={float(row['delta']):+.6f}\n"
        )
        ratios = {}
        for x_final in [1.0e4, 1.0e5, 1.0e6]:
            params = ModelParams(
                M=params_base["M"],
                mphi=params_base["r"] * params_base["M"],
                kappa=params_base["gk"] * params_base["M"],
                lambda_h=params_base["lambda_h"],
                lambda_m=LAMBDA_M,
                lambda_3=LAMBDA_3,
                mu=params_base["M"],
            )
            standard = solve_boltzmann_relic(params, mode="standard", x_final=x_final, n_x_average=80, epsrel=1.0e-3, limit=50)
            full = solve_boltzmann_relic(params, mode="full", x_final=x_final, n_x_average=80, epsrel=1.0e-3, limit=50)
            ratio = float(full["omega_h2"]) / float(standard["omega_h2"])
            ratios[x_final] = ratio
            lines.append(
                f"  x_final={x_final:.0e}: omega_standard={float(standard['omega_h2']):.8e}, omega_full={float(full['omega_h2']):.8e}, ratio={ratio:.8e}\n"
            )
        rel_change = abs(ratios[1.0e6] - ratios[1.0e5]) / abs(ratios[1.0e6]) if ratios[1.0e6] != 0.0 else math.nan
        lines.append(f"  rel_change_ratio_1e5_to_1e6={rel_change:.8e}\n\n")
    text = "".join(lines)
    with CONVERGENCE_FILE.open("w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-convergence", action="store_true")
    args = parser.parse_args()

    run_scan(args)
    rows = rows_for_current_mode(load_rows(), args.pilot)
    plot(rows, args.pilot)
    summary = write_summary(rows, args.pilot)
    print(summary)
    if not args.skip_convergence:
        convergence = run_convergence(rows)
        print(convergence)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {SUMMARY_FILE}")
    print(f"wrote {CONVERGENCE_FILE}")
    print(f"wrote {SUMMARY_PDF}")
    print(f"wrote {CONTOURS_PDF}")


if __name__ == "__main__":
    main()

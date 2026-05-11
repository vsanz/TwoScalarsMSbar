#!/usr/bin/env python3
"""Solve relic density at the eta_3 resonance point and compare tree/standard/full."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simp.boltzmann import solve_boltzmann_relic
from simp.parameters import ModelParams


def build_eta3_params() -> ModelParams:
    M = 1000.0
    mphi = 10.0
    lambda_h = 0.1
    lambda_m = 1.0
    lambda_3 = 0.0
    mu = M

    eta = 9.0 * np.pi**2 / 6.0
    alpha = eta * mphi / M
    kappa = M * np.sqrt(4.0 * np.pi * alpha)

    return ModelParams(
        M=M,
        mphi=mphi,
        kappa=kappa,
        lambda_h=lambda_h,
        lambda_m=lambda_m,
        lambda_3=lambda_3,
        mu=mu,
    )


def save_csv(filename: Path, x: np.ndarray, results: dict[str, dict[str, np.ndarray]]):
    columns = ["x", "Yeq"]
    for label in results:
        columns.append(f"Y_{label}")
        columns.append(f"sigma_v_{label}")

    with filename.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, xi in enumerate(x):
            row = [xi, results["tree"]["Yeq"][i]]
            for label in results:
                row.append(results[label]["Y"][i])
                row.append(results[label]["sigma_v_thermal"][i])
            writer.writerow(row)


def save_summary(filename: Path, results: dict[str, dict[str, float]], freeze_out_x: dict[str, float]):
    with filename.open("w") as handle:
        handle.write("Boltzmann eta_3 point summary\n")
        handle.write("===========================\n\n")
        for mode in ("tree", "standard", "full"):
            handle.write(f"omega_h2_{mode}: {results[mode]['omega_h2']:.6e}\n")
            handle.write(f"Y_infinity_{mode}: {results[mode]['Y_infinity']:.6e}\n")
        handle.write("\n")
        handle.write(
            f"omega_h2_standard / omega_h2_tree: {results['standard']['omega_h2'] / results['tree']['omega_h2']:.6e}\n"
        )
        handle.write(
            f"omega_h2_full / omega_h2_standard: {results['full']['omega_h2'] / results['standard']['omega_h2']:.6e}\n"
        )
        handle.write("\n")
        for mode in ("tree", "standard", "full"):
            handle.write(f"freeze-out x_{mode}: {freeze_out_x[mode]:.6e}\n")


def save_convergence(filename: Path, convergence: dict[str, list[tuple[float, float]]]):
    with filename.open("w") as handle:
        handle.write("Boltzmann convergence for eta_3 point\n")
        handle.write("===================================\n\n")
        for mode, points in convergence.items():
            handle.write(f"Mode: {mode}\n")
            for x_final, omega in points:
                handle.write(f"  x_final = {x_final:.0e}: omega_h2 = {omega:.6e}\n")
            previous = points[-2][1]
            latest = points[-1][1]
            rel_change = abs(latest - previous) / abs(latest) if latest != 0.0 else np.inf
            handle.write(f"  relative change from 1e5 to 1e6: {rel_change:.6e}\n")
            handle.write(f"  converged at 1% level: {rel_change < 1.0e-2}\n")
            handle.write("\n")


def main() -> None:
    params = build_eta3_params()
    modes = ["tree", "standard", "full"]
    x_initial = 1.0
    x_final = 1e5
    n_x_average = 160
    n_x_average_convergence = 48

    data_dir = REPO_ROOT / "data" / "physics"
    fig_dir = REPO_ROOT / "figures" / "physics"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, np.ndarray | float]] = {}
    summary: dict[str, dict[str, float]] = {}
    freeze_out_x: dict[str, float] = {}

    for mode in modes:
        print(f"Solving mode={mode}, x_final={x_final:.0e}", flush=True)
        solution = solve_boltzmann_relic(
            params,
            mode=mode,
            x_initial=x_initial,
            x_final=x_final,
            n_x_average=n_x_average,
            gstar=90.0,
            gstar_s=90.0,
            rtol=1e-6,
            atol=1e-12,
            y_max=8.0,
            epsrel=1e-3,
            limit=50,
        )
        results[mode] = solution
        summary[mode] = {
            "omega_h2": float(solution["omega_h2"]),
            "Y_infinity": float(solution["Y_infinity"]),
        }
        ratio = np.divide(
            solution["Y"],
            solution["Yeq"],
            out=np.full_like(solution["Y"], np.inf, dtype=float),
            where=solution["Yeq"] > 0.0,
        )
        above_two = np.where(ratio > 2.0)[0]
        freeze_out_x[mode] = float(solution["x"][above_two[0]]) if above_two.size else float(solution["x"][-1])

    save_csv(data_dir / "boltzmann_eta3_point.csv", results["tree"]["x"], results)
    save_summary(data_dir / "boltzmann_eta3_point_summary.txt", summary, freeze_out_x)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in modes:
        ax.loglog(results[mode]["x"], results[mode]["Y"], label=f"Y_{mode}")
    ax.loglog(results["tree"]["x"], results["tree"]["Yeq"], "k--", label="Yeq")
    ax.set_xlabel(r"$x = M/T$")
    ax.set_ylabel(r"$Y$")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.savefig(fig_dir / "boltzmann_eta3_Y.pdf", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in modes:
        ax.loglog(results[mode]["x"], results[mode]["sigma_v_thermal"], label=f"<sigma v>_{mode}")
    ax.set_xlabel(r"$x = M/T$")
    ax.set_ylabel(r"$\langle \sigma v_{\mathrm{rel}} \rangle$ [GeV$^{-2}$]")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.savefig(fig_dir / "boltzmann_eta3_thermal_average.pdf", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(
        results["tree"]["x"],
        results["standard"]["sigma_v_thermal"] / results["tree"]["sigma_v_thermal"],
        label=r"standard/tree",
    )
    ax.semilogx(
        results["tree"]["x"],
        results["full"]["sigma_v_thermal"] / results["standard"]["sigma_v_thermal"],
        label=r"full/standard",
    )
    ax.set_xlabel(r"$x = M/T$")
    ax.set_ylabel(r"Ratios of thermal averages")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.savefig(fig_dir / "boltzmann_eta3_thermal_average_ratios.pdf", dpi=200)
    plt.close(fig)

    convergence: dict[str, list[tuple[float, float]]] = {}
    for mode in modes:
        points: list[tuple[float, float]] = []
        for x_final_check in [1e3, 1e4, 1e5, 1e6]:
            if x_final_check == x_final:
                points.append((x_final_check, summary[mode]["omega_h2"]))
                continue
            print(f"Convergence solve mode={mode}, x_final={x_final_check:.0e}", flush=True)
            sol = solve_boltzmann_relic(
                params,
                mode=mode,
                x_initial=x_initial,
                x_final=x_final_check,
                n_x_average=n_x_average_convergence,
                gstar=90.0,
                gstar_s=90.0,
                rtol=1e-6,
                atol=1e-12,
                y_max=8.0,
                epsrel=1e-3,
                limit=50,
            )
            points.append((x_final_check, float(sol["omega_h2"])))
        convergence[mode] = points

    save_convergence(data_dir / "boltzmann_eta3_convergence.txt", convergence)

    print("Boltzmann eta_3 point summary")
    for mode in modes:
        print(f"omega_h2_{mode}: {summary[mode]['omega_h2']:.6e}")
        print(f"Y_infinity_{mode}: {summary[mode]['Y_infinity']:.6e}")
        print(f"freeze-out x_{mode}: {freeze_out_x[mode]:.6e}")
    print(f"omega_h2_standard / omega_h2_tree: {summary['standard']['omega_h2'] / summary['tree']['omega_h2']:.6e}")
    print(f"omega_h2_full / omega_h2_standard: {summary['full']['omega_h2'] / summary['standard']['omega_h2']:.6e}")
    for mode, points in convergence.items():
        rel_change = abs(points[-1][1] - points[-2][1]) / abs(points[-1][1]) if points[-1][1] != 0.0 else np.inf
        print(f"convergence_{mode}_rel_change_1e5_to_1e6: {rel_change:.6e}")
    print(f"Summary written to {data_dir / 'boltzmann_eta3_point_summary.txt'}")
    print(f"Data written to {data_dir / 'boltzmann_eta3_point.csv'}")
    print(f"Convergence written to {data_dir / 'boltzmann_eta3_convergence.txt'}")


if __name__ == "__main__":
    main()

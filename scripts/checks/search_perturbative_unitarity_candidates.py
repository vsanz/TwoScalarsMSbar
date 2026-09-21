#!/usr/bin/env python3
"""Find scalar-model benchmarks with a naive, but not resummed, unitarity excess."""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from simp.contact_elastic import annihilation_unitarity_bound_identical
from simp.parameters import ModelParams
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa


OUTPUT_DIR = REPO_ROOT / "outputs" / "pheno_1d_scan"
CSV_PATH = OUTPUT_DIR / "unitarity_perturbative_candidate_search.csv"
SUMMARY_PATH = OUTPUT_DIR / "unitarity_perturbative_candidate_search.txt"

MASS = 1000.0
MEDIATOR_MASSES = (5.0, 10.0)
VELOCITIES = (1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5)
LAMBDA_VALUES = (0.3, 1.0, 3.0, 6.0, 10.0, 4.0 * math.pi)
MAX_COUPLING_RATIO = 3.0
ALPHA_OFFSETS = np.linspace(-0.035, 0.035, 121)
SOLVER_KWARGS = {"x_max": 30.0, "rtol": 1.0e-9, "atol": 1.0e-11}
TIGHT_SOLVER_KWARGS = {"x_min": 1.0e-10, "x_max": 50.0, "rtol": 1.0e-10, "atol": 1.0e-12}


def alpha_hulthen_third(mphi: float) -> float:
    return (mphi / MASS) * math.pi**2 * 9.0 / 6.0


def long_range_values(params: ModelParams, velocity: float, kwargs: dict[str, float]) -> tuple[float, complex]:
    solution = solve_sommerfeld_yukawa(params, velocity, **kwargs)
    return solution.S, G_MSbar_zero_E(params, velocity, solution=solution)


def ratios(params: ModelParams, standard: float, green: complex, velocity: float) -> tuple[float, float, complex]:
    u_value = contact_coupling_u_msbar(params)
    sigma_tree = -4.0 * u_value.imag
    sigma_unit = params.vrel_from_v(velocity) * annihilation_unitarity_bound_identical(params, velocity)
    r_naive = sigma_tree * standard / sigma_unit
    r_full = r_naive / abs(1.0 + u_value * green) ** 2
    return r_naive, r_full, u_value


def main() -> None:
    rows: list[dict[str, float | str]] = []
    candidates: list[dict[str, float | str]] = []
    for mphi in MEDIATOR_MASSES:
        alpha_center = alpha_hulthen_third(mphi)
        for alpha in alpha_center * (1.0 + ALPHA_OFFSETS):
            kappa = MASS * math.sqrt(4.0 * math.pi * float(alpha))
            # The Yukawa solution and Green function do not depend on scalar quartics.
            base = ModelParams(M=MASS, mphi=mphi, kappa=kappa, lambda_h=0.0, lambda_m=0.0, lambda_3=0.0, mu=MASS)
            long_range = {v: long_range_values(base, v, SOLVER_KWARGS) for v in VELOCITIES}
            for lambda_h in LAMBDA_VALUES:
                for lambda_m in LAMBDA_VALUES:
                    if max(lambda_h, lambda_m) / min(lambda_h, lambda_m) > MAX_COUPLING_RATIO:
                        continue
                    params = ModelParams(M=MASS, mphi=mphi, kappa=kappa, lambda_h=lambda_h, lambda_m=lambda_m, lambda_3=0.0, mu=MASS)
                    r_values: dict[float, tuple[float, float]] = {}
                    u_value = 0.0j
                    for velocity, (standard, green) in long_range.items():
                        r_naive, r_full, u_value = ratios(params, standard, green, velocity)
                        r_values[velocity] = (r_naive, r_full)
                    valid_crossings = [
                        velocity
                        for velocity, (r_naive, r_full) in r_values.items()
                        if r_naive > 1.02 and r_full < 0.98
                    ]
                    max_naive = max(value[0] for value in r_values.values())
                    max_full = max(value[1] for value in r_values.values())
                    row: dict[str, float | str] = {
                        "M_GeV": MASS,
                        "mphi_GeV": mphi,
                        "alpha": float(alpha),
                        "eta": float(alpha / (mphi / MASS)),
                        "kappa_GeV": kappa,
                        "lambda_h": lambda_h,
                        "lambda_m": lambda_m,
                        "coupling_ratio": max(lambda_h, lambda_m) / min(lambda_h, lambda_m),
                        "uhat_re": MASS**2 * u_value.real,
                        "uhat_im": MASS**2 * (-u_value.imag),
                        "max_R_naive": max_naive,
                        "max_R_full": max_full,
                        "crossing_velocity": max(valid_crossings) if valid_crossings else math.nan,
                        "candidate": "yes" if valid_crossings else "no",
                    }
                    for velocity, (r_naive, r_full) in r_values.items():
                        suffix = f"{velocity:.0e}".replace("-", "m")
                        row[f"R_naive_v{suffix}"] = r_naive
                        row[f"R_full_v{suffix}"] = r_full
                    rows.append(row)
                    if valid_crossings:
                        candidates.append(row)

    candidates.sort(key=lambda row: (float(row["coupling_ratio"]), -float(row["max_R_naive"])))
    fields = list(rows[0])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "Perturbative scalar-model unitarity-candidate search\n",
        "====================================================\n\n",
        "Requirements: lambda_h, lambda_m in [0.3, 4 pi], both positive; coupling ratio <= 3; ",
        "R_naive > 1.02 and R_full < 0.98 at a sampled velocity in [1e-5, 1e-3].\n",
        f"Scanned points: {len(rows)}\n",
        f"Candidates: {len(candidates)}\n\n",
    ]
    for index, row in enumerate(candidates[:20], start=1):
        lines.append(
            f"{index}. M={float(row['M_GeV']):.0f} GeV, mphi={float(row['mphi_GeV']):g} GeV, "
            f"alpha={float(row['alpha']):.10f}, kappa={float(row['kappa_GeV']):.6f} GeV, "
            f"lambda_h={float(row['lambda_h']):g}, lambda_m={float(row['lambda_m']):g}, "
            f"R_naive,max={float(row['max_R_naive']):.6f}, R_full,max={float(row['max_R_full']):.6f}, "
            f"crossing v={float(row['crossing_velocity']):.1e}\n"
        )
    if candidates:
        chosen = candidates[0]
        params = ModelParams(
            M=MASS,
            mphi=float(chosen["mphi_GeV"]),
            kappa=float(chosen["kappa_GeV"]),
            lambda_h=float(chosen["lambda_h"]),
            lambda_m=float(chosen["lambda_m"]),
            lambda_3=0.0,
            mu=MASS,
        )
        velocity = float(chosen["crossing_velocity"])
        base_standard, base_green = long_range_values(params, velocity, SOLVER_KWARGS)
        tight_standard, tight_green = long_range_values(params, velocity, TIGHT_SOLVER_KWARGS)
        base_naive, base_full, _ = ratios(params, base_standard, base_green, velocity)
        tight_naive, tight_full, _ = ratios(params, tight_standard, tight_green, velocity)
        lines.extend(
            [
                "\nBest-ranked candidate tight-solver check\n",
                f"v={velocity:.1e}: R_naive={base_naive:.8f} -> {tight_naive:.8f}, "
                f"R_full={base_full:.8f} -> {tight_full:.8f}\n",
                f"relative changes: naive={abs(tight_naive / base_naive - 1.0):.3e}, "
                f"full={abs(tight_full / base_full - 1.0):.3e}\n",
            ]
        )
    SUMMARY_PATH.write_text("".join(lines), encoding="utf-8")
    print(SUMMARY_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

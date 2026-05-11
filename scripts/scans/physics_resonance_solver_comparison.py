#!/usr/bin/env python3
"""Compare ODE solver methods and tolerances for S_full near resonance."""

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

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa

MPHI = 1.0
LAMBDA_H = 0.1
LAMBDA_M = 4.0 * math.pi
LAMBDA_3 = 0.0
V = 1.0e-4
M_OVER_MPHI_MIN = 300.0
M_OVER_MPHI_MAX = 360.0
M_OVER_MPHI_VALUES = np.linspace(M_OVER_MPHI_MIN, M_OVER_MPHI_MAX, 61)
KAPPA_OVER_M = 0.5

SOLVER_METHODS = ["DOP853", "RK45", "Radau", "BDF"]
TOLERANCE_SETS = [
    (1e-8, 1e-10),
    (1e-10, 1e-12),
    (1e-12, 1e-14),
]
X_MAX_VALUES = [10.0, 20.0, 40.0]

CSV_FILE = REPO_ROOT / "data" / "physics" / "resonance_solver_comparison.csv"
SUMMARY_FILE = REPO_ROOT / "data" / "physics" / "resonance_solver_comparison_summary.txt"


def compute_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for M_over_mphi in M_OVER_MPHI_VALUES:
        M = float(M_over_mphi) * MPHI
        kappa = KAPPA_OVER_M * M
        eta = (1.0 / (4.0 * math.pi)) * (M / MPHI) * (KAPPA_OVER_M ** 2)
        params = ModelParams(
            M=M,
            mphi=MPHI,
            kappa=float(kappa),
            lambda_h=LAMBDA_H,
            lambda_m=LAMBDA_M,
            lambda_3=LAMBDA_3,
            mu=M,
        )
        for method in SOLVER_METHODS:
            for rtol, atol in TOLERANCE_SETS:
                for x_max in X_MAX_VALUES:
                    try:
                        s_standard = sommerfeld_factor_yukawa(
                            params,
                            float(V),
                            method=method,
                            rtol=rtol,
                            atol=atol,
                            x_max=x_max,
                        )
                        enhancement = full_enhancement(
                            params,
                            float(V),
                            method=method,
                            rtol=rtol,
                            atol=atol,
                            x_max=x_max,
                        )
                    except Exception as exc:
                        rows.append(
                            {
                                "M_over_mphi": float(M_over_mphi),
                                "kappa_over_M": float(KAPPA_OVER_M),
                                "eta": float(eta),
                                "lambda_m": float(LAMBDA_M),
                                "v": float(V),
                                "method": method,
                                "rtol": float(rtol),
                                "atol": float(atol),
                                "x_max": float(x_max),
                                "S_standard": float("nan"),
                                "S_full": float("nan"),
                                "ratio": float("nan"),
                                "error": str(exc),
                            }
                        )
                        continue
                    ratio = enhancement.S_full / s_standard if s_standard != 0 else float("nan")
                    rows.append(
                        {
                            "M_over_mphi": float(M_over_mphi),
                            "kappa_over_M": float(KAPPA_OVER_M),
                            "eta": float(eta),
                            "lambda_m": float(LAMBDA_M),
                            "v": float(V),
                            "method": method,
                            "rtol": float(rtol),
                            "atol": float(atol),
                            "x_max": float(x_max),
                            "S_standard": float(s_standard),
                            "S_full": float(enhancement.S_full),
                            "ratio": float(ratio),
                            "error": "",
                        }
                    )
    return rows


def save_csv(rows: list[dict[str, float]]) -> None:
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "M_over_mphi",
        "kappa_over_M",
        "eta",
        "lambda_m",
        "v",
        "method",
        "rtol",
        "atol",
        "x_max",
        "S_standard",
        "S_full",
        "ratio",
        "error",
    ]
    with CSV_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict[str, float]]) -> None:
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_FILE.open("w", encoding="utf-8") as handle:
        handle.write("Resonance solver comparison summary\n")
        handle.write(f"Fixed v = {V}, lambda_m = 4*pi, M/mphi in [{M_OVER_MPHI_MIN}, {M_OVER_MPHI_MAX}]\n")
        handle.write("\n")
        for method in SOLVER_METHODS:
            handle.write(f"Method: {method}\n")
            for rtol, atol in TOLERANCE_SETS:
                for x_max in X_MAX_VALUES:
                    subset = [row for row in rows if row["method"] == method and row["rtol"] == rtol and row["atol"] == atol and row["x_max"] == x_max and row["error"] == ""]
                    if not subset:
                        handle.write(f"  {method}, rtol={rtol}, atol={atol}, x_max={x_max}: no valid points\n")
                        continue
                    ratios = [row["ratio"] for row in subset if not math.isnan(row["ratio"])]
                    handle.write(
                        f"  {method}, rtol={rtol}, atol={atol}, x_max={x_max}: mean ratio={np.mean(ratios):.6e}, std={np.std(ratios):.6e}, min={np.min(ratios):.6e}, max={np.max(ratios):.6e}\n"
                    )
            handle.write("\n")


def main() -> None:
    print("Computing solver comparison rows...")
    rows = compute_rows()
    print(f"Computed {len(rows)} rows")
    save_csv(rows)
    print(f"Saved CSV to {CSV_FILE}")
    summarize_rows(rows)
    print(f"Saved summary to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

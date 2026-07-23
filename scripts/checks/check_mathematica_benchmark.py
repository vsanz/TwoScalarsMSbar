#!/usr/bin/env python3
"""Save one benchmark point for manual comparison with Mathematica."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
if Path(sys.prefix).resolve() != (REPO_ROOT / ".venv").resolve() and VENV_PYTHON.exists():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import (
    G_MSbar_zero_E,
    contact_coupling_u_msbar,
    full_enhancement,
    solve_sommerfeld_yukawa,
    sommerfeld_factor_yukawa,
)
from simp.tree_level import sigma_ann_v_tree


VELOCITIES = (1.0e-4, 1.0e-3, 1.0e-2, 0.1)


def benchmark_params() -> ModelParams:
    mass = 2000.0
    return ModelParams(
        M=mass,
        mphi=20.0,
        kappa=mass / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=0.2 * mass,
        mu=mass,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "checks" / "mathematica_benchmark.txt",
    )
    return parser.parse_args()


def format_general(params: ModelParams) -> list[str]:
    return [
        "General quantities",
        f"  M              = {params.M:.16e} GeV",
        f"  mphi           = {params.mphi:.16e} GeV",
        f"  r = mphi/M     = {params.r:.16e}",
        f"  kappa          = {params.kappa:.16e} GeV",
        f"  kappa/M        = {params.kappa / params.M:.16e}",
        f"  lambda_h       = {params.lambda_h:.16e}",
        f"  lambda_m       = {params.lambda_m:.16e}",
        f"  lambda_3       = {params.lambda_3:.16e} GeV",
        f"  lambda_3/M     = {params.lambda_3 / params.M:.16e}",
        f"  mu             = {params.mu:.16e} GeV",
        f"  alpha          = {params.alpha:.16e}",
    ]


def format_velocity_table(params: ModelParams, sigma_v_tree: float) -> list[str]:
    header = (
        "v                  v_rel              E[GeV]            p[GeV]            "
        "S_standard        S_full            denom_abs_sq      G_MSbar_real      "
        "G_MSbar_imag      sigma_v_standard  sigma_v_full      ratio_full/std"
    )
    rows = [
        "Velocity-dependent quantities",
        header,
        "-" * len(header),
    ]

    for v in VELOCITIES:
        solution = solve_sommerfeld_yukawa(params, v)
        g_msbar = G_MSbar_zero_E(params, v, solution=solution)
        standard = sommerfeld_factor_yukawa(params, v)
        full = full_enhancement(params, v)
        sigma_v_standard = sigma_v_tree * standard
        sigma_v_full = sigma_v_tree * full.S_full
        ratio = full.S_full / standard
        rows.append(
            f"{v:.16e}  "
            f"{params.vrel_from_v(v):.16e}  "
            f"{params.E_from_v(v):.16e}  "
            f"{params.M * v:.16e}  "
            f"{standard:.16e}  "
            f"{full.S_full:.16e}  "
            f"{full.denominator:.16e}  "
            f"{g_msbar.real:.16e}  "
            f"{g_msbar.imag:.16e}  "
            f"{sigma_v_standard:.16e}  "
            f"{sigma_v_full:.16e}  "
            f"{ratio:.16e}"
        )

    return rows


def build_report() -> str:
    params = benchmark_params()
    sigma_v_tree = sigma_ann_v_tree(params)
    u_msbar = contact_coupling_u_msbar(params)

    lines = [
        "One-point Mathematica benchmark diagnostic",
        "==========================================",
        "",
        *format_general(params),
        "",
        "Tree-level",
        f"  sigma_v_tree   = {sigma_v_tree:.16e} GeV^-2",
        "",
        "Contact",
        f"  u_real         = {u_msbar.real:.16e} GeV^-2",
        f"  u_imag         = {u_msbar.imag:.16e} GeV^-2",
        f"  abs(u)         = {abs(u_msbar):.16e} GeV^-2",
        "",
        "Contact matching diagnostic",
        "  convention                   = sigma_v_tree = 4*(-Im u)",
        f"  sigma_v_tree                 = {sigma_v_tree:.16e} GeV^-2",
        f"  4*(-u_imag)                  = {4.0 * (-u_msbar.imag):.16e} GeV^-2",
        f"  2*(-u_imag)                  = {2.0 * (-u_msbar.imag):.16e} GeV^-2",
        f"  sigma_v_tree / (4*(-u_imag)) = {sigma_v_tree / (4.0 * (-u_msbar.imag)):.16e}",
        f"  sigma_v_tree / (2*(-u_imag)) = {sigma_v_tree / (2.0 * (-u_msbar.imag)):.16e}",
        "",
        *format_velocity_table(params, sigma_v_tree),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\nSaved file: {args.output}")


if __name__ == "__main__":
    main()

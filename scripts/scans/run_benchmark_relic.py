#!/usr/bin/env python3
"""Run a small relic-density benchmark."""

from __future__ import annotations

import sys
from pathlib import Path
import argparse


_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from simp.parameters import ModelParams
from simp.relic_density import relic_density_freezeout_approx, solve_boltzmann_yield
from simp.thermal_average import thermal_average_sigma_v


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("tree", "standard", "full"),
        default=("tree",),
        help="Enhancement modes to benchmark. Sommerfeld modes are slower.",
    )
    parser.add_argument("--x-final", type=float, default=300.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    print("Benchmark: M=2000 GeV, mphi=20 GeV, kappa=M/3")
    for mode in args.modes:
        sigma_v_25 = thermal_average_sigma_v(params, x=25.0, mode=mode, epsrel=1.0e-4)
        approx = relic_density_freezeout_approx(params, mode=mode, epsrel=1.0e-4)
        result = solve_boltzmann_yield(
            params,
            mode=mode,
            x_initial=1.0,
            x_final=args.x_final,
            epsrel=1.0e-4,
            rtol=1.0e-5,
        )

        print(f"\nmode = {mode}")
        print(f"  <sigma v>(x=25)     = {sigma_v_25:.6e} GeV^-2")
        print(f"  Omega h^2 approx    = {approx:.6g}")
        print(f"  Omega h^2 Boltzmann = {result.omega_h2:.6g}")
        print(f"  Y_inf               = {result.y_infinity:.6e}")


if __name__ == "__main__":
    main()

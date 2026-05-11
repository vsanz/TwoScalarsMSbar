import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import (
    G_MSbar_zero_E,
    contact_coupling_u_msbar,
    full_enhancement,
    sommerfeld_factor_yukawa,
    solve_sommerfeld_yukawa,
)


def test_sommerfeld_factor_is_one_without_potential():
    params = ModelParams(
        M=1000.0,
        mphi=10.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=1000.0,
    )

    assert math.isclose(
        sommerfeld_factor_yukawa(params, 0.1, x_max=50.0),
        1.0,
        rel_tol=1.0e-10,
    )


def test_attractive_yukawa_enhancement_grows_at_lower_velocity():
    params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=500.0,
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=1000.0,
    )

    high_v = sommerfeld_factor_yukawa(params, 0.2, x_min=1.0e-5, x_max=80.0)
    mid_v = sommerfeld_factor_yukawa(params, 0.1, x_min=1.0e-5, x_max=80.0)
    low_v = sommerfeld_factor_yukawa(params, 0.05, x_min=1.0e-5, x_max=80.0)

    assert 1.0 < high_v < mid_v < low_v


def test_solver_returns_shooting_diagnostics():
    params = ModelParams(
        M=1000.0,
        mphi=5.0,
        kappa=250.0,
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=1000.0,
    )

    solution = solve_sommerfeld_yukawa(params, 0.1, x_max=50.0)

    assert solution.S > 1.0
    assert solution.initial_slope.imag == solution.S
    assert solution.x_min == 1.0e-8
    assert solution.x_max == 50.0


def test_full_enhancement_matches_mathematica_benchmark_v001():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    result = full_enhancement(params, 0.001)
    expected_standard = 8.769351150203315
    expected_full = 8.741335338768854

    assert math.isclose(result.S_standard, expected_standard, rel_tol=5.0e-7)
    assert math.isclose(
        result.denominator,
        expected_standard / expected_full,
        rel_tol=5.0e-7,
    )
    assert math.isclose(result.S_full, expected_full, rel_tol=5.0e-7)


def test_full_enhancement_matches_mathematica_benchmark_v002():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    result = full_enhancement(params, 0.002)
    expected_standard = 7.449980189787555
    expected_full = 7.4278488325584044

    assert math.isclose(result.S_standard, expected_standard, rel_tol=5.0e-7)
    assert math.isclose(
        result.denominator,
        expected_standard / expected_full,
        rel_tol=5.0e-7,
    )
    assert math.isclose(result.S_full, expected_full, rel_tol=5.0e-7)


def test_msbar_components_are_dimensionally_consistent():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )
    solution = solve_sommerfeld_yukawa(params, 0.001)
    G_msbar = G_MSbar_zero_E(params, 0.001, solution=solution)
    u_msbar = contact_coupling_u_msbar(params)

    assert G_msbar.real > 0.0
    assert G_msbar.imag > 0.0
    assert u_msbar.real > 0.0
    assert u_msbar.imag < 0.0
    assert abs(u_msbar * G_msbar) < 0.01

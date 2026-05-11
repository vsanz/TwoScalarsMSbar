import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.relic_density import (
    PLANCK_MASS_GEV,
    equilibrium_yield,
    omega_h2_from_yield,
    relic_density_boltzmann,
    relic_density_freezeout_approx,
    solve_boltzmann_yield,
)
from simp.thermal_average import thermal_average_sigma_v


def benchmark_params() -> ModelParams:
    return ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )


def test_freezeout_approx_uses_sigma_v_at_xf():
    params = benchmark_params()
    sigma_v = thermal_average_sigma_v(params, x=25.0, mode="tree")
    expected = 1.07e9 * 25.0 / (math.sqrt(106.75) * PLANCK_MASS_GEV * sigma_v)

    assert math.isclose(relic_density_freezeout_approx(params), expected)


def test_boltzmann_relic_density_is_positive_for_tree_mode():
    params = benchmark_params()
    result = solve_boltzmann_yield(params, mode="tree", x_final=100.0)

    assert result.omega_h2 > 0.0
    assert result.y_infinity > 0.0
    assert result.mode == "tree"
    assert math.isclose(relic_density_boltzmann(params, mode="tree", x_final=100.0), result.omega_h2)


def test_equilibrium_yield_decreases_after_nonrelativistic_transition():
    params = benchmark_params()

    assert equilibrium_yield(params, 20.0) < equilibrium_yield(params, 5.0)


def test_omega_h2_from_yield_scales_linearly():
    params = benchmark_params()

    omega = omega_h2_from_yield(params, 1.0e-12)
    assert math.isclose(omega_h2_from_yield(params, 2.0e-12), 2.0 * omega)

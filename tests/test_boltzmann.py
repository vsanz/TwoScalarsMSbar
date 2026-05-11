import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.boltzmann import solve_boltzmann_relic, thermal_average_sigma_v
from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree


def test_constant_thermal_average_returns_constant_rate():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.3,
        lambda_3=0.0,
        mu=2000.0,
    )
    expected = sigma_ann_v_tree(params)

    assert math.isclose(
        thermal_average_sigma_v(params, x=20.0, mode="tree", y_max=8.0),
        expected,
        rel_tol=1.0e-10,
    )
    assert math.isclose(
        thermal_average_sigma_v(params, x=100.0, mode="tree", y_max=8.0),
        expected,
        rel_tol=1.0e-10,
    )


def test_relic_abundance_scales_inverse_with_cross_section():
    base_params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.20,
        lambda_3=0.0,
        mu=1000.0,
    )
    scaled_params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=base_params.lambda_m * math.sqrt(10.0),
        lambda_3=0.0,
        mu=1000.0,
    )

    result_base = solve_boltzmann_relic(base_params, mode="tree", x_final=1e4)
    result_scaled = solve_boltzmann_relic(scaled_params, mode="tree", x_final=1e4)

    ratio = result_base["omega_h2"] / result_scaled["omega_h2"]
    assert math.isclose(ratio, 10.0, rel_tol=0.5)


def test_canonical_cross_section_produces_order_one_relic_density():
    GEV2_TO_CM3_S = 0.389379e-27 * 2.99792458e10
    target_cv = 2.5e-26

    params = ModelParams(
        M=1000.0,
        mphi=1.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.15,
        lambda_3=0.0,
        mu=1000.0,
    )
    sigma_geV2 = sigma_ann_v_tree(params)
    sigma_cm3_s = sigma_geV2 * GEV2_TO_CM3_S

    assert 1.0e-26 < sigma_cm3_s < 5.0e-26
    result = solve_boltzmann_relic(params, mode="tree", x_final=1e5)
    assert 0.02 < result["omega_h2"] < 0.5

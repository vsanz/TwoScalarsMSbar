import math
import random
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.tree_level import (
    sigma_ann_v_tree,
    sigma_ann_v_tree_amplitude,
    sigma_ann_v_tree_compact,
)


def test_sigma_ann_v_tree_small_r_limit():
    params = ModelParams(
        M=2000.0,
        mphi=2.0e-6,
        kappa=1000.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    small_r_amplitude = (
        params.lambda_m
        - params.kappa**2 / params.M**2
        + 3.0 * params.kappa * params.lambda_3 / (4.0 * params.M**2)
    )
    expected = small_r_amplitude**2 / (4.0 * math.pi * params.M**2)

    assert math.isclose(sigma_ann_v_tree_compact(params), expected, rel_tol=1.0e-12)
    assert math.isclose(sigma_ann_v_tree(params), expected, rel_tol=1.0e-12)


def test_sigma_ann_v_tree_has_inverse_mass_squared_units():
    params = ModelParams(
        M=1000.0,
        mphi=0.0,
        kappa=500.0,
        lambda_h=0.2,
        lambda_m=0.4,
        lambda_3=250.0,
        mu=1000.0,
    )

    amplitude = 0.4 - 500.0**2 / 1000.0**2 + 3.0 * 500.0 * 250.0 / (
        4.0 * 1000.0**2
    )
    expected = amplitude**2 / (4.0 * math.pi * 1000.0**2)

    assert math.isclose(sigma_ann_v_tree(params), expected)


def test_amplitude_integration_matches_compact_formula_for_random_points():
    rng = random.Random(12345)

    for _ in range(50):
        M = 2000.0
        r = 10 ** rng.uniform(-4.0, math.log10(0.9))
        params = ModelParams(
            M=M,
            mphi=r * M,
            kappa=rng.uniform(1.0e-3, 0.5) * M,
            lambda_h=rng.uniform(0.0, 0.5),
            lambda_m=rng.uniform(-0.8, 0.8),
            lambda_3=rng.uniform(0.0, 0.5) * M,
            mu=M,
        )

        amplitude_value = sigma_ann_v_tree_amplitude(params, n_angles=24)
        compact_value = sigma_ann_v_tree_compact(params)
        rel_error = abs(amplitude_value - compact_value) / abs(compact_value)

        assert rel_error < 1.0e-6
        assert math.isclose(sigma_ann_v_tree(params), amplitude_value, rel_tol=1.0e-14)

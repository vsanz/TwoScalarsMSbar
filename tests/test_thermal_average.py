import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.thermal_average import thermal_average_sigma_v
from simp.tree_level import sigma_ann_v_tree


def test_tree_thermal_average_returns_velocity_independent_rate():
    params = ModelParams(
        M=2000.0,
        mphi=20.0,
        kappa=2000.0 / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    expected = sigma_ann_v_tree(params)

    assert math.isclose(
        thermal_average_sigma_v(params, x=20.0, mode="tree"),
        expected,
        rel_tol=1.0e-10,
    )
    assert math.isclose(
        thermal_average_sigma_v(params, x=100.0, mode="tree"),
        expected,
        rel_tol=1.0e-10,
    )


def test_standard_thermal_average_reduces_to_tree_without_yukawa_potential():
    params = ModelParams(
        M=1000.0,
        mphi=10.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.3,
        lambda_3=0.0,
        mu=1000.0,
    )

    assert math.isclose(
        thermal_average_sigma_v(params, x=30.0, mode="standard", epsrel=1.0e-4),
        sigma_ann_v_tree(params),
        rel_tol=1.0e-7,
    )


def test_thermal_average_rejects_invalid_inputs():
    params = ModelParams(
        M=1000.0,
        mphi=10.0,
        kappa=0.0,
        lambda_h=0.0,
        lambda_m=0.3,
        lambda_3=0.0,
        mu=1000.0,
    )

    for bad_mode in ("", "sommerfeld", "tree|standard|full"):
        try:
            thermal_average_sigma_v(params, x=20.0, mode=bad_mode)
        except ValueError as exc:
            assert "mode" in str(exc)
        else:
            raise AssertionError(f"accepted invalid mode {bad_mode!r}")

    try:
        thermal_average_sigma_v(params, x=0.0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("accepted non-positive x")

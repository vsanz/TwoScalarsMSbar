import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree


def test_pure_lambda_m_contact_limit():
    mass = 1000.0
    mphi = 10.0
    lambda_m = 0.2
    params = ModelParams(
        M=mass,
        mphi=mphi,
        kappa=0.0,
        lambda_h=0.1,
        lambda_m=lambda_m,
        lambda_3=0.0,
        mu=mass,
    )
    r = mphi / mass
    expected = math.sqrt(1.0 - r**2) * lambda_m**2 / (4.0 * math.pi * mass**2)

    actual = sigma_ann_v_tree(params)

    assert math.isclose(actual, expected, rel_tol=1.0e-12), (
        "pure contact limit failed: "
        f"actual={actual:.16e}, expected={expected:.16e}, ratio={actual / expected:.16e}"
    )


def test_kappa_only_scales_as_inverse_mass_squared():
    r = 0.02
    kappa_over_m = 0.2

    def make_params(mass: float) -> ModelParams:
        return ModelParams(
            M=mass,
            mphi=r * mass,
            kappa=kappa_over_m * mass,
            lambda_h=0.1,
            lambda_m=0.0,
            lambda_3=0.0,
            mu=mass,
        )

    sigma_1000 = sigma_ann_v_tree(make_params(1000.0))
    sigma_2000 = sigma_ann_v_tree(make_params(2000.0))
    ratio = sigma_1000 / sigma_2000

    assert math.isclose(ratio, 4.0, rel_tol=1.0e-12), (
        "kappa-only scaling should be 1/M^2 at fixed r and kappa/M: "
        f"sigma_1000={sigma_1000:.16e}, sigma_2000={sigma_2000:.16e}, ratio={ratio:.16e}"
    )


def test_lambda_m_only_scales_as_inverse_mass_squared():
    r = 0.02
    lambda_m = 0.2

    def make_params(mass: float) -> ModelParams:
        return ModelParams(
            M=mass,
            mphi=r * mass,
            kappa=0.0,
            lambda_h=0.1,
            lambda_m=lambda_m,
            lambda_3=0.0,
            mu=mass,
        )

    sigma_1000 = sigma_ann_v_tree(make_params(1000.0))
    sigma_2000 = sigma_ann_v_tree(make_params(2000.0))
    ratio = sigma_1000 / sigma_2000

    assert math.isclose(ratio, 4.0, rel_tol=1.0e-12), (
        "lambda_m-only scaling should be 1/M^2 at fixed r and lambda_m: "
        f"sigma_1000={sigma_1000:.16e}, sigma_2000={sigma_2000:.16e}, ratio={ratio:.16e}"
    )


def test_lambda_m_kappa_interference_sanity():
    mass = 1000.0
    base = dict(
        M=mass,
        mphi=20.0,
        kappa=0.2 * mass,
        lambda_h=0.1,
        lambda_3=0.0,
        mu=mass,
    )
    positive_lambda = ModelParams(lambda_m=0.2, **base)
    negative_lambda = ModelParams(lambda_m=-0.2, **base)

    sigma_positive = sigma_ann_v_tree(positive_lambda)
    sigma_negative = sigma_ann_v_tree(negative_lambda)

    assert math.isfinite(sigma_positive) and sigma_positive >= 0.0, (
        "cross section must be finite and non-negative for positive lambda_m: "
        f"sigma={sigma_positive:.16e}"
    )
    assert math.isfinite(sigma_negative) and sigma_negative >= 0.0, (
        "cross section must be finite and non-negative for negative lambda_m: "
        f"sigma={sigma_negative:.16e}"
    )
    assert not math.isclose(sigma_positive, sigma_negative, rel_tol=1.0e-6), (
        "changing sign of lambda_m should change the cross section when it "
        "interferes with kappa exchange: "
        f"sigma_positive={sigma_positive:.16e}, sigma_negative={sigma_negative:.16e}"
    )

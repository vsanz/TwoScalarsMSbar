import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import sommerfeld_factor_yukawa


def test_sommerfeld_alpha_zero_is_one():
    mass = 1000.0
    params = ModelParams(
        M=mass,
        mphi=10.0,
        kappa=0.0,
        lambda_h=0.1,
        lambda_m=0.1,
        lambda_3=0.0,
        mu=mass,
    )

    for v in (1.0e-4, 1.0e-3, 1.0e-2, 0.1):
        value = sommerfeld_factor_yukawa(params, v)
        assert math.isclose(value, 1.0, rel_tol=1.0e-4, abs_tol=1.0e-5), (
            "alpha=0 should give S(v)=1: "
            f"v={v:.1e}, S={value:.16e}"
        )


def test_sommerfeld_attractive_yukawa_is_positive_and_enhanced_at_low_v():
    mass = 2000.0
    params = ModelParams(
        M=mass,
        mphi=20.0,
        kappa=mass / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=0.2 * mass,
        mu=mass,
    )
    velocities = (1.0e-4, 1.0e-3, 1.0e-2, 0.1)
    values = {v: sommerfeld_factor_yukawa(params, v) for v in velocities}

    for v, value in values.items():
        assert math.isfinite(value) and value > 0.0, (
            "attractive Yukawa S(v) should be finite and positive: "
            f"values={values}"
        )

    assert values[1.0e-4] >= values[1.0e-2] * (1.0 - 1.0e-3), (
        "expected low-velocity enhancement away from numerical noise; "
        "if finite-range or resonant structure invalidates monotonicity, "
        f"inspect values={values}"
    )


def test_sommerfeld_coulomb_limit_uses_single_particle_velocity_convention():
    mass = 1000.0
    alpha = 0.02
    kappa = mass * math.sqrt(4.0 * math.pi * alpha)
    params = ModelParams(
        M=mass,
        mphi=1.0e-6,
        kappa=kappa,
        lambda_h=0.1,
        lambda_m=0.1,
        lambda_3=0.0,
        mu=mass,
    )

    for v in (0.05, 0.1):
        value = sommerfeld_factor_yukawa(params, v)
        # The code uses v = p/M for each incoming particle, so v_rel = 2v.
        # The Coulomb parameter is eta = alpha / v_rel = alpha / (2v),
        # giving S_C = (2*pi*eta) / (1 - exp(-2*pi*eta)).
        v_rel = 2.0 * v
        coulomb = (2.0 * math.pi * alpha / v_rel) / (
            1.0 - math.exp(-2.0 * math.pi * alpha / v_rel)
        )

        assert math.isclose(value, coulomb, rel_tol=0.1), (
            "Yukawa result should approach the attractive Coulomb factor in "
            "the light-mediator limit: "
            f"v={v:.3g}, S={value:.16e}, S_C={coulomb:.16e}, "
            f"ratio={value / coulomb:.16e}"
        )

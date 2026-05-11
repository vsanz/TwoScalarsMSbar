import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import (
    contact_coupling_u_msbar,
    full_enhancement,
    sommerfeld_factor_yukawa,
)


def _benchmark_params() -> ModelParams:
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


def test_full_enhancement_reduces_to_standard_when_u_override_is_zero():
    params = _benchmark_params()

    for v in (1.0e-4, 1.0e-3, 1.0e-2, 0.1):
        standard = sommerfeld_factor_yukawa(params, v)
        full = full_enhancement(params, v, u_override=0.0 + 0.0j)

        assert math.isclose(full.denominator, 1.0, rel_tol=0.0, abs_tol=1.0e-15), (
            "u_override=0 should make the contact denominator exactly one: "
            f"v={v:.1e}, denominator={full.denominator:.16e}"
        )
        assert math.isclose(full.S_full, standard, rel_tol=1.0e-12, abs_tol=1.0e-12), (
            "full enhancement should reduce to standard Sommerfeld for u=0: "
            f"v={v:.1e}, S_standard={standard:.16e}, S_full={full.S_full:.16e}"
        )


def test_full_enhancement_matches_standard_in_small_contact_limit():
    mass = 1000.0
    params = ModelParams(
        M=mass,
        mphi=10.0,
        kappa=0.02 * mass,
        lambda_h=1.0e-6,
        lambda_m=1.0e-6,
        lambda_3=0.0,
        mu=mass,
    )

    for v in (1.0e-3, 1.0e-2, 0.1):
        full = full_enhancement(params, v)
        relative_difference = abs(full.S_full - full.S_standard) / full.S_standard

        assert relative_difference < 1.0e-3, (
            "full enhancement should be close to standard in the small-contact "
            "limit: "
            f"v={v:.1e}, S_standard={full.S_standard:.16e}, "
            f"S_full={full.S_full:.16e}, rel_diff={relative_difference:.16e}"
        )


def test_contact_denominator_is_finite_and_positive_for_benchmark():
    params = _benchmark_params()
    u_msbar = contact_coupling_u_msbar(params)

    for v in (1.0e-4, 1.0e-3, 1.0e-2, 0.1):
        full = full_enhancement(params, v)

        assert math.isfinite(full.denominator) and full.denominator > 0.0, (
            "contact denominator |1 + u(mu) G_MSbar(0;E)|^2 must be finite "
            "and positive: "
            f"v={v:.1e}, u={u_msbar}, denominator={full.denominator:.16e}"
        )

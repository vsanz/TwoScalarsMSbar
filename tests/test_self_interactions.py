import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.self_interactions import sigma_transfer_yukawa, sigma_transfer_yukawa_born


def test_alpha_zero_gives_zero_transfer_cross_section():
    params = ModelParams(M=100.0, mphi=10.0, kappa=0.0, lambda_h=0.1, lambda_m=1.0, lambda_3=0.0, mu=100.0)
    sigma_t = sigma_transfer_yukawa(params, v=0.1, lmax=3, x_max=40.0)
    assert sigma_t < 1.0e-16


def test_transfer_cross_section_matches_born_regime_loosely():
    params = ModelParams(M=100.0, mphi=20.0, kappa=0.4, lambda_h=0.1, lambda_m=1.0, lambda_3=0.0, mu=100.0)
    numerical = sigma_transfer_yukawa(params, v=0.2, lmax=8, x_max=80.0)
    born = sigma_transfer_yukawa_born(params, v=0.2)
    assert math.isclose(numerical, born, rel_tol=0.2)


def test_transfer_cross_section_is_finite_positive():
    params = ModelParams(M=100.0, mphi=5.0, kappa=1.0, lambda_h=0.1, lambda_m=1.0, lambda_3=0.0, mu=100.0)
    sigma_t = sigma_transfer_yukawa(params, v=0.1, lmax=8, x_max=80.0)
    assert math.isfinite(sigma_t)
    assert sigma_t > 0.0

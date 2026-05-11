import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams


def test_velocity_momentum_and_energy_conventions():
    mass = 2000.0
    params = ModelParams(
        M=mass,
        mphi=20.0,
        kappa=mass / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=mass,
    )

    for v in (1.0e-3, 1.0e-2, 0.1):
        momentum = params.M * v

        assert math.isclose(v, momentum / params.M)
        assert math.isclose(params.vrel_from_v(v), 2.0 * v)
        assert math.isclose(params.E_from_v(v), params.M * v**2)
        assert math.isclose(momentum, params.M * v)


def test_alpha_convention_for_kappa_equal_m_over_three():
    mass = 2000.0
    params = ModelParams(
        M=mass,
        mphi=20.0,
        kappa=mass / 3.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=mass,
    )

    assert math.isclose(params.alpha, 1.0 / (9.0 * 4.0 * math.pi))

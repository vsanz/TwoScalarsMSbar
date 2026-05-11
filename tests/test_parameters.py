import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams


def test_mass_ratio_and_alpha():
    params = ModelParams(
        M=2000.0,
        mphi=2.0,
        kappa=1000.0,
        lambda_h=0.1,
        lambda_m=0.3,
        lambda_3=400.0,
        mu=2000.0,
    )

    assert params.r == 0.001
    assert math.isclose(params.alpha, 1.0 / (16.0 * math.pi))


def test_velocity_and_energy_conversions():
    params = ModelParams(
        M=1500.0,
        mphi=3.0,
        kappa=750.0,
        lambda_h=0.2,
        lambda_m=0.4,
        lambda_3=300.0,
        mu=1500.0,
    )

    assert math.isclose(params.vrel_from_v(0.1), 0.2)
    assert math.isclose(params.E_from_v(0.1), 15.0)

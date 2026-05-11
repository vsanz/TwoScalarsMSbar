import math
import random
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.tree_level import sigma_ann_v_tree_compact, sigma_ann_v_tree_numeric


def _relative_error(compact: float, numeric: float) -> float:
    return abs(compact - numeric) / abs(numeric)


def _assert_compact_matches_numeric(params: ModelParams) -> None:
    compact = sigma_ann_v_tree_compact(params)
    numeric = sigma_ann_v_tree_numeric(params, n_points=400)
    ratio = compact / numeric

    # The amplitude-level numerical result should be treated as the trusted
    # reference until any compact-expression mismatch is understood and fixed.
    assert _relative_error(compact, numeric) < 1.0e-6, (
        "compact and amplitude-level annihilation differ: "
        f"compact={compact:.16e}, numeric={numeric:.16e}, "
        f"ratio compact/numeric={ratio:.16e}, params={params}"
    )


def test_tree_annihilation_benchmark_compact_matches_numeric():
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

    _assert_compact_matches_numeric(params)


def test_tree_annihilation_random_perturbative_points_match_numeric():
    rng = random.Random(20260504)

    for _ in range(20):
        mass = rng.uniform(300.0, 3000.0)
        r = rng.uniform(0.005, 0.2)
        lambda_m = 10.0 ** rng.uniform(-4.0, 0.0)
        kappa = mass * 10.0 ** rng.uniform(-3.0, math.log10(0.5))
        lambda_3 = mass * rng.uniform(0.0, 0.5)
        params = ModelParams(
            M=mass,
            mphi=r * mass,
            kappa=kappa,
            lambda_h=0.1,
            lambda_m=lambda_m,
            lambda_3=lambda_3,
            mu=mass,
        )

        _assert_compact_matches_numeric(params)

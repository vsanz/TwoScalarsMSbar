import math
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree


@pytest.mark.parametrize(
    "params",
    (
        ModelParams(
            M=2000.0,
            mphi=20.0,
            kappa=2000.0 / 3.0,
            lambda_h=0.1,
            lambda_m=0.3,
            lambda_3=400.0,
            mu=2000.0,
        ),
        ModelParams(
            M=1000.0,
            mphi=1.0,
            kappa=100.0,
            lambda_h=0.1,
            lambda_m=0.1,
            lambda_3=0.0,
            mu=1000.0,
        ),
        ModelParams(
            M=1000.0,
            mphi=10.0,
            kappa=1000.0 / math.sqrt(10.0),
            lambda_h=1.0,
            lambda_m=0.3,
            lambda_3=0.0,
            mu=1000.0,
        ),
        ModelParams(
            M=1000.0,
            mphi=100.0,
            kappa=1000.0 / math.sqrt(1000.0),
            lambda_h=3.0,
            lambda_m=1.0,
            lambda_3=0.0,
            mu=1000.0,
        ),
    ),
    ids=(
        "benchmark_with_lambda3",
        "scan_like_small_r",
        "scan_like_mid_grid",
        "scan_like_larger_r",
    ),
)
def test_current_contact_matching_convention(params: ModelParams):
    sigma_v_tree = sigma_ann_v_tree(params)
    u_msbar = contact_coupling_u_msbar(params)
    minus_im_u = -u_msbar.imag
    current_convention = 4.0 * minus_im_u
    alternative_convention = 2.0 * minus_im_u

    # The current implementation matches Im u through
    # sigma_v_tree = 4*(-Im u), because sigma_ann_v_tree returns
    # sigma_ann * v_rel with v_rel = 2 v.
    assert minus_im_u > 0.0
    assert math.isclose(sigma_v_tree, current_convention, rel_tol=1.0e-14), (
        "current contact matching convention changed: "
        f"sigma_v_tree={sigma_v_tree:.16e}, "
        f"4*(-Im u)={current_convention:.16e}, "
        f"2*(-Im u)={alternative_convention:.16e}"
    )
    assert math.isclose(
        sigma_v_tree / current_convention,
        1.0,
        rel_tol=1.0e-14,
        abs_tol=1.0e-15,
    )
    assert math.isclose(
        sigma_v_tree / alternative_convention,
        2.0,
        rel_tol=1.0e-14,
        abs_tol=1.0e-15,
    )

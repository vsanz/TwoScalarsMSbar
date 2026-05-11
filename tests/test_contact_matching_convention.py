import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.parameters import ModelParams
from simp.sommerfeld import contact_coupling_u_msbar
from simp.tree_level import sigma_ann_v_tree


def test_current_contact_matching_convention():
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

    sigma_v_tree = sigma_ann_v_tree(params)
    u_msbar = contact_coupling_u_msbar(params)
    current_convention = 2.0 * (-u_msbar.imag)
    alternative_convention = 4.0 * (-u_msbar.imag)

    # The current implementation matches Im u through
    # sigma_v_tree = 2*(-Im u). If the analytic formula in the paper uses
    # 4*(-Im u), either the paper prefactor or the matching convention must be
    # adjusted.
    assert math.isclose(sigma_v_tree, current_convention, rel_tol=1.0e-14), (
        "current contact matching convention changed: "
        f"sigma_v_tree={sigma_v_tree:.16e}, "
        f"2*(-Im u)={current_convention:.16e}, "
        f"4*(-Im u)={alternative_convention:.16e}"
    )

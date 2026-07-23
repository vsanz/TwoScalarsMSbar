import cmath
import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simp.contact_elastic import (
    GEV2_TO_CM2,
    GEV_TO_G,
    annihilation_unitarity_bound_identical,
    elastic_unitarity_bound_identical,
    s_matrix_contact_resummed,
    s_matrix_yukawa_swave,
    sigma_annihilation_from_smatrix,
    sigma_annihilation_vrel_from_smatrix,
    sigma_elastic_swave_identical,
    sigma_elastic_swave_identical_from_smatrix,
)
from simp.parameters import ModelParams
from simp.self_interactions import phase_shift_yukawa
from simp.sommerfeld import contact_coupling_u_msbar, full_enhancement
from simp.tree_level import sigma_ann_v_tree


def _params(**overrides: float) -> ModelParams:
    base = dict(M=1000.0, mphi=10.0, kappa=1000.0 / 3.0, lambda_h=1.0, lambda_m=1.0, lambda_3=0.0, mu=1000.0)
    base.update(overrides)
    return ModelParams(**base)


def test_u_zero_recovers_yukawa_s_matrix():
    params = _params()
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v, u_override=0.0 + 0.0j)
        assert abs(matrices.S0_full - matrices.S0_yukawa) < 1.0e-12


def test_purely_real_contact_is_unitary():
    params = _params()
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v, u_override=2.0e-6 + 0.0j)
        assert math.isclose(abs(matrices.S0_full), 1.0, rel_tol=0.0, abs_tol=1.0e-10)


def test_absorptive_reference_is_subunitary():
    params = _params()
    u = contact_coupling_u_msbar(params)
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v, u_override=1.0j * u.imag)
        assert abs(matrices.S0_full) <= 1.0 + 1.0e-12


def test_alpha_zero_matches_contact_only_limit():
    params = _params(kappa=0.0, lambda_h=0.0, lambda_m=0.1)
    u = complex(2.5e-6, -1.0e-8)
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v, u_override=u)
        G_free = params.M**2 * (1.0j * v) / (4.0 * math.pi)
        expected = (1.0 + u * G_free.conjugate()) / (1.0 + u * G_free)
        assert abs(matrices.S0_yukawa - 1.0) < 2.0e-6
        assert abs(matrices.G_msbar - G_free) / abs(G_free) < 1.0e-10
        assert abs(matrices.S0_full - expected) < 2.0e-6


def test_identical_scalar_elastic_formula_matches_phase_shift_identity():
    params = _params()
    delta = 0.37
    S0 = cmath.exp(2.0j * delta)
    sigma = sigma_elastic_swave_identical_from_smatrix(S0, params, v=1.0e-2)
    p = params.M * 1.0e-2
    expected = 8.0 * math.pi * math.sin(delta) ** 2 / p**2
    assert math.isclose(sigma, expected, rel_tol=1.0e-12, abs_tol=1.0e-12)


def test_yukawa_elastic_matches_l0_phase_shift_solver():
    params = _params(lambda_h=0.0, lambda_m=0.0)
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v, u_override=0.0 + 0.0j)
        delta = phase_shift_yukawa(params, v, 0, x_max=10.0)
        expected = sigma_elastic_swave_identical_from_smatrix(cmath.exp(2.0j * delta), params, v)
        sigma_y, _ = sigma_elastic_swave_identical(params, v, u_override=0.0 + 0.0j)
        assert abs(matrices.S0_yukawa - cmath.exp(2.0j * delta)) < 1.0e-10
        assert math.isclose(sigma_y, expected, rel_tol=1.0e-10, abs_tol=1.0e-12)


def test_annihilation_from_smatrix_matches_existing_contact_resummed_rate():
    params = _params()
    for v in (1.0e-2, 1.0e-3, 1.0e-4):
        matrices = s_matrix_contact_resummed(params, v)
        from_smatrix = sigma_annihilation_vrel_from_smatrix(matrices.S0_full, params, v)
        existing = sigma_ann_v_tree(params) * full_enhancement(params, v).S_full
        assert math.isclose(from_smatrix, existing, rel_tol=1.0e-10, abs_tol=1.0e-14)


def test_elastic_unitarity_bound_is_respected():
    params = _params()
    for v in (1.0e-2, 1.0e-3):
        _, sigma_full = sigma_elastic_swave_identical(params, v)
        assert sigma_full <= elastic_unitarity_bound_identical(params, v) * (1.0 + 1.0e-12)


def test_annihilation_unitarity_bound_is_respected():
    params = _params()
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v)
        sigma_ann = sigma_annihilation_from_smatrix(matrices.S0_full, params, v)
        assert sigma_ann <= annihilation_unitarity_bound_identical(params, v) * (1.0 + 1.0e-12)


def test_optical_consistency_uses_same_smatrix_for_elastic_and_annihilation():
    params = _params()
    for v in (1.0e-2, 1.0e-3):
        matrices = s_matrix_contact_resummed(params, v)
        sigma_el = sigma_elastic_swave_identical_from_smatrix(matrices.S0_full, params, v)
        sigma_ann = sigma_annihilation_from_smatrix(matrices.S0_full, params, v)
        bound = elastic_unitarity_bound_identical(params, v)
        lhs = sigma_el / bound
        rhs = abs((matrices.S0_full - 1.0) / (2.0j)) ** 2
        assert math.isclose(lhs, rhs, rel_tol=1.0e-12, abs_tol=1.0e-12)
        assert sigma_ann >= -1.0e-14


def test_contact_elastic_matches_standard_when_contact_is_tiny():
    params = _params(kappa=20.0, lambda_h=1.0e-6, lambda_m=1.0e-6)
    for v in (1.0e-3, 1.0e-2):
        matrices = s_matrix_contact_resummed(params, v)
        assert abs(matrices.S0_full - matrices.S0_yukawa) < 5.0e-4


def test_sigma_over_mass_conversion_constants():
    assert math.isclose(GEV2_TO_CM2, 0.389379338e-27, rel_tol=0.0, abs_tol=1.0e-36)
    assert math.isclose(GEV_TO_G, 1.78266192e-24, rel_tol=0.0, abs_tol=1.0e-32)

"""Contact-resummed elastic s-wave observables.

Conventions:
- ``v`` is the single-particle center-of-mass speed.
- ``v_rel = 2 v``.
- ``p = M v`` and ``E = M v^2``.
- The Yukawa-only s-wave S-matrix is ``S0_yukawa = exp(2 i delta_0^Y)``.
- The contact-resummed s-wave S-matrix is

      S0_full = S0_yukawa * (1 + u G_MSbar^*) / (1 + u G_MSbar),

  which reproduces the existing annihilation implementation based on
  ``S_full = S_standard / |1 + u G_MSbar|^2``.
- For identical real scalars, the elastic s-wave cross section is

      sigma_el_s = (8 pi / p^2) * |(S0 - 1) / (2 i)|^2.

- The corresponding annihilation cross section is

      sigma_ann = (2 pi / p^2) * (1 - |S0|^2),

  and ``sigma_ann * v_rel`` is obtained by multiplying by ``2 v``.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
from math import pi

from simp.parameters import ModelParams
from simp.self_interactions import phase_shift_yukawa
from simp.sommerfeld import G_MSbar_zero_E, contact_coupling_u_msbar, solve_sommerfeld_yukawa

GEV2_TO_CM2 = 0.389379338e-27
GEV_TO_G = 1.78266192e-24


@dataclass(frozen=True)
class ElasticSMatrices:
    """Yukawa and contact-resummed s-wave elastic S-matrices."""

    S0_yukawa: complex
    G_msbar: complex
    denominator: complex
    S0_full: complex


def _momentum(params: ModelParams, v: float) -> float:
    if params.M <= 0.0:
        raise ValueError("M must be positive")
    if v <= 0.0:
        raise ValueError("v must be positive")
    return params.M * v


def s_matrix_yukawa_swave(params: ModelParams, v: float, **phase_kwargs: object) -> complex:
    """Return the Yukawa-only s-wave S-matrix ``exp(2 i delta_0^Y)``."""
    delta0 = phase_shift_yukawa(params, v, 0, **phase_kwargs)
    return complex(cmath.exp(2.0j * delta0))


def s_matrix_contact_resummed(
    params: ModelParams,
    v: float,
    *,
    u_override: complex | None = None,
    **kwargs: object,
) -> ElasticSMatrices:
    """Return Yukawa and full contact-resummed elastic s-wave S-matrices."""
    solution = solve_sommerfeld_yukawa(params, v, **kwargs)
    G_msbar = G_MSbar_zero_E(params, v, solution=solution)
    u_msbar = contact_coupling_u_msbar(params) if u_override is None else complex(u_override)
    phase_kwargs = dict(kwargs)
    phase_kwargs.setdefault("x_max", solution.x_max)
    S0_yukawa = s_matrix_yukawa_swave(params, v, **phase_kwargs)
    denominator = 1.0 + u_msbar * G_msbar
    S0_full = S0_yukawa * (1.0 + u_msbar * G_msbar.conjugate()) / denominator
    return ElasticSMatrices(
        S0_yukawa=S0_yukawa,
        G_msbar=G_msbar,
        denominator=denominator,
        S0_full=S0_full,
    )


def sigma_elastic_swave_identical_from_smatrix(S0: complex, params: ModelParams, v: float) -> float:
    """Return the identical-real-scalar elastic s-wave cross section in GeV^-2."""
    p = _momentum(params, v)
    amplitude = (complex(S0) - 1.0) / (2.0j)
    return float((8.0 * pi / p**2) * abs(amplitude) ** 2)


def sigma_elastic_swave_identical(
    params: ModelParams,
    v: float,
    *,
    u_override: complex | None = None,
    **kwargs: object,
) -> tuple[float, float]:
    """Return Yukawa-only and full identical-scalar elastic s-wave cross sections."""
    matrices = s_matrix_contact_resummed(params, v, u_override=u_override, **kwargs)
    sigma_yukawa = sigma_elastic_swave_identical_from_smatrix(matrices.S0_yukawa, params, v)
    sigma_full = sigma_elastic_swave_identical_from_smatrix(matrices.S0_full, params, v)
    return sigma_yukawa, sigma_full


def sigma_annihilation_from_smatrix(S0: complex, params: ModelParams, v: float) -> float:
    """Return the annihilation cross section in GeV^-2 derived from ``S0``."""
    p = _momentum(params, v)
    return float((2.0 * pi / p**2) * (1.0 - abs(complex(S0)) ** 2))


def sigma_annihilation_vrel_from_smatrix(S0: complex, params: ModelParams, v: float) -> float:
    """Return ``sigma_ann * v_rel`` in GeV^-2 from the s-wave S-matrix."""
    return float(params.vrel_from_v(v) * sigma_annihilation_from_smatrix(S0, params, v))


def elastic_unitarity_bound_identical(params: ModelParams, v: float) -> float:
    """Return the identical-scalar s-wave elastic unitarity bound ``8 pi / p^2``."""
    p = _momentum(params, v)
    return float(8.0 * pi / p**2)


def annihilation_unitarity_bound_identical(params: ModelParams, v: float) -> float:
    """Return the identical-scalar s-wave annihilation bound ``2 pi / p^2``."""
    p = _momentum(params, v)
    return float(2.0 * pi / p**2)


def sigma_over_mass_cm2_per_g(sigma_GeV_minus2: float, mass_GeV: float) -> float:
    """Convert ``sigma / M`` from GeV^-3 to cm^2 / g."""
    if mass_GeV <= 0.0:
        raise ValueError("mass_GeV must be positive")
    return float(sigma_GeV_minus2 * GEV2_TO_CM2 / (mass_GeV * GEV_TO_G))


__all__ = [
    "GEV2_TO_CM2",
    "GEV_TO_G",
    "ElasticSMatrices",
    "annihilation_unitarity_bound_identical",
    "elastic_unitarity_bound_identical",
    "s_matrix_contact_resummed",
    "s_matrix_yukawa_swave",
    "sigma_annihilation_from_smatrix",
    "sigma_annihilation_vrel_from_smatrix",
    "sigma_elastic_swave_identical",
    "sigma_elastic_swave_identical_from_smatrix",
    "sigma_over_mass_cm2_per_g",
]

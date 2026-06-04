"""Thermal averages for velocity-dependent annihilation rates.

Velocity convention
-------------------
The numerical Sommerfeld code and Mathematica notebook use the single-particle
center-of-mass velocity

    v = p / M,

so the relative velocity of the annihilating pair is ``v_rel = 2 v``.  If
``sigma_v(v)`` denotes ``sigma_ann * v_rel`` as a function of this
single-particle velocity, the nonrelativistic Maxwell-Boltzmann average is

    <sigma v_rel> = 4 x^(3/2) / sqrt(pi)
                    * int_0^inf dv v^2 exp(-x v^2) sigma_v(v),

with ``x = M / T``.  This normalization returns the input unchanged when
``sigma_v`` is velocity independent.
"""

from __future__ import annotations

from math import exp, pi, sqrt

from scipy.integrate import quad

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement, sommerfeld_factor_yukawa
from simp.tree_level import sigma_ann_v_tree


def _sigma_v_for_mode(
    params: ModelParams,
    v: float,
    mode: str,
    *,
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
) -> float:
    tree = sigma_ann_v_tree(params) if sigma_v_tree_input is None else sigma_v_tree_input
    if tree <= 0.0:
        raise ValueError("sigma_v_tree_input must be positive")
    if mode == "tree":
        return tree
    if mode == "standard":
        return tree * sommerfeld_factor_yukawa(params, v)
    if mode == "full":
        return tree * full_enhancement(params, v, u_override=u_override).S_full

    raise ValueError("mode must be one of 'tree', 'standard', or 'full'")


def thermal_average_sigma_v(
    params: ModelParams,
    x: float,
    mode: str = "tree",
    *,
    sigma_v_tree_input: float | None = None,
    u_override: complex | None = None,
    epsabs: float = 0.0,
    epsrel: float = 1.0e-5,
    limit: int = 100,
) -> float:
    """Thermally average ``sigma_ann * v_rel`` at ``x = M / T``.

    The integration variable is the single-particle speed ``v = p / M``.
    The relative speed is therefore ``v_rel = 2 v``.  The available modes are:

    ``"tree"``
        Tree-level annihilation rate.
    ``"standard"``
        Tree-level rate multiplied by the standard Yukawa Sommerfeld factor.
    ``"full"``
        Tree-level rate multiplied by the contact-resummed full enhancement.
    """
    if x <= 0.0:
        raise ValueError("x = M/T must be positive")
    if limit < 1:
        raise ValueError("limit must be positive")
    if mode not in {"tree", "standard", "full"}:
        raise ValueError("mode must be one of 'tree', 'standard', or 'full'")

    # Change variables y = sqrt(x) v. This keeps the Boltzmann weight stable
    # over the freeze-out range and preserves the normalized MB measure.
    inv_sqrt_x = 1.0 / sqrt(x)

    def integrand(y: float) -> float:
        if y == 0.0:
            return 0.0
        v = y * inv_sqrt_x
        return y**2 * exp(-(y**2)) * _sigma_v_for_mode(
            params,
            v,
            mode,
            sigma_v_tree_input=sigma_v_tree_input,
            u_override=u_override,
        )

    integral, _ = quad(
        integrand,
        0.0,
        float("inf"),
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )
    return 4.0 * integral / sqrt(pi)

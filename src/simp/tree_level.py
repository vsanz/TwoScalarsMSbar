"""Tree-level annihilation rates."""

from math import pi, sqrt

import numpy as np

from simp.parameters import ModelParams


def amplitude_chi_chi_to_phi_phi_tree(params: ModelParams, cos_theta: float) -> float:
    """Tree-level threshold amplitude for chi chi -> phi phi.

    The terms are, in order, the contact interaction, t/u-channel chi exchange,
    and s-channel phi exchange.  At threshold the amplitude is independent of
    ``cos_theta``, but retaining the angular argument keeps the formula aligned
    with the differential-rate calculation.
    """
    r = params.r
    m_squared = params.M**2
    s = 4.0 * m_squared
    t = m_squared * (r**2 - 1.0)
    u = t

    return (
        4.0 * params.lambda_m
        + 4.0
        * params.kappa**2
        * (1.0 / (t - m_squared) + 1.0 / (u - m_squared))
        + 12.0 * params.kappa * params.lambda_3 / (s - params.mphi**2)
    )


def sigma_ann_v_tree_amplitude(params: ModelParams, n_angles: int = 64) -> float:
    """Tree-level sigma_ann * v from numerical angular integration."""
    return sigma_ann_v_tree_numeric(params, n_points=n_angles)


def sigma_ann_v_tree_numeric(params: ModelParams, *, n_points: int = 400) -> float:
    """Threshold sigma_ann * v_rel from the amplitude-level expression.

    Conventions:
    - ``v`` is the single-particle nonrelativistic velocity ``p / M``.
    - The returned quantity is ``sigma_ann * v_rel`` with ``v_rel = 2 v``.
    - ``kappa`` and ``lambda_3`` carry one power of mass, so the amplitude
      ``A(s,t,u)`` is dimensionless and ``sigma_ann * v_rel`` has units M^-2.

    The outgoing ``phi phi`` state is identical, so the phase-space
    normalization includes a final-state symmetry factor of 1/2.
    """
    if params.r > 1.0:
        raise ValueError("chi chi -> phi phi requires mphi <= M")
    if n_points < 1:
        raise ValueError("n_points must be positive")

    nodes, weights = np.polynomial.legendre.leggauss(n_points)
    integral = sum(
        weight * amplitude_chi_chi_to_phi_phi_tree(params, node) ** 2
        for node, weight in zip(nodes, weights)
    )

    return sqrt(1.0 - params.r**2) * integral / (128.0 * pi * params.M**2)


def sigma_ann_v_tree_compact(params: ModelParams) -> float:
    """Compact threshold formula for tree-level sigma_ann * v.

    The bracketed amplitude is dimensionless for kappa and lambda_3 carrying
    one power of mass, so the result has units of M^-2.
    """
    if params.r > 1.0:
        raise ValueError("chi chi -> phi phi requires mphi <= M")

    r = params.r
    m_squared = params.M**2
    amplitude = (
        params.lambda_m
        + 2.0 * params.kappa**2 / (m_squared * (r**2 - 2.0))
        - 3.0 * params.kappa * params.lambda_3 / (m_squared * (r**2 - 4.0))
    )

    return sqrt(1.0 - r**2) * amplitude**2 / (4.0 * pi * m_squared)


def sigma_ann_v_tree(params: ModelParams) -> float:
    """Tree-level annihilation cross section times relative velocity."""
    return sigma_ann_v_tree_numeric(params)

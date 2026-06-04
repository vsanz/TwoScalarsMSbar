"""Helpers for universal non-relativistic scans."""

from __future__ import annotations

from math import pi, sqrt

from simp.parameters import ModelParams

GEV2_TO_CM3_S = 0.389379338e-27 * 2.99792458e10
CM3_S_TO_GEV2 = 1.0 / GEV2_TO_CM3_S


def sigma_v_from_cm3_s(rate_cm3_s: float) -> float:
    """Convert ``sigma v`` from ``cm^3/s`` to ``GeV^-2``."""
    if rate_cm3_s <= 0.0:
        raise ValueError("rate_cm3_s must be positive")
    return rate_cm3_s * CM3_S_TO_GEV2


def sigma_canonical_geV2(rate_cm3_s: float = 3.0e-26) -> float:
    """Canonical thermal relic rate in natural units."""
    return sigma_v_from_cm3_s(rate_cm3_s)


def model_params_from_alpha(
    M: float,
    mphi: float,
    alpha: float,
    *,
    mu: float | None = None,
) -> ModelParams:
    """Build ``ModelParams`` with Yukawa strength fixed directly by ``alpha``."""
    if M <= 0.0:
        raise ValueError("M must be positive")
    if mphi < 0.0:
        raise ValueError("mphi must be non-negative")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")

    return ModelParams(
        M=M,
        mphi=mphi,
        kappa=M * sqrt(4.0 * pi * alpha),
        lambda_h=0.0,
        lambda_m=0.0,
        lambda_3=0.0,
        mu=M if mu is None else mu,
    )

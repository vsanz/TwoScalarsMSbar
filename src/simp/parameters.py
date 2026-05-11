"""Model parameters and simple derived kinematic quantities."""

from dataclasses import dataclass
from math import pi


@dataclass(frozen=True)
class ModelParams:
    """Input parameters for the scalar dark matter model."""

    M: float
    mphi: float
    kappa: float
    lambda_h: float
    lambda_m: float
    lambda_3: float
    mu: float

    @property
    def r(self) -> float:
        """Mediator-to-dark-matter mass ratio."""
        return self.mphi / self.M

    @property
    def alpha(self) -> float:
        """Yukawa coupling strength kappa^2 / (4 pi M^2)."""
        return self.kappa**2 / (4.0 * pi * self.M**2)

    def vrel_from_v(self, v: float) -> float:
        """Convert single-particle speed to relative velocity."""
        return 2.0 * v

    def E_from_v(self, v: float) -> float:
        """Nonrelativistic center-of-mass energy above threshold."""
        return self.M * v**2

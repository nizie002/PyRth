"""Keep a fitted physical ladder and its equivalent positive Foster spectrum together."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd

from . import Float64Array


@dataclass(frozen=True, slots=True)
class IdentifiedNetwork:
    """A positive spectrum with optional source-to-sink Cauer elements."""

    tau: Float64Array
    mass: Float64Array
    choice: str
    converged: bool
    evaluations: int
    resistance: Float64Array | None = None
    capacitance: Float64Array | None = None
    taper_radius_ratio: float | None = None


def cauer_modes(
    resistance: Float64Array, capacitance: Float64Array,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Return increasing decay rates, thermal eigenvectors and signed modal amplitudes.

    H is the temperature difference across each link in energy coordinates.
    H.T @ H is the symmetric heat operator. Projecting sqrt(R) onto the left
    singular vectors avoids dividing small port components by small rates.
    """
    r, c = resistance, capacitance
    if (r.ndim != 1 or r.shape != c.shape or not len(r)
            or not np.isfinite(r).all() or not np.isfinite(c).all()
            or np.any(r <= 0) or np.any(c <= 0)):
        raise ValueError("A Cauer ladder requires matched, finite positive R and C vectors.")
    root_r, root_c = np.sqrt(r), np.sqrt(c)
    h = np.diag(1 / (root_r * root_c)) - np.diag(1 / (root_r[:-1] * root_c[1:]), 1)
    if not np.isfinite(h).all():
        raise ValueError("Cauer time scales exceed floating-point range.")
    left, singular, right_t = svd(h, lapack_driver="gesvd", check_finite=False)
    return singular[::-1] ** 2, right_t[::-1].T, left[:, ::-1].T @ root_r


def from_cauer(
    resistance: Float64Array, capacitance: Float64Array, *,
    choice: str, converged: bool, evaluations: int,
) -> IdentifiedNetwork:
    """Export a Cauer fit once. Retain the original ladder for structure analysis."""
    rates, _, projection = cauer_modes(resistance, capacitance)
    mass = projection[::-1] ** 2
    tau = 1 / rates[::-1]
    if (not np.isfinite(tau).all() or np.any(tau <= 0)
            or not np.isclose(mass.sum(), resistance.sum(), rtol=1e-11, atol=0.)):
        raise ValueError("Cauer spectral export failed the time-scale or total resistance check.")
    active = mass > 0
    return IdentifiedNetwork(tau[active], mass[active], choice, converged, evaluations,
                             resistance, capacitance)

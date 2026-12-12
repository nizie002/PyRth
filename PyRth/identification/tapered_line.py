"""One diffusion line whose radius varies linearly from source to fixed sink.

R and C always describe the entire path. Varying the radius ratio redistributes
resistance and heat storage while keeping those two totals fixed.
"""

import numpy as np

from ..transient_engine import _STEP_CONTOUR
from . import Float64Array as Array


def step_and_sensitivities(log_time: Array, parameters: Array) -> Array:
    """Return columns for the step and its derivatives in log R, log C, log g.

    With radius ratio g = outlet / inlet and f = tanh(z)/z, the input
    impedance is R*g*f / (1 + (g-1)*f). Invert it with the same step
    contour used for uniform lines. One evaluation supplies the full
    Jacobian for fitting, without finite differences in the optimizer.
    """
    resistance, capacity, g = np.exp(parameters)
    nodes, weights = _STEP_CONTOUR
    s = np.exp(-log_time[:, None]) * nodes
    shape = g + 1 + 1/g
    z = np.sqrt(s * (3 * resistance * capacity / shape))
    h = np.tanh(z)
    f = h / z
    denominator = 1 + (g - 1) * f
    factor = resistance * g / denominator
    impedance = factor * f

    # d f / d ln z = sech(z)^2 - f. R and C each enter z through
    # a square root. Varying g also changes the factor in front of f.
    by_log_z = factor * (1 - h*h - f) / denominator
    by_log_g = impedance * (1 - f) / denominator - .5 * (g - 1/g) / shape * by_log_z
    level = (impedance @ weights).real
    by_log_c = .5 * (by_log_z @ weights).real
    return np.column_stack((level, level + by_log_c, by_log_c, (by_log_g @ weights).real))


def cell_totals(edges: Array, resistance: float, capacity: float, ratio: float) -> tuple[Array, Array]:
    """Integrate inverse area and area on each interval of the unit length."""
    radius = 1 + (ratio - 1) * edges
    left, right = radius[:-1], radius[1:]
    width = np.diff(edges)
    r = resistance * ratio * width / (left * right)
    c = capacity * width * (left**2 + left*right + right**2) / (1 + ratio + ratio**2)
    return r, c

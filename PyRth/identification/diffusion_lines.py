"""Fit continuous diffusion lines and build a Cauer ladder for a selected line."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import OptimizeResult, least_squares

from ..transient_engine import rc_line_response
from . import Float64Array as Array
from . import tapered_line
from .network import IdentifiedNetwork, from_cauer


def _sections(parameters: Array) -> tuple[Array, Array, Array]:
    """Map totals, interface position and density contrast to R, C and log sensitivities."""
    resistance, capacity = np.exp(parameters[:2])
    if len(parameters) == 2:
        return np.array([resistance]), np.array([capacity]), np.eye(2)

    site, contrast = parameters[2:]
    width = np.array([site, 1 - site])
    weights = width * np.exp([0., contrast])
    fraction = weights / weights.sum()
    # The normalized capacities always sum to C. Subtract the derivative
    # of log(sum(weights)) from each log weight to account for this.
    position = np.array([1., -1.]) / width
    density = np.array([0., 1.])
    transform = np.eye(2).repeat(2, axis=0)
    geometry = np.column_stack((position, np.zeros(2)))
    capacity_geometry = np.column_stack((position - fraction @ position, density - fraction @ density))
    jacobian = np.column_stack((transform, np.vstack((geometry, capacity_geometry))))
    return resistance * width, capacity * fraction, jacobian


def _line_values(log_time: Array, parameters: Array) -> Array:
    r, c, transform = _sections(parameters)
    level, _, jacobian = rc_line_response(log_time, r, c, jacobian=True)
    return np.column_stack((level, jacobian @ transform))


def fit_lines(time: Array, y: Array) -> dict[str, OptimizeResult]:
    """Fit the nested lines by interpolating both step and sensitivities to native times."""
    x = np.log(time)
    grid = np.linspace(x[0], x[-1], 161)

    def solve(
        start: Array, lower: Array, upper: Array, limit: int,
        response: Callable[[Array, Array], Array] = _line_values,
    ) -> OptimizeResult:
        state: tuple[Array, Array] | None = None

        def residual(parameters: Array) -> Array:
            nonlocal state
            values = CubicSpline(grid, response(grid, parameters))(x)
            state = parameters.copy(), values
            return values[:, 0] - y

        def jacobian(parameters: Array) -> Array:
            if state is None or not np.array_equal(state[0], parameters):
                residual(parameters)
            assert state is not None
            return state[1][:, 1:]

        return least_squares(
            residual, start, jac=jacobian, bounds=(lower, upper), max_nfev=limit,
            ftol=1e-7, xtol=1e-7, gtol=1e-9,
        )

    # The half-rise of a uniform RC line occurs near 0.2 RC.
    groups = np.array_split(np.arange(len(y)), min(65, len(y)))
    half = min(groups, key=lambda group: abs(np.median(y[group]) - .5))
    initial = np.array([0., np.clip(np.log(5 * np.median(time[half])), -16., 3.)])
    lower, upper = np.array([-2., -17.]), np.array([2.5, 4.])
    uniform = solve(initial, lower, upper, 15)

    # At zero contrast every position gives the same uniform line. Start
    # where a contrast can best explain error left after changing R and C.
    basis, _ = np.linalg.qr(uniform.jac)
    trials = []
    for site in (.13, .30, .50, .70, .87):
        sensitivity = _line_values(grid, np.r_[uniform.x, site, 0.])[:, -1]
        v = CubicSpline(grid, sensitivity)(x)
        v -= basis @ (basis.T @ v)
        contrast = np.clip(-v @ uniform.fun / max(float(v @ v), 1e-20), -2., 2.)
        trials.append((np.linalg.norm(uniform.fun + contrast * v), site, contrast))
    _, site, contrast = min(trials)
    layered = solve(np.r_[uniform.x, site, contrast], np.r_[lower, .06, -4.], np.r_[upper, .94, 4.], 20)

    # Start with a straight path. Equal log bounds allow reciprocal changes
    # in the radius ratio, from a fivefold contraction to a fivefold expansion.
    tapered = solve(
        np.r_[initial, 0.], np.r_[lower, -np.log(5.)], np.r_[upper, np.log(5.)],
        24, tapered_line.step_and_sensitivities,
    )
    return {
        "uniform_diffusion_line": uniform,
        "two_section_diffusion_line": layered,
        "tapered_diffusion_line": tapered,
    }


def line_prediction(name: str, log_time: Array, parameters: Array) -> Array:
    """Evaluate the continuous line at the original times without interpolation."""
    response = tapered_line.step_and_sensitivities if name == "tapered_diffusion_line" else _line_values
    return response(log_time, parameters)[:, 0]


def _mesh(resistance: Array, capacity: Array, ratio: float | None = None) -> tuple[Array, Array]:
    """Discretize the fitted line into 500 Cauer cells with an isothermal far end."""
    width = resistance / resistance.sum()
    sizes = 12 + np.floor((500 - 12 * len(width)) * width).astype(int)
    sizes[0] += 500 - sizes.sum()
    lengths, cells = [], []
    for i, size in enumerate(sizes):
        edge = np.linspace(0., 1., size + 1)
        if i == 0:
            edge = edge**1.85  # Refine the mesh near the driven end.
        if ratio is None:
            r, c = resistance[i] * np.diff(edge), capacity[i] * np.diff(edge)
        else:
            r, c = tapered_line.cell_totals(edge, resistance[i], capacity[i], ratio)
        lengths.append(r)
        cells.append(c)
    # Share cell capacity equally between the nodes at its ends. The last
    # node is held at ambient temperature and stores no heat.
    c = np.concatenate(cells)
    return np.concatenate(lengths), .5 * (c + np.r_[0., c[:-1]])


def line_network(
    choice: str, selected: OptimizeResult, scale: float, duration: float, evaluations: int,
) -> IdentifiedNetwork:
    """Restore physical units and derive the equivalent Foster spectrum."""
    ratio = None
    if choice == "tapered_diffusion_line":
        ratio = float(np.exp(selected.x[2]))
        r, c, _ = _sections(selected.x[:2])
    else:
        r, c, _ = _sections(selected.x)
    resistance, capacity = _mesh(r, c, ratio)
    network = from_cauer(
        resistance * scale, capacity * (duration / scale),
        choice=choice, converged=selected.success, evaluations=evaluations,
    )
    return replace(network, taper_radius_ratio=ratio)

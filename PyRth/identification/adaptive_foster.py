"""Compare a movable positive Foster spectrum with one- and two-section RC lines."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.optimize import OptimizeResult, least_squares

from ..transient_engine import rc_line_response
from . import Float64Array as Array
from .movable_poles import fit_movable_poles
from .network import IdentifiedNetwork, from_cauer
from .response import check_trace, foster_response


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


def _line_candidates(time: Array, y: Array) -> tuple[OptimizeResult, OptimizeResult]:
    """Fit the nested lines by interpolating both step and sensitivities to native times."""
    x = np.log(time)
    grid = np.linspace(x[0], x[-1], 161)

    def solve(start: Array, lower: Array, upper: Array, limit: int) -> OptimizeResult:
        state: tuple[Array, Array] | None = None

        def residual(parameters: Array) -> Array:
            nonlocal state
            values = CubicSpline(grid, _line_values(grid, parameters))(x)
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
    return uniform, layered


def _mesh(resistance: Array, capacity: Array) -> tuple[Array, Array]:
    """Discretize the fitted line into 500 Cauer cells with an isothermal far end."""
    width = resistance / resistance.sum()
    sizes = 12 + np.floor((500 - 12 * len(width)) * width).astype(int)
    sizes[0] += 500 - sizes.sum()
    lengths, cells = [], []
    for i, size in enumerate(sizes):
        edge = np.linspace(0., 1., size + 1)
        if i == 0:
            edge = edge**1.85  # Refine the mesh near the driven end.
        dx = np.diff(edge)
        lengths.append(resistance[i] * dx)
        cells.append(capacity[i] * dx)
    # Share cell capacity equally between the nodes at its ends. The last
    # node is held at ambient temperature and stores no heat.
    c = np.concatenate(cells)
    return np.concatenate(lengths), .5 * (c + np.r_[0., c[:-1]])


def fit_adaptive_foster(time: ArrayLike, impedance: ArrayLike) -> IdentifiedNetwork:
    """Choose the lowest penalized native-step residual and return a passive network."""
    t = np.asarray(time, dtype=float)
    z = np.asarray(impedance, dtype=float)
    check_trace(t, z, 16)
    if t[0] <= 0:
        raise ValueError("Adaptive Foster fitting requires positive timestamps.")
    scale = float(np.median(z[-max(4, len(t) // 25):]))
    if scale <= 0:
        raise ValueError("Adaptive Foster fitting requires a positive terminal impedance scale.")
    poles = fit_movable_poles(t, z)
    relative_time, y = t / t[-1], z / scale
    uniform, layered = _line_candidates(relative_time, y)
    evaluations = poles.evaluations + uniform.nfev + layered.nfev
    n = len(t)

    def score(residual: Array, count: int) -> float:
        mse = float(residual @ residual) / n
        return float(n * np.log(max(mse, 1e-30)) + count * np.log(n))

    step, _ = foster_response(np.log(t), np.log(poles.tau), poles.mass)
    pole_score = score(step / scale - y, 2 * len(poles.tau))
    scores = [pole_score]
    for line in (uniform, layered):
        value = score(line.fun, len(line.x))
        if value < pole_score + np.log(n):
            # Close decisions use the continuum solution at every sample,
            # removing interpolation error from the line's score.
            value = score(_line_values(np.log(relative_time), line.x)[:, 0] - y, len(line.x))
        scores.append(value)

    choice = int(np.argmin(scores))
    if choice == 0:
        return replace(poles, evaluations=evaluations)
    selected = uniform if choice == 1 else layered
    r, c, _ = _sections(selected.x)
    resistance, capacity = _mesh(r, c)
    return from_cauer(
        resistance * scale, capacity * (t[-1] / scale),
        choice="uniform" if choice == 1 else "two_section",
        converged=selected.success, evaluations=evaluations,
    )

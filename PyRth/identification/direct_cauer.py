"""Fit graded, positive Cauer ladders directly to native step observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import OptimizeResult, least_squares

from . import Array, Float64Array
from .network import IdentifiedNetwork, cauer_modes, from_cauer


_RUNGS = 48
_CONTROLS = 10
_EDGES = np.linspace(0., 1., _RUNGS + 1) ** 1.65
_LINKS = np.diff(_EDGES)
_IDENTITY = np.eye(_CONTROLS)
_SPLINE = CubicSpline(np.linspace(0., 1., _CONTROLS), _IDENTITY, bc_type="natural")(
    (_EDGES[1:] + _EDGES[:-1]) / 2
)
_ROUGHNESS = np.vstack((
    .00015 * np.diff(_IDENTITY, axis=0),
    .0007 * np.diff(_IDENTITY, n=2, axis=0),
))
# Column j changes log density immediately after rung j.
_JUMPS = np.tri(_RUNGS, _RUNGS - 1, k=-1)
_JUMP_PENALTY = .0007
_JUMP_BOUND = 3.
_MAX_JUMPS = 2


@dataclass(frozen=True)
class _Response:
    """One forward evaluation, shared by the residual and its Jacobian."""

    rate: Float64Array
    vectors: Float64Array
    projection: Float64Array
    argument: Float64Array
    level: Float64Array
    prediction: Float64Array

    def shape_jacobian(self, basis: Float64Array) -> Float64Array:
        """Differentiate the unit-amplitude step with respect to the shape controls."""
        rate, vectors = self.rate, self.vectors
        source = self.projection * np.sqrt(rate)
        # Partial fractions of -1 / ((s + rate_i) (s + rate_j)).
        # For almost coincident rates use the symmetric double-pole limit
        # instead of subtracting two large, nearly equal residues.
        gap = rate[None, :] - rate[:, None]
        close = np.abs(gap) <= 1e-7 * np.minimum.outer(rate, rate)
        pair = np.outer(source, source)
        coupling = np.divide(2 * pair, gap, out=np.zeros_like(gap), where=~close)
        mass_jac = (vectors.T * (coupling @ vectors.T)) @ basis
        slope_jac = -(vectors.T * ((pair * close) @ vectors.T)) @ basis / rate[:, None]

        active = self.argument.shape[1]
        slope = self.argument * np.exp(-self.argument)
        return (self.level @ mass_jac[:active] + slope @ slope_jac[:active]
                + mass_jac[active:].sum(axis=0))


def _response(time: Float64Array, capacity: Float64Array, amplitude: float) -> _Response:
    rate, vectors, projection = cauer_modes(_LINKS, capacity)
    # Modes saturated before the first sample still contribute their full DC mass.
    active = int(np.searchsorted(time[0] * rate, 40.))
    argument = np.multiply.outer(time, rate[:active])
    level = -np.expm1(-argument)
    mass = projection**2
    prediction = amplitude * (level @ mass[:active] + mass[active:].sum())
    return _Response(rate, vectors, projection, argument, level, prediction)


def _initial(time: Float64Array, step: Float64Array) -> Float64Array:
    groups = np.array_split(np.arange(time.size), min(65, time.size))
    half = min(groups, key=lambda group: abs(float(np.median(step[group])) - .5))
    density = np.clip(np.log(5 * np.median(time[half])), -17.9, 5.9)
    return np.concatenate(([0.], np.full(_CONTROLS, density)))


def _solve(
    time: Float64Array, step: Float64Array, basis: Float64Array, initial: Float64Array,
) -> OptimizeResult:
    count = basis.shape[1] - _CONTROLS
    lower = np.r_[np.log(.2), np.full(_CONTROLS, -18.), np.full(count, -_JUMP_BOUND)]
    upper = np.r_[np.log(8.), np.full(_CONTROLS, 6.), np.full(count, _JUMP_BOUND)]
    penalty = np.zeros((len(_ROUGHNESS) + count, len(initial)))
    penalty[:len(_ROUGHNESS), 1:1 + _CONTROLS] = _ROUGHNESS
    penalty[len(_ROUGHNESS):, 1 + _CONTROLS:] = _JUMP_PENALTY * np.eye(count)
    scale = np.sqrt(time.size)
    state: tuple[Float64Array, _Response] | None = None

    def evaluate(params: Float64Array) -> _Response:
        nonlocal state
        if state is None or not np.array_equal(params, state[0]):
            capacity = _LINKS * np.exp(basis @ params[1:])
            state = params.copy(), _response(time, capacity, np.exp(params[0]))
        return state[1]

    def residual(params: Float64Array) -> Float64Array:
        return np.concatenate(((evaluate(params).prediction - step) / scale, penalty @ params))

    def jacobian(params: Float64Array) -> Float64Array:
        model = evaluate(params)
        shape = np.exp(params[0]) * model.shape_jacobian(basis)
        data = np.column_stack((model.prediction, shape)) / scale
        return np.vstack((data, penalty))

    result = least_squares(
        residual, initial, jac=jacobian, bounds=(lower, upper),
        max_nfev=44, ftol=2e-7, xtol=2e-7, gtol=1e-8,
    )
    if result.status < 0 or not np.isfinite(result.x).all() or not np.isfinite(result.cost):
        raise ValueError("Cauer fit did not return a finite solution.")
    return result


def _best_jump(
    time: Float64Array, basis: Float64Array, fit: OptimizeResult, sites: list[int],
) -> int:
    """Rank all unused edges by gain after refitting the current tangent model."""
    capacity = _LINKS * np.exp(basis @ fit.x[1:])
    amplitude = np.exp(fit.x[0])
    model = _response(time, capacity, amplitude)
    columns = np.zeros((len(fit.fun), _JUMPS.shape[1]))
    columns[:time.size] = amplitude * model.shape_jacobian(_JUMPS) / np.sqrt(time.size)
    # Include the smoothness penalty in the projection. A step that can
    # already be explained by changing the smooth controls earns little.
    q, _ = np.linalg.qr(fit.jac)
    columns -= q @ (q.T @ columns)
    gradient = fit.fun @ columns
    curvature = np.sum(columns**2, axis=0) + _JUMP_PENALTY**2
    size = np.clip(-gradient / curvature, -_JUMP_BOUND, _JUMP_BOUND)
    gain = -size * (2 * gradient + curvature * size)
    gain[sites] = -np.inf
    return int(np.argmax(gain))


def _fit(time: Array, impedance: Array, max_jumps: int) -> IdentifiedNetwork:
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(impedance, dtype=np.float64)
    if (t.ndim != 1 or t.shape != y.shape or t.size < 8 or not np.isfinite(t).all()
            or not np.isfinite(y).all() or t[0] <= 0 or np.any(np.diff(t) <= 0)):
        raise ValueError("Expected at least eight increasing positive times and matched finite levels.")
    time_scale = float(t[-1])
    resistance_scale = float(np.median(y[-max(4, t.size // 25):]))
    if resistance_scale <= 0:
        raise ValueError("Expected positive impedance scale near the record end.")
    t = t / time_scale
    y = y / resistance_scale

    basis = _SPLINE
    fit = _solve(t, y, basis, _initial(t, y))
    evaluations = fit.nfev
    sites: list[int] = []
    for _ in range(max_jumps):
        # Charge for searching the mesh, and prevent tiny discrepancies in
        # a nearly exact or noise-free fit from paying for another jump.
        mse = float(fit.fun[:t.size] @ fit.fun[:t.size])
        threshold = max(.00015**2, 2 * np.log(t.size * (_RUNGS - 1)) * mse / t.size)
        if mse <= threshold:
            break
        site = _best_jump(t, basis, fit, sites)
        extended = np.column_stack((basis, _JUMPS[:, site]))
        trial = _solve(t, y, extended, np.r_[fit.x, 0.])
        evaluations += trial.nfev
        improvement = mse - trial.fun[:t.size] @ trial.fun[:t.size]
        if min(improvement, 2 * (fit.cost - trial.cost)) <= threshold:
            break
        sites.append(site)
        fit, basis = trial, extended

    total = resistance_scale * np.exp(fit.x[0])
    capacity = _LINKS * np.exp(basis @ fit.x[1:])
    return from_cauer(
        total * _LINKS, time_scale / total * capacity,
        choice="generalized_cauer" if sites else "smooth_cauer",
        converged=bool(fit.success), evaluations=int(evaluations),
    )


def fit_smooth_cauer(time: Array, impedance: Array) -> IdentifiedNetwork:
    """Fit total resistance and ten controls of a smooth log capacity density."""
    return _fit(time, impedance, max_jumps=0)


def fit_generalized_cauer(time: Array, impedance: Array) -> IdentifiedNetwork:
    """Experimentally extend the smooth fit by up to two data-selected jumps."""
    return _fit(time, impedance, max_jumps=_MAX_JUMPS)

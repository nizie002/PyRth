"""Select continuous Foster time constants from a native thermal step."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, nnls

from . import Float64Array as Array
from .network import IdentifiedNetwork
from .response import step_kernels

_SCAN_SIZE = 97
_MAX_ORDER = 8
_THRESHOLD = -NormalDist().inv_cdf(.01 / (_SCAN_SIZE * _MAX_ORDER))
_MIN_MASS = 1e-8
_MIN_SEPARATION = .025


@dataclass(frozen=True)
class _Spectrum:
    poles: Array
    mass: Array
    residual: Array
    converged: bool = True

    @property
    def loss(self) -> float:
        return float(self.residual @ self.residual)

    @property
    def distinct(self) -> bool:
        return bool(np.all(self.mass > _MIN_MASS)
                    and np.all(np.diff(np.sort(self.poles)) > _MIN_SEPARATION))

    def retained(self) -> Array:
        order = np.argsort(self.poles)
        keep = order[self.mass[order] > _MIN_MASS]
        if not len(keep):
            raise RuntimeError("All positive Foster modes collapsed during the refit.")
        return self.poles[keep]


@dataclass
class _Profile:
    """Profile nonnegative amplitudes as a function of relative log times."""

    x: Array
    target: Array
    weight: Array
    bounds: tuple[float, float]
    evaluations: int = 0

    def fixed(self, poles: Array) -> tuple[_Spectrum, Array, Array]:
        step, slope = step_kernels(self.x, poles)
        design = step * self.weight[:, None]
        mass, _ = nnls(design, self.target, maxiter=500)
        spec = _Spectrum(poles.copy(), mass, design @ mass - self.target)
        return spec, design, -slope * self.weight[:, None]

    def solve(self, start: Array, limit: int) -> _Spectrum:
        state: tuple[_Spectrum, Array, Array] | None = None

        def residual(poles: Array) -> Array:
            nonlocal state
            state = self.fixed(poles)
            return state[0].residual

        def jacobian(poles: Array) -> Array:
            if state is None or not np.array_equal(state[0].poles, poles):
                residual(poles)
            assert state is not None
            spec, design, derivative = state
            jac = derivative * spec.mass
            active = spec.mass > 0
            if np.any(active):
                u, singular, vt = np.linalg.svd(design[:, active], full_matrices=False)
                keep = singular > singular[0] * 1e-11
                basis = u[:, keep]
                # Differentiate the active normal equations, including the
                # residual term when the step is not fitted exactly.
                jac -= basis @ (basis.T @ jac)
                jac[:, active] -= ((basis / singular[keep]) @ vt[keep]) * (
                    derivative[:, active].T @ spec.residual
                )
            return jac

        result = least_squares(
            residual, start, jac=jacobian, bounds=self.bounds, max_nfev=limit,
            x_scale="jac", ftol=2e-10, xtol=2e-10, gtol=2e-13,
        )
        self.evaluations += result.nfev
        if state is None or not np.array_equal(state[0].poles, result.x):
            residual(result.x)
        assert state is not None
        spec = state[0]
        return _Spectrum(spec.poles, spec.mass, spec.residual, result.success)


def _noise_weights(time: Array, y: Array) -> tuple[float, Array]:
    """Estimate noise from local linear contrasts and reduce the weight of spikes."""
    fraction = (time[1:-1] - time[:-2]) / (time[2:] - time[:-2])
    departure = y[1:-1] - ((1 - fraction) * y[:-2] + fraction * y[2:])
    contrast = departure / np.sqrt(1 + fraction**2 + (1 - fraction)**2)
    sigma = max(1e-10, float(np.median(np.abs(contrast - np.median(contrast)))) / .67448975)
    exterior = np.maximum(y[1:-1] - np.maximum(y[:-2], y[2:]), np.minimum(y[:-2], y[2:]) - y[1:-1])
    weight = np.ones_like(y)
    weight[1:-1] = (6 * sigma) / np.maximum(6 * sigma, exterior)
    return sigma, weight


def _starts(
    profile: _Profile, current: _Spectrum, grid: Array, columns: Array, norms: Array,
) -> list[Array]:
    """Propose one residual peak and the best local split of an existing pole."""
    norm_sq = norms
    allowed = np.ones(len(grid), dtype=bool)
    if len(current.poles):
        level, _ = step_kernels(profile.x, current.poles)
        basis, _ = np.linalg.qr(level * profile.weight[:, None], mode="reduced")
        norm_sq = norms - np.sum((basis.T @ columns)**2, axis=0)
        allowed = np.min(np.abs(grid[:, None] - current.poles), axis=1) > .12
    allowed &= norm_sq > 1e-9 * norms
    gain = np.maximum(0, -current.residual @ columns)**2 / np.maximum(norm_sq, 1e-30)
    gain[~allowed] = 0
    starts = []
    if np.max(gain) > 0:
        starts.append(np.r_[current.poles, grid[np.argmax(gain)]])

    best_split = None
    best_loss = np.inf
    for location, pole in enumerate(current.poles):
        for half_width in (.15, .42):
            # Before refitting, equal child masses preserve the initial slope.
            children = pole + np.log(np.cosh(half_width)) + np.array([-half_width, half_width])
            if children[0] <= grid[0] or children[1] >= grid[-1]:
                continue
            poles = np.r_[np.delete(current.poles, location), children]
            if np.any(np.diff(np.sort(poles)) <= _MIN_SEPARATION):
                continue
            trial, _, _ = profile.fixed(poles)
            if trial.distinct and trial.loss < best_loss:
                best_split, best_loss = poles, trial.loss
    if best_split is not None:
        starts.append(best_split)
    return starts


def _held_blocks(size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Withhold one short interior block per group, always retaining both endpoints."""
    group_size = min(80, max(5, size // 20))
    groups = np.arange(0, size - group_size + 1, group_size)
    each = max(1, group_size // 5)
    rng = np.random.default_rng(763182)
    start = groups + rng.integers(1, group_size - each, size=len(groups))
    return (start[:, None] + np.arange(each)).ravel(), np.repeat(np.arange(len(groups)), each)


def _search(time: Array, y: Array) -> tuple[Array, int]:
    """Choose an order by predictive improvement, then polish on all observations."""
    x = np.log(time)
    pivot = x[-1]
    x -= pivot
    bounds = (float(x[0] - .7), .7)
    grid = np.linspace(*bounds, _SCAN_SIZE)
    held, blocks = _held_blocks(len(x))
    train = np.ones(len(x), dtype=bool)
    train[held] = False
    sigma, weight = _noise_weights(time[train], y[train])
    profile = _Profile(x[train], y[train] * weight, weight, bounds)
    columns = step_kernels(profile.x, grid)[0] * weight[:, None]
    norms = np.sum(columns**2, axis=0)

    def held_loss(spectrum: _Spectrum) -> Array:
        error = np.abs(step_kernels(x[held], spectrum.poles)[0] @ spectrum.mass - y[held])
        central = np.minimum(error, 4 * sigma)
        return central**2 + 8 * sigma * (error - central)

    current = _Spectrum(np.empty(0), np.empty(0), -profile.target)
    loss = held_loss(current)
    penalty = (2 * np.log(train.sum()) + 2 * np.log(_SCAN_SIZE)) * sigma**2
    for _ in range(min(_MAX_ORDER, (int(train.sum()) - 1) // 3)):
        best_loss = current.loss - penalty
        winner = None
        for start in _starts(profile, current, grid, columns, norms):
            trial = profile.solve(start, 17)
            if trial.loss >= best_loss or not trial.distinct:
                continue
            trial_loss = held_loss(trial)
            gains = np.bincount(blocks, weights=loss - trial_loss)
            if gains.mean() > gains.std(ddof=1) / np.sqrt(len(gains)):
                winner, best_loss = (trial, trial_loss), trial.loss
        if winner is None:
            break
        current, loss = winner

    if not len(current.poles):
        raise RuntimeError("No positive Foster mode passed the training and held-residual checks.")
    _, weight = _noise_weights(time, y)
    full = _Profile(x, y * weight, weight, bounds)
    polished = full.solve(current.poles, 32)
    if not polished.distinct:
        polished, _, _ = full.fixed(current.poles)
    return np.exp(polished.retained() + pivot), profile.evaluations + full.evaluations


def _challenge(profile: _Profile, model: _Spectrum, sigma: float) -> _Spectrum:
    """Test one extra pole after projecting out changes to fitted heights and locations."""
    grid = np.linspace(*profile.bounds, _SCAN_SIZE)
    step, slope = step_kernels(profile.x, model.poles)
    basis, s, _ = np.linalg.svd(np.column_stack((step, -slope * model.mass)), full_matrices=False)
    basis = basis[:, s > s[0] * 1e-10]
    columns = step_kernels(profile.x, grid)[0]
    projected = columns - basis @ (basis.T @ columns)
    norm = np.linalg.norm(projected, axis=0)
    valid = norm > 1e-8 * np.linalg.norm(columns, axis=0)
    score = np.full(len(grid), -np.inf)
    score[valid] = -(model.residual @ projected[:, valid]) / (sigma * norm[valid])
    peak = np.argmax(score)
    if score[peak] > _THRESHOLD:
        alt = profile.solve(np.r_[model.poles, grid[peak]], 56)
        if alt.distinct and model.loss - alt.loss > (_THRESHOLD * sigma)**2:
            return alt
    return model


def fit_movable_poles(time: Array, impedance: Array) -> IdentifiedNetwork:
    """Refit without weights, remove redundant modes and check the remaining residual."""
    scale = np.max(np.abs(impedance))
    y = impedance / scale
    initial, evaluations = _search(time, y)
    x = np.log(time / time[-1])
    bounds = (float(x[0] - .7), .7)
    profile = _Profile(x, y, np.ones_like(y), bounds)
    sigma = max(_noise_weights(time, y)[0], 1e-8)
    # The round trip from bounded log locations to seconds and back can
    # move an endpoint by a few ulps outside the optimizer's feasible set.
    start = np.clip(np.log(initial / time[-1]), *bounds)
    current = profile.solve(start, 56)
    while len(current.poles) > 1:
        reduced = min(
            (profile.solve(np.delete(current.poles, j), 48) for j in range(len(current.poles))),
            key=lambda trial: trial.loss,
        )
        if reduced.loss - current.loss > (_THRESHOLD * sigma)**2:
            break
        current = reduced
    if len(current.poles) < _MAX_ORDER:
        current = _challenge(profile, current, sigma)

    order = np.argsort(current.poles)
    keep = order[current.mass[order] > _MIN_MASS]
    if not len(keep):
        raise RuntimeError("No positive Foster modes remain after the residual check.")
    return IdentifiedNetwork(
        np.exp(current.poles[keep]) * time[-1], current.mass[keep] * scale,
        choice="movable_foster_poles", converged=current.converged, evaluations=evaluations + profile.evaluations,
    )

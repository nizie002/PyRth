"""Positive Foster fits and analytic unit-step response evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, lsq_linear, nnls

from ._derivative import Array, Float64Array


@dataclass(frozen=True)
class FosterFit:
    log_tau: Float64Array
    resistance: Float64Array
    offset: float = 0.0
    evaluations: int | None = None
    converged: bool | None = None
    seed_grid_size: int | None = None


def step_kernels(log_time: Array, log_tau: Array) -> tuple[Float64Array, Float64Array]:
    """Evaluate the unit step and its log-time derivative for each Foster pole."""
    log_ratio = np.subtract.outer(log_time, log_tau)
    ratio = np.exp(np.minimum(log_ratio, 7.0))
    return -np.expm1(-ratio), ratio * np.exp(-ratio)


def foster_response(
    log_time: Array, log_tau: Array, resistance: Array,
) -> tuple[Float64Array, Float64Array]:
    """Evaluate the physical response of a Foster spectrum in bounded blocks."""
    step = np.empty(len(log_time))
    slope = np.empty(len(log_time))
    block = max(1, 250_000 // max(1, len(log_tau)))
    for first in range(0, len(log_time), block):
        last = first + block
        level, derivative = step_kernels(log_time[first:last], log_tau)
        step[first:last] = level @ resistance
        slope[first:last] = derivative @ resistance
    return step, slope


def check_trace(x: Array, y: Array, minimum: int, *, allow_repeated: bool = False) -> None:
    requirement = "ordered times spanning more than one timestamp" if allow_repeated else "strictly increasing times"
    message = f"Step fitting requires at least {minimum} finite, {requirement} and matched observations."
    if (
        x.ndim != 1 or x.shape != y.shape or len(x) < minimum
        or not np.isfinite(x).all() or not np.isfinite(y).all()
    ):
        raise ValueError(message)
    if x[0] == x[-1] or np.any(x[1:] < x[:-1] if allow_repeated else x[1:] <= x[:-1]):
        raise ValueError(message)


def ridge_fit(
    x: Array, y: Array, penalty: float, weighted: bool, *, fit_offset: bool = True,
    bound_to_window: bool = False,
) -> FosterFit:
    """Fit a nonnegative spectrum with an optional constant measurement level."""
    check_trace(x, y, 3, allow_repeated=True)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("ridge_penalty must be finite and positive.")
    low, high = x[0] - 1.0, x[-1] + 1.0
    count = int(np.clip(np.ceil((high - low) / .12) + 1, 20, 320))
    log_tau = np.linspace(low, high, count)
    if bound_to_window:
        log_tau = np.r_[log_tau[log_tau < x[-1]], x[-1]]
        count = len(log_tau)
    y_mean = y.mean() if fit_offset else 0.0
    normalizer = np.sqrt(len(x))
    block = max(1, 250_000 // count)

    if len(x) * count <= 2_000_000:
        step, _ = step_kernels(x, log_tau)
        column_mean = step.mean(axis=0)
        design = (step - (column_mean if fit_offset else 0.0)) / normalizer
        target = (y - y_mean) / normalizer
    else:
        column_sum = np.zeros(count)
        if fit_offset or weighted:
            for start in range(0, len(x), block):
                values, _ = step_kernels(x[start:start + block], log_tau)
                column_sum += values.sum(axis=0)
        column_mean = column_sum / len(x)
        center = column_mean if fit_offset else 0.0
        # Preserve the data residual norm without keeping the full design in memory.
        factor = np.empty((0, count + 1))
        for start in range(0, len(x), block):
            end = start + block
            values, _ = step_kernels(x[start:end], log_tau)
            rows = np.column_stack(((values - center) / normalizer, (y[start:end] - y_mean) / normalizer))
            factor = np.linalg.qr(np.vstack((factor, rows)), mode="r")
        design, target = factor[:, :-1], factor[:, -1]

    observable = np.linalg.norm(design, axis=0)
    if weighted and not fit_offset:
        # Retain the original weighting by variation, even when fitting absolute levels.
        observable = np.sqrt(np.maximum(observable**2 - column_mean**2, 0.0))
    regularizer = ridge_regularizer(penalty, weighted, observable)
    design = np.vstack((design, np.diag(regularizer)))
    target = np.r_[target, np.zeros(count)]
    resistance, _ = nnls(design, target, maxiter=10 * count)
    offset = float(y_mean - column_mean @ resistance) if fit_offset else 0.0
    return FosterFit(log_tau, resistance, offset)


def ridge_regularizer(penalty: float, weighted: bool, observable: Float64Array) -> Float64Array:
    if weighted:
        return penalty * (1 + 4 * np.maximum(.3 / np.maximum(observable, .03) - 1, 0))
    return np.full_like(observable, penalty)


def compact_bounds(x: Array) -> tuple[float, float]:
    return float(max(np.log(5e-7), x[0] - x[-1] - 1)), .7


def compact_fit(x: Array, y: Array, count: int) -> FosterFit:
    """Fit a small positive Foster network by profiled, bounded multistart."""
    check_trace(x, y, 3)
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 1 <= count <= 12:
        raise ValueError("compact_order must be an integer from 1 to 12.")
    scale = abs(float(np.median(y[-5:])))
    if scale == 0:
        raise ValueError("Compact Foster fitting requires a positive impedance scale.")
    signal = y / scale
    relative_time = x - x[-1]
    low, high = compact_bounds(x)
    ceiling = 2.
    budget = 180

    def amplitudes(design: Float64Array) -> Float64Array:
        resistance, _ = nnls(design, signal, maxiter=500)
        if np.any(resistance > ceiling):
            resistance = lsq_linear(
                design, signal, bounds=(0, ceiling), method="bvls", tol=1e-10
            ).x
        return resistance

    def profile(start: Float64Array, evaluations: int) -> tuple[float, Float64Array, Float64Array, int, bool]:
        def residual(log_tau: Float64Array) -> Float64Array:
            nonlocal state
            design, slopes = step_kernels(relative_time, log_tau)
            resistance = amplitudes(design)
            error = design @ resistance - signal
            state = (log_tau.copy(), design, slopes, resistance, error)
            return error

        def jacobian(log_tau: Float64Array) -> Float64Array:
            if state is None or not np.array_equal(state[0], log_tau):
                residual(log_tau)
            assert state is not None
            _, design, slope, resistance, error = state
            derivative = -slope
            jac = derivative * resistance
            active = (resistance > 1e-9) & (resistance < ceiling - 1e-9)
            if np.any(active):
                u, s, v = np.linalg.svd(design[:, active], full_matrices=False)
                keep = s > max(s[0] * 1e-10, 1e-14)
                u = u[:, keep]
                jac -= u @ (u.T @ jac)
                jac[:, active] -= ((u / s[keep]) @ v[keep]) * (derivative[:, active].T @ error)
            return jac

        state: tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array] | None = None
        fit = least_squares(
            residual, start, jac=jacobian, bounds=(low, high), max_nfev=evaluations,
            ftol=2e-8, xtol=2e-8, gtol=2e-8,
        )
        log_tau = np.asarray(fit.x, dtype=float)
        if state is None or not np.array_equal(state[0], log_tau):
            residual(log_tau)
        assert state is not None
        return float(2 * fit.cost), log_tau, state[3], int(fit.nfev), bool(fit.success)

    rng = np.random.default_rng([1387, count, 23])
    starts = [np.linspace(low, high, count)]
    for _ in range(2):
        starts.append(low + (high - low) * (np.arange(count) + rng.random(count)) / count)
    trials = [profile(start, budget // 4) for start in starts]
    best = min(trials, key=lambda trial: trial[0])
    used = sum(trial[3] for trial in trials)
    polished = profile(best[1], budget - used)
    _, log_tau, resistance, _, converged = min(best, polished, key=lambda trial: trial[0])
    order = np.argsort(log_tau)
    return FosterFit(log_tau[order] + x[-1], resistance[order] * scale,
                     evaluations=used + polished[3], converged=converged)

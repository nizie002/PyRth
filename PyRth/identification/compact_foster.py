"""Small positive network fitted by variable projection and multistart."""

import numpy as np
from scipy.optimize import least_squares, lsq_linear, nnls

from . import Array, Float64Array
from .response import FosterFit, check_trace, step_kernels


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
    signal = np.asarray(y / scale, dtype=np.float64)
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
        state: tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array] | None = None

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

"""Native-time least-squares refit of a passive Foster spectrum."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

from . import Array, Float64Array
from .response import FosterFit
from .ridge import ridge_fit


MIN_SHIFT, MAX_SHIFT = -.4, .4
MIN_WIDTH, MAX_WIDTH = .02, 1.6


def bounded_refit_spectrum_grid(x: Array, count: int) -> Float64Array:
    """Provide a replica-independent axis containing every possible pole."""
    ridge_minimum = x[0] - 1.
    # A stretch can move the fastest pole farther left by at most this
    # fraction of the full seed range.
    low = ridge_minimum + MIN_SHIFT - (MAX_WIDTH - 1.) * (x[-1] - ridge_minimum)
    return np.linspace(low, x[-1], max(2, count))


def bounded_refit(
    time: Array, x: Array, y: Array, penalty: float, weighted: bool, *, fit_offset: bool,
) -> FosterFit:
    """Refit positive bands on native observations with tau <= time[-1]."""
    ridge = ridge_fit(x, y, penalty, weighted, fit_offset=fit_offset, bound_to_window=True)
    # Use the same retained ridge atoms as the Foster synthesis.
    keep = ridge.resistance >= 1e-10
    mass = ridge.resistance[keep]
    log_tau = ridge.log_tau[keep]
    if not len(mass):
        return FosterFit(
            log_tau, mass, ridge.offset, evaluations=0, converged=False,
            seed_grid_size=len(ridge.log_tau),
        )

    total = mass.sum()
    target = (y - ridge.offset) / total
    terminal_time = float(time[-1])
    log_terminal = np.log(terminal_time)
    # Use the same floating-point seed poles as the Foster-to-Cauer path.
    log_seed = np.log(np.exp(log_tau))
    starts = np.r_[0, np.flatnonzero(np.diff(log_seed) > .18) + 1]
    ends = np.r_[starts[1:] - 1, len(log_seed) - 1]
    sizes = ends - starts + 1
    group = np.repeat(np.arange(len(starts)), sizes)
    varying = np.flatnonzero(sizes > 1)
    band_mass = np.bincount(group, weights=mass)
    proportions = mass / band_mass[group]
    center = np.bincount(group, weights=proportions * log_seed)
    offset = log_seed - center[group]
    right_offset = offset[ends]
    count = len(starts)
    amplitude_start = count + len(varying)

    # Only reparameterize bands whose rightmost pole can cross the bound.
    corner_width = np.ones(count)
    corner_width[varying] = np.where(right_offset[varying] >= 0., MAX_WIDTH, MIN_WIDTH)
    affected = np.exp(center + MAX_SHIFT + corner_width * right_offset) > terminal_time
    affected_poles = affected[group]
    headroom = np.maximum(0., log_terminal - log_seed[ends])
    distance_from_right = log_seed[ends][group] - log_seed
    width_high = np.full(count, MAX_WIDTH)
    positive = affected & (right_offset > 0.)
    width_high[positive] = np.minimum(
        MAX_WIDTH, 1. + (headroom[positive] - MIN_SHIFT) / right_offset[positive]
    )
    initial_shift = np.zeros(count)
    initial_upper = np.minimum(MAX_SHIFT, headroom[affected])
    initial_shift[affected] = -MIN_SHIFT * ((MAX_SHIFT - initial_upper) / (initial_upper - MIN_SHIFT))
    initial = np.r_[initial_shift, np.ones(len(varying)), np.zeros(count)]
    lower = np.r_[np.full(count, MIN_SHIFT), np.full(len(varying), MIN_WIDTH), np.full(count - 1, -1.5), -np.inf]
    upper = np.r_[np.full(count, MAX_SHIFT), width_high[varying], np.full(count - 1, 1.5), np.inf]
    log_band_mass = np.log(band_mass)

    def unpack(
        parameters: Float64Array,
    ) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
        width = np.ones(count)
        width[varying] = parameters[count:amplitude_start]
        right = headroom + (1. - width) * right_offset
        upper_shift = np.minimum(MAX_SHIFT, right)
        span = np.maximum(0., upper_shift - MIN_SHIFT)
        shift_span = MAX_SHIFT - MIN_SHIFT
        fraction = (parameters[:count] - MIN_SHIFT) / shift_span
        shift = parameters[:count].copy()
        shift[affected] = MIN_SHIFT + fraction[affected] * span[affected]
        location = center[group] + shift[group] + width[group] * offset
        # Express bounded poles using a nonnegative distance to the end of
        # the record so exponentiation cannot produce tau > terminal_time.
        gap = np.maximum(0., right - upper_shift) + (1. - fraction) * span
        tau = np.empty_like(location)
        tau[~affected_poles] = np.exp(location[~affected_poles])
        pole_gap = gap[group] + width[group] * distance_from_right
        tau[affected_poles] = terminal_time * np.exp(-pole_gap[affected_poles])
        shares = softmax(log_band_mass + np.r_[parameters[amplitude_start:-1], 0.])
        resistance = np.exp(parameters[-1]) * shares[group] * proportions
        shift_gradient = np.where(affected, span / shift_span, 1.)
        width_gradient = np.where(affected & (right < MAX_SHIFT), -fraction * right_offset, 0.)
        return tau, resistance, shares, shift_gradient, width_gradient

    state: tuple[Float64Array, Float64Array, Float64Array] | None = None

    def evaluate(parameters: Float64Array) -> tuple[Float64Array, Float64Array]:
        nonlocal state
        if state is not None and np.array_equal(state[0], parameters):
            return state[1], state[2]
        tau, resistance, shares, shift_gradient, width_gradient = unpack(parameters)
        # Saturated columns have derivative zero. Capping the ratio here
        # avoids inf * 0 even for very wide input time ranges.
        with np.errstate(over="ignore"):
            ratio = np.minimum(time[:, None] / tau, np.exp(7.))
        kernel = -np.expm1(-ratio)
        prediction = kernel @ resistance
        pole_derivative = -ratio * np.exp(-ratio) * resistance
        d_shift = np.add.reduceat(pole_derivative, starts, axis=1)
        d_width = np.add.reduceat(pole_derivative * offset, starts, axis=1)[:, varying]
        d_width += d_shift[:, varying] * width_gradient[varying]
        band_response = np.add.reduceat(kernel * resistance, starts, axis=1)
        d_amplitude = (band_response - prediction[:, None] * shares)[:, :-1]
        jacobian = np.column_stack((d_shift * shift_gradient, d_width, d_amplitude, prediction))
        residual = prediction - target
        state = (parameters.copy(), residual, jacobian)
        return residual, jacobian

    result = least_squares(
        lambda p: evaluate(p)[0], initial, jac=lambda p: evaluate(p)[1],
        bounds=(lower, upper), max_nfev=350, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    tau, resistance, *_ = unpack(result.x)
    order = np.argsort(tau)
    # The public spectrum is stored as log time. Its published linear poles
    # must stay within the bound after the log/exp round trip as well.
    limit = np.nextafter(log_terminal, -np.inf) if np.exp(log_terminal) > terminal_time else log_terminal
    return FosterFit(
        np.minimum(np.log(tau[order]), limit), total * resistance[order], ridge.offset,
        evaluations=int(result.nfev), converged=bool(result.success),
        seed_grid_size=len(ridge.log_tau),
    )

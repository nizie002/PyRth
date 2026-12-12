"""Positive Foster fits and analytic unit-step response evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import Array, Float64Array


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

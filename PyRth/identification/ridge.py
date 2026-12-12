"""Passive ridge fitting and penalty selection for standard thermal steps."""

from dataclasses import dataclass

import numpy as np

from scipy.optimize import nnls

from . import Array, Float64Array
from .response import FosterFit, check_trace, step_kernels


@dataclass(frozen=True)
class StepSelection:
    penalty: float
    noise_fraction: float
    reason: str


def select_ridge_penalty(x: Array, y: Array) -> StepSelection:
    """Choose a ridge penalty from the observed log-time step."""
    check_trace(x, y, 3, allow_repeated=True)
    if np.any(x[1:] == x[:-1]):
        # The local noise estimate needs distinct times. The fit itself keeps
        # every observation, so repeated measurements retain their weight.
        x, start, counts = np.unique(x, return_index=True, return_counts=True)
        y = np.add.reduceat(y, start) / counts
    spacing = np.diff(x)
    signal = max(float(np.ptp(y)), np.finfo(float).tiny)
    noise_fraction = 0.0
    if len(x) >= 3:
        weight = spacing[:-1] / (spacing[:-1] + spacing[1:])
        residual = (y[1:-1] - y[:-2]) - weight * (y[2:] - y[:-2])
        residual /= np.sqrt(1 + weight**2 + (1 - weight)**2)
        noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        noise_fraction = float(noise / signal)
    penalty = .006 if noise_fraction >= .004 else .002

    if len(x) < 3:
        reason = "fewer than three distinct times for noise estimation"
    else:
        reason = "noise estimate at or above 0.4%" if penalty == .006 else "noise estimate below 0.4%"
    return StepSelection(penalty, noise_fraction, reason)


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

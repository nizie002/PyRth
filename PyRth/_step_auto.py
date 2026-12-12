"""Input-only ridge penalty selection for standard thermal steps."""

from dataclasses import dataclass

import numpy as np

from ._derivative import Array
from ._step_fit import check_trace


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

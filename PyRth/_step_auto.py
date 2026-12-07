"""Input-only ridge penalty selection for standard thermal steps."""

from dataclasses import dataclass

import numpy as np

from ._derivative import Array
from ._step_fit import check_trace


@dataclass(frozen=True)
class StepSelection:
    deconvolution: str
    derivative: str
    penalty: float
    weighted: bool
    noise_fraction: float
    points_per_decade: float
    largest_gap: float
    cadence_ratio: float
    tail_rise: float
    reason: str


def select_step_method(x: Array, y: Array) -> StepSelection:
    """Choose a ridge penalty from the observed log-time step."""
    check_trace(x, y, 3, allow_repeated=True)
    if np.any(x[1:] == x[:-1]):
        # The local noise estimate needs distinct times. The fit itself keeps
        # every observation, so repeated measurements retain their weight.
        x, start, counts = np.unique(x, return_index=True, return_counts=True)
        y = np.add.reduceat(y, start) / counts
    spacing = np.diff(x)
    width = x[-1] - x[0]
    points_per_decade = float(len(x) * np.log(10) / width)
    largest_gap = float(spacing.max())
    cadence_ratio = float(np.quantile(spacing, .90) / np.median(spacing))
    signal = max(float(np.ptp(y)), np.finfo(float).tiny)
    noise_fraction = 0.0
    if len(x) >= 3:
        weight = spacing[:-1] / (spacing[:-1] + spacing[1:])
        residual = (y[1:-1] - y[:-2]) - weight * (y[2:] - y[:-2])
        residual /= np.sqrt(1 + weight**2 + (1 - weight)**2)
        noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        noise_fraction = float(noise / signal)
    tail_rise = float((np.median(y[-min(5, len(y)):]) - np.interp(x[-1] - min(.9, .15 * width), x, y)) / signal)
    penalty = .006 if noise_fraction >= .004 else .002

    if len(x) < 3:
        reason = "fewer than three distinct times for noise estimation"
    else:
        reason = "noise estimate at or above 0.4%" if penalty == .006 else "noise estimate below 0.4%"
    return StepSelection("ridge", "analytic_foster", penalty, False, noise_fraction, points_per_decade,
                         largest_gap, cadence_ratio, tail_rise, reason)

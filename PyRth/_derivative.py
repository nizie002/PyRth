"""Typed boundary at the Python call to Numba's derivative dispatcher."""

from typing import Any, NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from . import transient_engine

Array = NDArray[np.floating[Any] | np.integer[Any]]
Float64Array = NDArray[np.float64]
KernelResult = tuple[Float64Array, Float64Array, Array, Array, Array, float]


class DerivativeResult(NamedTuple):
    smooth_impedance: Float64Array
    log_derivative: Float64Array
    interpolated_log_time: Array
    measured_grid_smooth_impedance: Array
    padded_log_time: Array
    log_time_step: float


class _DerivativeKernel(Protocol):
    def __call__(
        self,
        impedance: Array,
        log_time: Array,
        log_time_size: int,
        window_increment: float,
        minimum_window_length: float,
        maximum_window_length: float,
        minimum_window_size: int,
        min_index: int,
        expected_var: float,
        pad_factor_pre: float,
        pad_factor_after: float,
        repaired: bool = ...,
        /,
    ) -> KernelResult: ...


def differentiate(
    impedance: Array,
    log_time: Array,
    log_time_size: int,
    window_increment: float,
    minimum_window_length: float,
    maximum_window_length: float,
    minimum_window_size: int,
    min_index: int,
    expected_var: float,
    pad_factor_pre: float,
    pad_factor_after: float,
    *,
    repaired: bool = False,
) -> DerivativeResult:
    # Numba exposes the Python dispatcher without its compiled return signature.
    kernel = cast(_DerivativeKernel, transient_engine.derivative)
    args = (
        impedance,
        log_time,
        log_time_size,
        window_increment,
        minimum_window_length,
        maximum_window_length,
        minimum_window_size,
        min_index,
        expected_var,
        pad_factor_pre,
        pad_factor_after,
    )
    return DerivativeResult(*(kernel(*args, True) if repaired else kernel(*args)))

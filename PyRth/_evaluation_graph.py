"""A run-local identification, refinement and prediction plan."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from math import isfinite
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

import gmpy2
import numpy as np
from scipy.signal import fftconvolve

from ._execution import Execution as Execution, Plan as Plan
from ._model_workflows import convolve_response, linear_impulse_response, refine_identification
from ._workflow_fields import IdentificationInput, OptimizationOutput, PredictionOutput
from ._workflows import run_standard_graph
from .transient_core import StructureFunction
from .transient_defaults import EvalDefaults, StructureParameters, validate_and_merge_defaults
from .utils.perf_monitor import PerformanceMonitor

if TYPE_CHECKING:
    from ._kernel_types import RealArray
    from ._workflow_fields import FitOptions
    from ._workflows import SpectrumStage


@dataclass(frozen=True, slots=True, eq=False)
class _Snapshot:
    data: bytes
    dtype: np.dtype[np.floating[Any] | np.integer[Any]]
    shape: tuple[int, ...]

    @classmethod
    def capture(cls, array: RealArray) -> _Snapshot:
        return cls(array.tobytes(), array.dtype, array.shape)

    def array(self) -> RealArray:
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)


def _snapshot(data: RealArray, name: str) -> _Snapshot:
    if data.ndim != 2 or data.shape[1] != 2 or len(data) < 2:
        raise ValueError(f"{name} must have two columns and at least two rows")
    if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a finite real array")
    return _Snapshot.capture(data)


@dataclass(frozen=True, slots=True, eq=False)
class _ResultArray:
    _buffer: RealArray
    _external: _Snapshot | None = field(init=False, repr=False, default=None)

    @property
    def array(self) -> RealArray:
        # A NumPy read-only view alone can expose a writable ndarray via .base.
        # External readers share immutable bytes, with fresh ndarray metadata.
        external = self._external
        if external is None:
            external = _Snapshot.capture(self._buffer)
            object.__setattr__(self, "_external", external)
        return external.array()


def _readonly(array: RealArray) -> _ResultArray:
    # NumPy borrows a read-only buffer, including for strided measurement columns.
    return _ResultArray(np.asarray(memoryview(array).toreadonly()))


@dataclass(frozen=True, slots=True, eq=False)
class Identify:
    data: InitVar[RealArray]
    input_mode: Literal["impedance", "volt"] = "impedance"
    calibration_data: InitVar[RealArray | None] = None
    fit_limits: tuple[float, float] | None = None
    power_step: float = 1.0
    optical_power: float = 0.0
    grid_size: int = 250
    bayesian_steps: int = 1000
    _measurement: _Snapshot = field(init=False, repr=False)
    _calibration: _Snapshot | None = field(init=False, repr=False, default=None)

    @property
    def measurement(self) -> RealArray:
        return self._measurement.array()

    @property
    def calibration(self) -> RealArray | None:
        return None if self._calibration is None else self._calibration.array()

    def __post_init__(self, data: RealArray, calibration_data: RealArray | None) -> None:
        measurement = _snapshot(data, "measurement")
        trace = measurement.array()
        if np.any(trace[:, 0] <= 0) or np.any(trace[1:, 0] <= trace[:-1, 0]):
            raise ValueError("measurement time must be positive and strictly increasing")
        object.__setattr__(self, "_measurement", measurement)
        if self.input_mode == "volt":
            if calibration_data is None or self.fit_limits is None:
                raise ValueError("voltage identification requires calibration and fit limits")
            calibration = _snapshot(calibration_data, "calibration")
            lower, upper = self.fit_limits
            if calibration.shape[0] < 3 or not 0 < lower < upper <= trace[-1, 0]:
                raise ValueError("invalid calibration or voltage fit limits")
            object.__setattr__(self, "_calibration", calibration)
            object.__setattr__(self, "fit_limits", (lower, upper))
        elif self.input_mode != "impedance" or calibration_data is not None or self.fit_limits is not None:
            raise ValueError("invalid impedance identification options")
        if not isfinite(self.power_step) or not isfinite(self.optical_power) or (
            abs(self.power_step) <= self.optical_power
        ):
            raise ValueError("net measurement power must be positive")
        if not isinstance(self.grid_size, int) or not isinstance(self.bayesian_steps, int) or (
            self.grid_size < 2 or self.bayesian_steps < 1
        ):
            raise ValueError("invalid identification grid size or iteration count")


@dataclass(frozen=True, slots=True, eq=False)
class Optimize:
    identification: Identify
    time_range: tuple[float, float]
    grid_size: int
    contour_angle: float
    layers: int
    minimum_time: float | None = None
    initial_model: Literal["optimal_fit", "x_sampling"] = "optimal_fit"
    method: Literal["Powell", "COBYLA"] = "Powell"

    def __post_init__(self) -> None:
        start, stop = self.time_range
        if not isfinite(stop) or not 0 < start < stop or not isfinite(self.contour_angle):
            raise ValueError("invalid optimization grid or contour angle")
        object.__setattr__(self, "time_range", (start, stop))
        if not isinstance(self.grid_size, int) or not isinstance(self.layers, int) or (
            self.grid_size < 2 or self.layers < 2
        ):
            raise ValueError("optimization requires at least two grid points and layers")
        if self.minimum_time is not None and (not isfinite(self.minimum_time) or self.minimum_time <= 0):
            raise ValueError("minimum fit time must be finite and positive")
        if self.initial_model not in ("optimal_fit", "x_sampling") or self.method not in ("Powell", "COBYLA"):
            raise ValueError("invalid optimization method")


@dataclass(frozen=True, slots=True, eq=False)
class Excitation:
    data: InitVar[RealArray]
    sampling_period: float
    _power: _Snapshot = field(init=False, repr=False)

    @property
    def power(self) -> RealArray:
        return self._power.array()

    def __post_init__(self, data: RealArray) -> None:
        excitation = _snapshot(data, "power")
        power = excitation.array()
        if not 0 <= power[0, 0] or np.any(power[1:, 0] <= power[:-1, 0]):
            raise ValueError("power time must be nonnegative and strictly increasing")
        if not isfinite(self.sampling_period) or not 0 < self.sampling_period <= power[-1, 0]:
            raise ValueError("sampling period must be positive and within the power duration")
        object.__setattr__(self, "_power", excitation)


@dataclass(frozen=True, slots=True, eq=False)
class Predict:
    model: Identify | Optimize
    excitation: Excitation


type Node = Identify | Optimize | Predict


def _validate_plan(nodes: tuple[object, ...]) -> None:
    if not nodes or any(not isinstance(node, (Identify, Optimize, Predict)) for node in nodes):
        raise ValueError("plan must contain identification, optimization or prediction nodes")
    members = frozenset(nodes)
    if len(members) != len(nodes):
        raise ValueError("plan contains a duplicate node")
    for node in nodes:
        if isinstance(node, Optimize):
            if not isinstance(node.identification, Identify) or node.identification not in members:
                raise ValueError("optimization requires an identification node in this plan")
            if node.minimum_time is not None and node.minimum_time > node.identification.measurement[-2, 0]:
                raise ValueError("optimization fit window requires at least two measured points")
        if isinstance(node, Predict) and (
            not isinstance(node.model, (Identify, Optimize)) or node.model not in members
            or not isinstance(node.excitation, Excitation)
        ):
            raise ValueError("prediction requires a model node in this plan and an excitation")

@dataclass(frozen=True, slots=True, eq=False)
class LogResponse:
    log_time: _ResultArray
    derivative: _ResultArray


@dataclass(frozen=True, slots=True, eq=False)
class Identification:
    source: Identify
    time: _ResultArray
    log_time: _ResultArray
    impedance: _ResultArray
    int_cau_res: _ResultArray
    int_cau_cap: _ResultArray
    time_spec: _ResultArray
    response: LogResponse
    spectrum_log_time: _ResultArray
    native_response: bool
    step_offset: float


@dataclass(frozen=True, slots=True, eq=False)
class Fit:
    source: Optimize
    identification: Identification
    response: LogResponse
    impedance: _ResultArray
    resistances: _ResultArray
    capacitances: _ResultArray


@dataclass(frozen=True, slots=True, eq=False)
class Temperatures:
    source: Predict
    model: Identification | Fit
    excitation: Excitation
    time: _ResultArray
    temperature: _ResultArray


def _identify(node: Identify) -> Identification:
    lower, upper = node.fit_limits if node.fit_limits is not None else (None, None)
    parameters = validate_and_merge_defaults({
        "input_mode": node.input_mode,
        "lower_fit_limit": lower,
        "upper_fit_limit": upper,
        "power_step": node.power_step,
        "optical_power": node.optical_power,
        "log_time_size": node.grid_size,
        "bay_steps": node.bayesian_steps,
    }, StructureParameters())
    # StructureFunction configures the ambient MPFR context for legacy callers.
    # This graph uses Lanczos and restores the caller's precision even on failure.
    context = gmpy2.get_context()
    precision = context.precision
    try:
        module = StructureFunction(parameters)
        # make_z already makes its working copy. Avoid copying both inputs in the
        # legacy constructor before that stage. Calibration is read-only in ingest.
        module.data = node.measurement
        module.calib = node.calibration
        module.perf_monitor = PerformanceMonitor()
        result = run_standard_graph(module)
    finally:
        context.precision = precision
    if TYPE_CHECKING:
        # This graph's Identify settings always request spectrum and structure.
        result = cast(SpectrumStage, result)
    spectrum_grid = _readonly(result.log_time_pad)
    native = result.native_response_axis
    response_grid = spectrum_grid if native is None else _readonly(native)
    return Identification(
        node, _readonly(result.time), _readonly(result.log_time),
        _readonly(result.impedance), _readonly(result.int_cau_res),
        _readonly(result.int_cau_cap), _readonly(result.time_spec),
        LogResponse(response_grid, _readonly(result.imp_deriv_interp)),
        spectrum_grid, native is not None, result.step_offset,
    )


def _optimize(node: Optimize, identity: Identification) -> Fit:
    source = IdentificationInput(
        "graph", identity.time._buffer, identity.log_time._buffer, identity.impedance._buffer,
        identity.int_cau_res._buffer, identity.int_cau_cap._buffer, identity.spectrum_log_time._buffer,
        identity.time_spec._buffer, node.minimum_time,
        native_response_axis=identity.response.log_time._buffer if identity.native_response else None,
        step_offset=identity.step_offset,
    )
    parameters: FitOptions = {
        "theo_time": node.time_range, "theo_time_size": node.grid_size,
        "theo_delta": node.contour_angle, "opt_model_layers": node.layers,
        "struc_init_method": node.initial_model, "opt_method": node.method,
        "opt_max_nfev": EvalDefaults.opt_max_nfev,
    }
    # The co-located stage writes every result field before we read it.
    work = cast(OptimizationOutput, SimpleNamespace())
    refine_identification(source, work, lambda: parameters)
    return Fit(
        node, identity, LogResponse(_readonly(work.theo_log_time), _readonly(work.theo_imp_deriv)),
        _readonly(work.theo_impedance), _readonly(work.fin_res_diff), _readonly(work.fin_cap_diff),
    )


def _predict(node: Predict, model: Identification | Fit, excitation: Excitation) -> Temperatures:
    work = cast(PredictionOutput, SimpleNamespace())
    work.reference_time = np.exp(model.response.log_time._buffer)
    work.reference_impulse_response = linear_impulse_response(
        work.reference_time, model.response.derivative._buffer,
    )
    power = excitation.power
    work.power_t = power[:, 0]
    work.power_function = power[:, 1]
    convolve_response(
        source=work, output=work, read_period=lambda: excitation.sampling_period, convolve=fftconvolve,
    )
    return Temperatures(
        node, model, excitation, _readonly(work.lin_time_pos), _readonly(work.predicted_temperature),
    )

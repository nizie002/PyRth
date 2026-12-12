"""Private estimator bindings and borrowed results for public workflow plans.

Projections borrow arrays from a completed workspace for immediate use.
Consumers read those arrays and write legacy outputs separately.
"""

from __future__ import annotations

from operator import attrgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from .identification.bounded_refit import bounded_refit_spectrum_grid
from .identification.compact_foster import compact_bounds
from .identification.dispatch import OFF_GRID_METHODS, NETWORK_SOLVERS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ._kernel_types import RealArray
    from ._workflow_fields import OptimizationSource
    from .transient_core import StructureFunction
    from .transient_scripts import Evaluation


class LogResponse(NamedTuple):
    """dZ/dln(t) paired with its natural-log time grid."""

    log_time: RealArray
    derivative: RealArray


class SpectrumAndStructure(NamedTuple):
    """Time-constant bin masses or cumulative resistance, plus a Cauer curve."""

    log_time_constants: RealArray
    spectrum: RealArray
    resistance: RealArray
    capacitance: RealArray
    cumulative: bool = False


class ReplicaResult(NamedTuple):
    """Impedance, derivative, and raw spectrum with their respective grids."""

    impedance_log_time: RealArray
    impedance: RealArray
    response_log_time: RealArray
    derivative: RealArray
    spectrum: RealArray
    resistance: RealArray
    capacitance: RealArray
    spectrum_log_time: RealArray | None = None  # Defaults to the response grid.


class MeasuredBootstrap(NamedTuple):
    log_time: RealArray
    measured: RealArray
    smoothed: RealArray


type ReadModel = Callable[[], StructureFunction]
type BindEstimator = Callable[[Evaluation], ReadModel]
type ProjectResponse = Callable[[StructureFunction], LogResponse]
type ProjectReplica = Callable[[StructureFunction], ReplicaResult]
type ProjectComparison = Callable[[StructureFunction], SpectrumAndStructure]
type ProjectMeasuredBootstrap = Callable[[StructureFunction], MeasuredBootstrap]
type BindMeasuredBootstrap = Callable[[Evaluation], ProjectMeasuredBootstrap]
type ProjectOptimization = Callable[[StructureFunction], OptimizationSource]


def _legacy_measured_bootstrap(model: StructureFunction) -> MeasuredBootstrap:
    return MeasuredBootstrap(
        cast("RealArray", model.log_time), cast("RealArray", model.impedance), cast("RealArray", model.imp_smooth_full),
    )


def _legacy_optimization_input(model: StructureFunction) -> OptimizationSource:
    return model


def _legacy_measured_projector(evaluation: Evaluation) -> ProjectMeasuredBootstrap:
    return _legacy_measured_bootstrap


def _fitted_measured_projector(evaluation: Evaluation) -> ProjectMeasuredBootstrap:
    strategy, _ = optimization_estimator(evaluation._estimators, evaluation.parameters.get("identification_type", "standard"))
    project = strategy.measured_bootstrap(evaluation)
    return lambda fit: project(getattr(fit, "_identification_workspace", fit))


class EstimatorStrategy(NamedTuple):
    """Bind the legacy evaluation hook and describe the results it produces."""

    bind: BindEstimator
    response: ProjectResponse
    replica: ProjectReplica
    comparison: ProjectComparison
    measured_bootstrap: BindMeasuredBootstrap = _legacy_measured_projector
    optimization_input: ProjectOptimization | None = None


def _standard_response(model: StructureFunction) -> LogResponse:
    if hasattr(model, "_identified_response"):
        return model._identified_response
    return LogResponse(cast("RealArray", getattr(model, "response_log_time", model.log_time_pad)), cast("RealArray", model.imp_deriv_interp))


def available_response(model: StructureFunction, project: ProjectResponse) -> LogResponse | None:
    """Keep the original response when the fit source supplies one."""
    try:
        response = project(model)
    except AttributeError:
        return None
    if all(isinstance(vector, np.ndarray) for vector in response):
        return response
    return None


def _replica_spectrum(model: StructureFunction) -> tuple[RealArray, RealArray]:
    spectrum_grid = cast("RealArray", model.log_time_pad)
    spectrum = cast("RealArray", model.time_spec)
    mode = getattr(model, "selected_deconv_mode", None)
    if mode not in OFF_GRID_METHODS:
        return spectrum_grid, spectrum
    # Rebin fitted atoms onto a common axis for ensemble percentiles.
    # This leaves each replica's physical network and derivative intact.
    x = cast("RealArray", model.log_time)
    if mode in NETWORK_SOLVERS:
        # Fixed display bins for replica percentiles only. Fast and slow
        # overflow stays in the end bins. Physical poles remain untouched.
        grid = np.linspace(x[0] - 1., x[-1] + 1., max(2, model.log_time_size))
    elif mode == "bounded_refit":
        grid = bounded_refit_spectrum_grid(x, model.log_time_size)
    else:
        low, high = compact_bounds(x)
        grid = np.linspace(low + x[-1], high + x[-1], max(2, model.log_time_size))
    bins = np.searchsorted(grid, spectrum_grid).clip(0, len(grid) - 1)
    return grid, np.bincount(bins, weights=spectrum, minlength=len(grid))


def _standard_replica(model: StructureFunction) -> ReplicaResult:
    response_grid = cast("RealArray", getattr(model, "response_log_time", model.log_time_pad))
    spectrum_grid, spectrum = _replica_spectrum(model)
    return ReplicaResult(
        cast("RealArray", model.log_time_interp), cast("RealArray", model.imp_smooth),
        response_grid, cast("RealArray", model.imp_deriv_interp),
        spectrum, model.int_cau_res, model.int_cau_cap,
        None if spectrum_grid is response_grid else spectrum_grid,
    )


def _standard_comparison(model: StructureFunction) -> SpectrumAndStructure:
    grid = cast("RealArray", model.log_time_pad)
    spectrum = cast("RealArray", model.time_spec)
    if model.selected_deconv_mode in OFF_GRID_METHODS:
        # The integrator linearly interpolates cumulative R. A zero-mass knot
        # just before each fitted pole preserves its jump. The constant tails
        # also give a one-pole fit a finite comparison domain.
        poles = cast("RealArray", model.crop_log_time)
        x = cast("RealArray", model.log_time)
        grid = np.unique(np.r_[x[0] - 1., np.nextafter(poles, -np.inf), poles, x[-1] + 1.])
        spectrum = np.zeros_like(grid)
        np.add.at(spectrum, np.searchsorted(grid, poles), cast("RealArray", model.therm_resist_fost))
    return SpectrumAndStructure(grid, spectrum, model.int_cau_res, model.int_cau_cap)


def _fitted_response(model: StructureFunction) -> LogResponse:
    return LogResponse(model.theo_log_time, model.theo_imp_deriv)


def _fitted_replica(model: StructureFunction) -> ReplicaResult:
    return ReplicaResult(
        model.theo_log_time, model.theo_impedance, model.theo_log_time, model.theo_imp_deriv,
        model.theo_time_const, model.theo_int_cau_res, model.theo_int_cau_cap,
    )


def _fitted_comparison(model: StructureFunction) -> SpectrumAndStructure:
    return SpectrumAndStructure(
        model.theo_log_time, model.theo_time_const, model.theo_int_cau_res, model.theo_int_cau_cap,
    )


def bootstrap_spectrum_axis(model: StructureFunction) -> RealArray:
    try:
        return model.boot_spectrum_time
    except AttributeError:
        return model.boot_deriv_time


def bootstrap_comparison(model: StructureFunction) -> SpectrumAndStructure:
    return SpectrumAndStructure(
        bootstrap_spectrum_axis(model), model.boot_sum_time_spec_av,
        model.boot_struc_res_fine, model.boot_struc_cap_av, cumulative=True,
    )


# Resolve the live hooks without adding a Python frame to each sweep row.
DEFAULT_ESTIMATORS: Mapping[str, EstimatorStrategy] = MappingProxyType({
    "standard": EstimatorStrategy(
        cast("BindEstimator", attrgetter("_standard_module")),
        _standard_response, _standard_replica, _standard_comparison,
        optimization_input=_legacy_optimization_input,
    ),
    "optimization": EstimatorStrategy(
        cast("BindEstimator", attrgetter("_optimization_module")),
        _fitted_response, _fitted_replica, _fitted_comparison,
        measured_bootstrap=_fitted_measured_projector,
    ),
})

_BOOTSTRAP_PREFIX = "bootstrap_"


def resolve_estimator(
    strategies: Mapping[str, EstimatorStrategy], name: object, *, bootstrap: bool = False,
) -> EstimatorStrategy | None:
    """Resolve an estimator, reserving bootstrap_ names for generated wrappers."""
    if type(name) is str:
        prefixed = name.startswith(_BOOTSTRAP_PREFIX)
        if not bootstrap:
            return None if prefixed else strategies.get(name)
        if prefixed:
            key = name[len(_BOOTSTRAP_PREFIX):]
            return None if key.startswith(_BOOTSTRAP_PREFIX) else strategies.get(key)
        return None

    # Keep equality-based selection for string-like legacy values.
    for key, strategy in strategies.items():
        if not key.startswith(_BOOTSTRAP_PREFIX) and name == (_BOOTSTRAP_PREFIX + key if bootstrap else key):
            return strategy
    return None


def optimization_estimator(
    strategies: Mapping[str, EstimatorStrategy], name: object,
) -> tuple[EstimatorStrategy, ProjectOptimization]:
    strategy = resolve_estimator(strategies, name)
    if strategy is None or strategy.optimization_input is None:
        raise ValueError(f"identification_type {name!r} does not supply an optimization input.")
    return strategy, strategy.optimization_input


def validate_optimization_input(source: OptimizationSource) -> None:
    """Check that the identification supplies the vectors used by refinement."""
    native: RealArray | None = getattr(source, "native_response_axis", None)
    for fields, minimum in (
        ((source.time, source.log_time, source.impedance), 2),
        ((source.log_time_pad, source.time_spec), 1 if native is not None else 2),
        ((source.int_cau_res, source.int_cau_cap), 1),
    ):
        length = None
        for values in fields:
            if (
                not isinstance(values, np.ndarray) or values.ndim != 1 or values.size < minimum
                or values.dtype.kind not in "fiu" or not np.isfinite(values).all()
                or (length is not None and values.size != length)
            ):
                raise ValueError("Optimization requires a completed identification with aligned trace, spectrum, and Cauer vectors.")
            length = values.size

    time, log_time = cast("RealArray", source.time), cast("RealArray", source.log_time)
    resistance = source.int_cau_res
    if (
        time[0] <= 0 or (time[1:] < time[:-1]).any() or (log_time[1:] < log_time[:-1]).any()
        or (resistance[1:] < resistance[:-1]).any()
    ):
        raise ValueError("Optimization requires ordered measurement and Cauer coordinates.")

    # Backward convolution builds a single kernel using the first interval.
    # Accept float roundoff while rejecting grids that request a different
    # spacing (or a much larger kernel) through a corrupted first interval.
    grid = cast("RealArray", source.log_time_pad)
    if native is not None:
        if (
            not isinstance(native, np.ndarray) or native.ndim != 1 or native.size < 2
            or not np.isfinite(native).all() or np.any(np.diff(native) <= 0)
            or np.any(np.diff(grid) < 0)
        ):
            raise ValueError("Optimization requires ordered atomic poles and a finite increasing response grid.")
        return
    coordinate_dtype = np.result_type(grid.dtype, np.float64)
    coordinates = grid.astype(coordinate_dtype, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.diff(coordinates)
    step = spacing[0]
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Optimization requires a uniformly spaced, increasing spectrum grid.")
    epsilon = np.finfo(grid.dtype if grid.dtype.kind == "f" else coordinate_dtype).eps
    roundoff = min(8 * epsilon * max(abs(coordinates[0]), abs(coordinates[-1]), step), 0.05 * step)
    if not np.allclose(spacing, step, rtol=1e-6, atol=roundoff):
        raise ValueError("Optimization requires a uniformly spaced, increasing spectrum grid.")


def completed_response(
    model: StructureFunction, strategies: Mapping[str, EstimatorStrategy], options: Mapping[str, object],
) -> tuple[object, LogResponse]:
    """Read the selected response from an explicitly supplied workspace."""
    kind = options.get(
        "evaluation_type",
        "optimization" if hasattr(model, "theo_log_time") or hasattr(model, "theo_imp_deriv") else "standard",
    )
    strategy = resolve_estimator(strategies, kind)
    if strategy is None:
        raise ValueError(f"Unknown evaluation_type for prediction from a completed model: {kind!r}.")

    message = f"The model must contain a completed response for evaluation_type {kind!r}."
    try:
        response = strategy.response(model)
    except AttributeError as error:
        raise ValueError(message) from error
    if (
        not isinstance(response.log_time, np.ndarray) or not isinstance(response.derivative, np.ndarray)
        or response.log_time.ndim != 1 or response.log_time.size < 2
        or response.log_time.shape != response.derivative.shape
        or response.log_time.dtype.kind not in "fiu" or response.derivative.dtype.kind not in "fiu"
    ):
        raise ValueError(message)
    return kind, response

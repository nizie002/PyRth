"""Reusable plans for the public API's live, mutable workspaces."""

from __future__ import annotations

import logging
from copy import copy
from itertools import repeat
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from ._ensemble_workflows import (
    draw_bootstrap_trace, fit_bootstrap_residual, prepare_sweep, run_bootstrap, run_comparison, run_sweep,
)
from ._estimator_strategies import LogResponse, available_response, validate_optimization_input
from ._execution import Execution, Plan
from ._model_workflows import build_theoretical_response, convolve_response, linear_impulse_response, refine_identification
from ._step_auto import select_step_method
from ._step_fit import foster_response
from ._workflows import run_standard_graph

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ._ensemble_workflows import StructureIntervals
    from ._estimator_strategies import (
        ProjectComparison, ProjectMeasuredBootstrap, ProjectOptimization,
        ProjectReplica, ProjectResponse, ReadModel, ReplicaResult,
    )
    from ._kernel_types import RealArray, TransientOptimizer
    from ._model_workflows import Convolve
    from .transient_core import StructureFunction
    from ._workflow_fields import OptimizationSource
    from ._workflows import SpectrumStage

type ReadParameters = Callable[[], dict[str, object]]
type BindRow = Callable[[dict[str, object], int, int], ReadModel]

logger = logging.getLogger("PyRthLogger")


def _reconstruct(module: StructureFunction, spectrum: SpectrumStage, optimizer: TransientOptimizer) -> None:
    if getattr(module, "_response_log_time", None) is not None:
        module.back_imp, module.back_imp_deriv = foster_response(
            module.response_log_time, cast("RealArray", module.crop_log_time),
            cast("RealArray", module.therm_resist_fost),
        )
    else:
        module.back_imp_deriv, module.back_imp = optimizer.time_const_to_imp(spectrum.log_time_pad, spectrum.time_spec)


class _FitRequest(NamedTuple):
    identification: OptimizationSource
    output: StructureFunction
    read_parameters: ReadParameters


def _fit_source(
    identify: ReadModel, project: ProjectOptimization, project_response: ProjectResponse | None,
    read_parameters: ReadParameters,
) -> _FitRequest:
    identification = identify()
    model = identification
    source = project(identification)
    if source is not identification or project_response is not None:
        validate_optimization_input(source)
        # A strategy may supply different measurement and fit projections.
        # Keep the original workspace available for its measurement projector.
        model = copy(identification)
        model.data_handlers = identification.data_handlers.copy()
        model._identification_workspace = identification
        model.time, model.log_time, model.impedance = source.time, source.log_time, source.impedance
        model.int_cau_res, model.int_cau_cap = source.int_cau_res, source.int_cau_cap
        model.log_time_pad, model.time_spec = source.log_time_pad, source.time_spec
        model.lower_fit_limit, model.opt_use_extrapolate = source.lower_fit_limit, source.opt_use_extrapolate
    if project_response is not None:
        response = available_response(identification, project_response)
        if response is not None:
            model._identified_response = LogResponse(response.log_time.copy(), response.derivative.copy())
    return _FitRequest(source, model, read_parameters)


def _fit_existing_source(
    output: StructureFunction, source: OptimizationSource, response: LogResponse | None,
    read_parameters: ReadParameters,
) -> _FitRequest:
    # Refinement publishes views of the measurement and ladder on its output.
    # Own these inputs in the new workspace so callers can edit either result.
    output.time = cast("RealArray", source.time).copy()
    output.log_time = cast("RealArray", source.log_time).copy()
    output.impedance = cast("RealArray", source.impedance).copy()
    output.int_cau_res, output.int_cau_cap = source.int_cau_res.copy(), source.int_cau_cap.copy()
    output.log_time_pad = cast("RealArray", source.log_time_pad).copy()
    output.time_spec = cast("RealArray", source.time_spec).copy()
    response_grid: RealArray | None = getattr(source, "native_response_axis", None)
    if response_grid is not None:
        output._response_log_time = response_grid.copy()
        output.selected_deconv_mode = getattr(source, "selected_deconv_mode", output.selected_deconv_mode)
    output.step_selection = getattr(source, "step_selection", None)
    output.step_offset = float(getattr(source, "step_offset", 0.0))
    if response is not None:
        derivative = response.derivative.copy()
        output.imp_deriv_interp = derivative
        if response.log_time is not source.log_time_pad and response.log_time is not response_grid:
            output._identified_response = LogResponse(response.log_time.copy(), derivative)
    return _FitRequest(output, output, read_parameters)


def _fit(request: _FitRequest) -> StructureFunction:
    model = request.output
    refine_identification(
        source=request.identification, output=model, read_parameters=request.read_parameters,
        publish=lambda: model.data_handlers.update(["theo_structure", "theo", "theo_compare", "optimize"]),
    )
    return model


class _Prediction(NamedTuple):
    model: StructureFunction
    read_parameters: ReadParameters
    convolve: Convolve


class LinearResponse(NamedTuple):
    time: RealArray
    impulse: RealArray


def linearize_completed_response(response: LogResponse) -> LinearResponse:
    """Validate the actual coordinates and impulse consumed by prediction."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        time = np.exp(response.log_time)
        impulse = linear_impulse_response(time, response.derivative)
    if (
        not 0 < time[0] or not np.isfinite(time[-1])
        or not np.all(time[1:] > time[:-1]) or not np.isfinite(impulse).all()
    ):
        raise ValueError("The completed response must have a finite impulse on a finite, positive, increasing time grid.")
    return LinearResponse(time, impulse)


def _prediction_source(
    evaluate: ReadModel, project: ProjectResponse, kind: object,
    read_parameters: ReadParameters, convolve: Convolve,
) -> _Prediction:
    model = evaluate()
    response = project(model)
    model.reference_time = np.exp(response.log_time)
    model.reference_impulse_response = linear_impulse_response(model.reference_time, response.derivative)
    return _prepare_excitation(model, kind, read_parameters, convolve)


def _completed_prediction_source(
    model: StructureFunction, response: LinearResponse, kind: object,
    read_parameters: ReadParameters, convolve: Convolve,
) -> _Prediction:
    model.reference_time, model.reference_impulse_response = response
    return _prepare_excitation(model, kind, read_parameters, convolve)


def _prepare_excitation(
    model: StructureFunction, kind: object, read_parameters: ReadParameters, convolve: Convolve,
) -> _Prediction:
    logger.info(
        "Starting temperature prediction for '%s' using '%s' evaluation", model.label, kind,
    )
    model.power_t = cast("RealArray", read_parameters().get("power_data"))[:, 0]
    model.power_function = cast("RealArray", read_parameters().get("power_data"))[:, 1]
    return _Prediction(model, read_parameters, convolve)


def _predict(request: _Prediction) -> StructureFunction:
    convolve_response(
        source=request.model, output=request.model,
        read_period=lambda: cast(float, request.read_parameters()["lin_sampling_period"]),
        convolve=request.convolve,
    )
    return request.model


class _Sweep(NamedTuple):
    iterators: list[Iterator[object]]
    variation_count: int
    keywords: Sequence[str]
    base_label: object
    evaluation_type: object
    original_parameters: dict[str, object]
    bind_row: BindRow
    row_done: Callable[[], None]


def _sweep_axes(
    keywords: Sequence[str], evaluation_type: object, base_label: object,
    read_parameters: ReadParameters, reset: Callable[[], None],
    bind_row: BindRow, row_done: Callable[[], None],
) -> _Sweep:
    iterators, count = prepare_sweep(keywords, read_parameters)
    original_parameters = read_parameters().copy()
    reset()
    return _Sweep(iterators, count, keywords, base_label, evaluation_type, original_parameters, bind_row, row_done)


def _evaluate_row(sweep: _Sweep, options: dict[str, object], index: int) -> StructureFunction:
    evaluate = sweep.bind_row(options, index, sweep.variation_count)
    model = evaluate()
    sweep.row_done()
    return model


def _sweep_rows(sweep: _Sweep) -> list[StructureFunction]:
    return run_sweep(
        sweep.iterators, sweep.variation_count, sweep.keywords, sweep.base_label, sweep.evaluation_type,
        sweep.original_parameters,
        SWEEP_ROW, sweep,
    )


class _MeasuredSampling(NamedTuple):
    time: RealArray
    center: RealArray


class _Bootstrap(NamedTuple):
    reference: StructureFunction
    width: float | np.floating
    rng: np.random.Generator
    measured: _MeasuredSampling | None
    repetitions: int
    read_parameters: ReadParameters
    evaluate: ReadModel
    project: ProjectReplica
    summarize: StructureIntervals
    step_options: dict[str, object] | None = None


def _bootstrap_reference(
    repetitions: int, read_parameters: ReadParameters,
    evaluate: ReadModel, evaluate_replica: Callable[[bool], StructureFunction],
    project: ProjectReplica, project_measured: ProjectMeasuredBootstrap | None,
    theory: ReadModel, summarize: StructureIntervals,
) -> _Bootstrap:
    measured = None
    if project_measured is None:
        reference = theory()
        width = reference.theo_impedance[-1] / cast(float, read_parameters()["signal_to_noise_ratio"])
        read_parameters()["expected_var"] = width
        logger.debug(
            "Bootstrapping from theoretical data for '%s' with noise standard deviation %.4e",
            reference.label, width,
        )
    else:
        reference = evaluate()
        source = getattr(reference, "_identification_workspace", reference)
        projection = project_measured(reference)
        if (
            not all(isinstance(vector, np.ndarray) and vector.ndim == 1 for vector in projection)
            or projection.log_time.size < 2
            or projection.log_time.shape != projection.measured.shape
            or projection.log_time.shape != projection.smoothed.shape
        ):
            raise ValueError("Measured bootstrap requires aligned measured and smoothed curves on the same log-time grid.")
        width = Execution.run(BOOTSTRAP_RESIDUAL, reference, projection.measured, projection.smoothed)
        # Replica evaluations may overwrite the projector's buffers.
        if (
            getattr(source, "selected_deconv_mode", None) == "bounded_refit"
            and source.log_time is projection.log_time
        ):
            time = cast("RealArray", source.time).copy()
        else:
            time = np.exp(projection.log_time)
        measured = _MeasuredSampling(time, projection.smoothed.copy())
        logger.debug(
            "Bootstrapping from measured data for '%s' with fitted noise standard deviation %.4e",
            reference.label, abs(width),
        )

    read_parameters()["input_mode"] = "impedance"
    seed = cast(int | None, read_parameters().get("random_seed"))
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    step_options = None
    parameters = read_parameters()
    if parameters.get("deconv_mode") == parameters.get("derivative_method") == "auto":
        decision = getattr(reference, "step_selection", None)
        if decision is None:
            decision = select_step_method(
                reference.theo_log_time if measured is None else projection.log_time,
                reference.theo_impedance if measured is None else measured.center,
            )
        step_options = {
            "deconv_mode": decision.deconvolution,
            "ridge_penalty": decision.penalty if parameters.get("ridge_penalty") is None else parameters["ridge_penalty"],
            "ridge_observability_weighted": (
                decision.weighted if parameters.get("ridge_observability_weighted") is None
                else parameters["ridge_observability_weighted"]
            ),
        }
    source = getattr(reference, "_identification_workspace", reference)
    profile_ridge_level = (
        measured is not None
        and getattr(source, "selected_deconv_mode", None) in ("ridge", "bounded_refit")
        and source.input_mode != "impedance"
    )
    return _Bootstrap(
        reference, width, rng, measured, repetitions, read_parameters,
        lambda: evaluate_replica(profile_ridge_level), project, summarize, step_options,
    )


def _draw_replica(run: _Bootstrap, index: int) -> tuple[_Bootstrap, RealArray]:
    logger.debug("Bootstrap repetition %d/%d", index + 1, run.repetitions)
    reference = run.reference
    measured = run.measured
    if measured is None:
        data = draw_bootstrap_trace(np.exp(reference.theo_log_time), reference.theo_impedance, run.width, run.rng)
    else:
        run.read_parameters()["expected_var"] = run.width
        width = abs(run.width)
        if TYPE_CHECKING:
            width = cast("float | np.floating", width)
        data = draw_bootstrap_trace(measured.time, measured.center, width, run.rng)
    return run, data


def _evaluate_replica(prepared: tuple[_Bootstrap, RealArray]) -> ReplicaResult:
    run, data = prepared
    parameters = run.read_parameters()
    parameters["data"] = data
    if run.step_options is None:
        return run.project(run.evaluate())
    previous = {key: parameters.get(key) for key in run.step_options}
    parameters.update(run.step_options)
    try:
        return run.project(run.evaluate())
    finally:
        # Evaluation may replace its mapping during validation.
        run.read_parameters().update(previous)


def _aggregate_replicas(run: _Bootstrap) -> StructureFunction:
    replicas = (Execution.run(BOOTSTRAP_REPLICA, run, index) for index in range(run.repetitions))
    return run_bootstrap(run.reference, run.repetitions, replicas, run.summarize)


class _Comparison(NamedTuple):
    output: StructureFunction
    reference: StructureFunction | None
    project: ProjectComparison
    sweep: Callable[[], list[StructureFunction]]
    publish_row: Callable[[StructureFunction], None]
    read_count: Callable[[], int]


class _ComparedRows(NamedTuple):
    comparison: _Comparison
    rows: list[StructureFunction]


def _comparison_reference(
    output: StructureFunction, bootstrap: bool, project: ProjectComparison, read_parameters: ReadParameters,
    theory: ReadModel, sweep: Callable[[], list[StructureFunction]],
    publish_row: Callable[[StructureFunction], None], count: Callable[[], int],
) -> _Comparison:
    if bootstrap:
        logger.info("Comparing bootstrap results to theoretical impedance")
        read_parameters()["bootstrap_mode"] = "from_theo"
        reference = None
    else:
        logger.info(
            "Comparing against theoretical impedance using '%s' evaluation", read_parameters()["evaluation_type"],
        )
        reference = theory()
        read_parameters()["data"] = np.column_stack((np.exp(reference.theo_log_time), reference.theo_impedance))
    return _Comparison(output, reference, project, sweep, publish_row, count)


def _comparison_rows(comparison: _Comparison) -> _ComparedRows:
    rows = comparison.sweep()
    for row in rows:
        comparison.publish_row(row)
    return _ComparedRows(comparison, rows)


def _compare(prepared: _ComparedRows) -> StructureFunction:
    comparison, rows = prepared
    references = rows if comparison.reference is None else repeat(comparison.reference)
    run_comparison(
        output=comparison.output, comparisons=zip(references, rows),
        count=comparison.read_count(), project=comparison.project,
    )
    return comparison.output


BACKWARD_IMPEDANCE = Plan.start(_reconstruct)
STANDARD = Plan.start(run_standard_graph)
THEORY = Plan.start(build_theoretical_response)
OPTIMIZATION = Plan.start(_fit_source).then(_fit)
OPTIMIZATION_FROM_MODEL = Plan.start(_fit_existing_source).then(_fit)
PREDICTION = Plan.start(_prediction_source).then(_predict)
PREDICTION_FROM_MODEL = Plan.start(_completed_prediction_source).then(_predict)
SWEEP_ROW = Plan.start(_evaluate_row)
SWEEP = Plan.start(_sweep_axes).then(_sweep_rows)
BOOTSTRAP_RESIDUAL = Plan.start(fit_bootstrap_residual)
BOOTSTRAP_REPLICA = Plan.start(_draw_replica).then(_evaluate_replica)
BOOTSTRAP = Plan.start(_bootstrap_reference).then(_aggregate_replicas)
COMPARISON = Plan.start(_comparison_reference).then(_comparison_rows).then(_compare)

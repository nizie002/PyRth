"""Exercise a third estimator through the existing Evaluation entry points."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from PyRth import Evaluation
from PyRth._ensemble_workflows import run_bootstrap
from PyRth._estimator_strategies import (
    EstimatorStrategy, LogResponse, MeasuredBootstrap, ReplicaResult, SpectrumAndStructure,
    bootstrap_comparison, resolve_estimator,
)
from PyRth._model_workflows import refine_identification
from PyRth._workflow_fields import IdentificationInput
from PyRth.transient_core import StructureFunction
from PyRth.utils.optimizer_utils import l2_norm_time_const, norm_structure

if TYPE_CHECKING:
    from PyRth._kernel_types import RealArray


_TAU = 0.1


class _PoleModel(StructureFunction):
    estimate: ReplicaResult


def _estimate(parameters: dict[str, object]) -> _PoleModel:
    """Fit the resistance of a fixed-pole RC model by linear least squares."""
    model = _PoleModel(parameters)
    model.make_z()
    time = cast("RealArray", model.time)
    impedance = cast("RealArray", model.impedance)
    log_time = cast("RealArray", model.log_time)
    unit_step = -np.expm1(-time / _TAU)
    resistance = np.dot(unit_step, impedance) / np.dot(unit_step, unit_step)
    log_grid = np.linspace(log_time[0], log_time[-1], int(model.log_time_size))
    scaled_time = np.exp(log_grid) / _TAU
    spectrum = np.zeros_like(log_grid)
    spectrum[np.argmin(np.abs(log_grid - np.log(_TAU)))] = resistance
    model.estimate = ReplicaResult(
        log_time, resistance * unit_step,
        log_grid, resistance * scaled_time * np.exp(-scaled_time),
        spectrum, resistance * np.array([0.25, 1.0]), (_TAU / resistance) * np.array([0.25, 1.0]),
    )
    return model


def _response(model: StructureFunction) -> LogResponse:
    result = cast(_PoleModel, model).estimate
    return LogResponse(result.response_log_time, result.derivative)


def _replica(model: StructureFunction) -> ReplicaResult:
    return cast(_PoleModel, model).estimate


def _comparison(model: StructureFunction) -> SpectrumAndStructure:
    result = cast(_PoleModel, model).estimate
    return SpectrumAndStructure(result.response_log_time, result.spectrum, result.resistance, result.capacitance)


def _measured(model: StructureFunction) -> MeasuredBootstrap:
    result = cast(_PoleModel, model).estimate
    return MeasuredBootstrap(result.impedance_log_time, cast("RealArray", model.impedance), result.impedance)


def _identification(model: StructureFunction) -> IdentificationInput:
    result = cast(_PoleModel, model).estimate
    return IdentificationInput(
        model.label, cast("RealArray", model.time), result.impedance_log_time, cast("RealArray", model.impedance),
        result.resistance, result.capacitance, result.response_log_time, result.spectrum,
        model.lower_fit_limit, model.opt_use_extrapolate,
    )


class _WithSinglePole(Evaluation):
    _estimators = {
        **Evaluation._estimators,
        "single_pole": EstimatorStrategy(
            lambda evaluation: lambda: _estimate(evaluation.parameters),
            _response, _replica, _comparison, lambda evaluation: _measured, _identification,
        ),
    }


@pytest.fixture
def options():
    time = np.geomspace(1e-6, 2.0, 800)
    return dict(
        label="pole", data=np.column_stack((time, -2.0 * np.expm1(-time / _TAU))),
        log_time_size=400, evaluation_type="single_pole",
        theo_resistances=[2.0], theo_capacitances=[_TAU / 2.0],
        theo_time=[1e-6, 2.0], theo_time_size=400, theo_delta=0.08,
        repetitions=3, random_seed=193, signal_to_noise_ratio=50.0,
    )


def _check_bootstrap(model, grid, reference, width, grid_size):
    times = np.exp(grid)
    unit_step = -np.expm1(-times / _TAU)
    sampled = reference + np.random.default_rng(193).normal(0.0, width, (3, len(grid)))
    amplitudes = np.linalg.lstsq(unit_step[:, None], sampled.T, rcond=None)[0][0]
    response_grid = np.linspace(grid[0], grid[-1], grid_size)
    scaled = np.exp(response_grid) / _TAU
    np.testing.assert_allclose(model.boot_results_imp, amplitudes[:, None] * unit_step)
    np.testing.assert_allclose(model.boot_results_deriv, amplitudes[:, None] * scaled * np.exp(-scaled))
    np.testing.assert_allclose(model.boot_results_timeconst.sum(axis=1), amplitudes)
    np.testing.assert_allclose(model.boot_imp_time, grid)
    np.testing.assert_allclose(model.boot_deriv_time, response_grid)
    np.testing.assert_allclose(np.array(model.boot_results_struc_res)[:, -1], amplitudes)


def test_third_estimator_sweep_selects_new_binding(options):
    evaluation = _WithSinglePole()
    time = options["data"][:, 0]
    step = -np.expm1(-time / _TAU)
    rows = evaluation.standard_module_set({
        **options, "iterable_keywords": ["data"],
        "data": [np.column_stack((time, resistance * step)) for resistance in (2.0, 3.0)],
    })
    assert list(evaluation.modules.values()) == rows
    assert all(isinstance(row, _PoleModel) and row.time_spec is None for row in rows)
    np.testing.assert_allclose([row.estimate.resistance[-1] for row in rows], [2.0, 3.0])


@pytest.mark.parametrize("mode", ["from_theo", "from_data"])
def test_third_estimator_bootstrap_projects_raw_replica_results(options, mode):
    evaluation = _WithSinglePole()
    if mode == "from_data":
        trace = options["data"].copy()
        trace[:, 1] += np.random.default_rng(72).normal(0.0, 0.02, len(trace))
        options = {**options, "data": trace}
    result = evaluation.bootstrap_module({
        **options, "evaluation_type": "bootstrap_single_pole", "bootstrap_mode": mode,
    })
    if mode == "from_theo":
        _check_bootstrap(result, result.theo_log_time, result.theo_impedance, result.theo_impedance[-1] / 50.0, 400)
    else:
        assert isinstance(result, _PoleModel)
        assert result.imp_smooth_full is None
        grid, smoothed = result.estimate.impedance_log_time, result.estimate.impedance
        np.testing.assert_array_equal(result.hist, np.histogram(trace[:, 1] - smoothed, bins=30)[0])
        _check_bootstrap(result, grid, smoothed, abs(evaluation.parameters["expected_var"]), 400)
        assert "residual" in result.data_handlers
    assert "boot" in result.data_handlers


def test_fitted_bootstrap_uses_selected_estimators_measured_projection(options):
    trace = options["data"].copy()
    trace[:, 1] += np.random.default_rng(72).normal(0.0, 0.02, len(trace))
    result = _WithSinglePole().bootstrap_module({
        **options, "data": trace, "evaluation_type": "bootstrap_optimization",
        "identification_type": "single_pole", "bootstrap_mode": "from_data",
        "struc_init_method": "x_sampling", "opt_model_layers": 2, "opt_method": "Powell",
    })
    assert isinstance(result, _PoleModel)
    assert result.imp_smooth_full is None
    np.testing.assert_array_equal(result.hist, np.histogram(trace[:, 1] - result.estimate.impedance, bins=30)[0])
    assert {"boot", "residual", "optimize"} <= result.data_handlers


def test_fitted_bootstrap_preserves_the_full_measurement_when_the_fit_uses_a_slice(options, monkeypatch):
    strategy = _WithSinglePole._estimators["single_pole"]
    trace = options["data"].copy()
    trace[:, 1] += np.random.default_rng(72).normal(0.0, 0.02, len(trace))

    def cropped_identification(model):
        source = _identification(model)
        return source._replace(time=source.time[10:], log_time=source.log_time[10:], impedance=source.impedance[10:])

    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators, "single_pole": strategy._replace(optimization_input=cropped_identification),
    })
    result = evaluation.bootstrap_module({
        **options, "data": trace, "evaluation_type": "bootstrap_optimization",
        "identification_type": "single_pole", "bootstrap_mode": "from_data",
        "struc_init_method": "x_sampling", "opt_model_layers": 2,
    })
    np.testing.assert_array_equal(result.opt_imp, trace[10:, 1])
    np.testing.assert_array_equal(result.hist, np.histogram(trace[:, 1] - result.estimate.impedance, bins=30)[0])


def test_bootstrap_sampling_owns_reference_when_estimator_reuses_smoothing_buffer(options, monkeypatch):
    strategy = _WithSinglePole._estimators["single_pole"]
    trace = options["data"].copy()
    trace[:, 1] += np.random.default_rng(72).normal(0.0, 0.02, len(trace))
    smoothed = np.empty(len(trace))
    seen = []

    def estimate_into_buffer(evaluation):
        def estimate():
            model = _estimate(evaluation.parameters)
            seen.append(model.data.copy())
            smoothed[:] = model.estimate.impedance
            model.estimate = model.estimate._replace(impedance=smoothed)
            return model
        return estimate

    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators, "single_pole": strategy._replace(bind=estimate_into_buffer),
    })
    original = _estimate({**options, "data": trace}).estimate
    evaluation.bootstrap_module({
        **options, "data": trace, "evaluation_type": "bootstrap_single_pole", "bootstrap_mode": "from_data",
    })
    rng = np.random.default_rng(options["random_seed"])
    width = abs(evaluation.parameters["expected_var"])
    for replica in seen[1:]:
        np.testing.assert_array_equal(replica[:, 0], np.exp(original.impedance_log_time))
        np.testing.assert_array_equal(replica[:, 1], original.impedance + rng.normal(0.0, width, len(trace)))
    assert len(seen) == options["repetitions"] + 1


@pytest.mark.parametrize("reuse", [False, True])
def test_optimization_uses_the_selected_identification(options, reuse, monkeypatch):
    options = {
        **options, "identification_type": "single_pole",
        "struc_init_method": "x_sampling", "opt_model_layers": 2, "opt_method": "Powell",
    }
    source = _estimate(options)
    identification = _identification(source)
    expected = SimpleNamespace()
    refine_identification(identification, expected, lambda: options)
    evaluation = _WithSinglePole()

    def unexpected_identification():
        pytest.fail("the standard estimator must not run")

    monkeypatch.setattr(evaluation, "_standard_module", unexpected_identification)
    if reuse:
        def unexpected_reidentification(_parameters):
            pytest.fail("a completed model must not be identified again")
        monkeypatch.setattr(__name__ + "._estimate", unexpected_reidentification)
        options = {**options, "model": source}
    fit = evaluation.optimization_module(options)
    for field in ("opt_imp", "opt_log_time", "cau_res_opt", "back_imp", "theo_impedance", "fin_res_diff"):
        np.testing.assert_array_equal(getattr(fit, field), getattr(expected, field))
    assert "model" not in evaluation.parameters
    if reuse:
        assert fit is not source and source.time_spec is None
        assert not np.shares_memory(fit.opt_imp, source.impedance)
        assert not np.shares_memory(fit.cau_res_opt, source.estimate.resistance)


def test_reused_custom_fit_preserves_a_response_grid_independent_from_its_spectrum(options, monkeypatch):
    strategy = _WithSinglePole._estimators["single_pole"]

    def projected_response(model):
        result = strategy.response(model)
        return LogResponse(result.log_time[1::2], result.derivative[1::2])

    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators, "single_pole": strategy._replace(response=projected_response),
    })
    model = _estimate(options)
    fit = evaluation.optimization_module({
        **options, "model": model, "identification_type": "single_pole",
        "struc_init_method": "x_sampling", "opt_model_layers": 2,
    })
    expected = projected_response(model)
    source_time = np.exp(expected.log_time)
    impulse = expected.derivative / source_time
    model.estimate.derivative[:] = 0.0
    prediction = evaluation.temperature_prediction_module({
        "model": fit, "evaluation_type": "standard", "power_data": np.array([[0., 1.], [2., 1.]]),
    })
    np.testing.assert_array_equal(prediction.reference_time, source_time)
    np.testing.assert_array_equal(prediction.reference_impulse_response, impulse)


@pytest.mark.parametrize("count, message", [(0, "received 0"), (1, "received 1"), (3, "more bootstrap replicas")])
def test_bootstrap_reducer_rejects_mismatched_replica_counts(count, message):
    values = np.array([1., 2.])
    replica = ReplicaResult(*(values,) * 7)
    output = StructureFunction({})
    with pytest.raises(ValueError, match=message):
        run_bootstrap(output, 2, [replica] * count, lambda *args: pytest.fail("incomplete aggregate"))
    assert "boot" not in output.data_handlers


def test_generated_bootstrap_name_cannot_be_shadowed():
    original = _WithSinglePole._estimators["standard"]
    strategies = {**_WithSinglePole._estimators, "bootstrap_standard": _WithSinglePole._estimators["single_pole"]}
    assert resolve_estimator(strategies, "bootstrap_standard") is None
    assert resolve_estimator(strategies, "bootstrap_standard", bootstrap=True) is original
    assert resolve_estimator(strategies, "bootstrap_bootstrap_standard", bootstrap=True) is None


@pytest.mark.parametrize("shift", [False, True])
def test_bootstrap_uses_an_independent_spectrum_axis(options, monkeypatch, tmp_path, shift):
    strategy = _WithSinglePole._estimators["single_pole"]
    spectrum_grid = np.array([-4., -2., 0.])
    calls = 0

    def project_spectrum(model):
        nonlocal calls
        calls += 1
        replica = strategy.replica(model)
        grid = spectrum_grid + 0.1 if shift and calls == 2 else spectrum_grid
        return replica._replace(spectrum=np.array([0., replica.resistance[-1], 0.]), spectrum_log_time=grid)

    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators, "single_pole": strategy._replace(replica=project_spectrum),
    })
    options = {
        **options, "evaluation_type": "bootstrap_single_pole", "bootstrap_mode": "from_theo",
        "save_boot_time_spec": True, "save_boot_sum_time_spec": True, "output_dir": str(tmp_path),
    }
    if shift:
        with pytest.raises(ValueError, match="replica 2 has a different spectrum grid"):
            evaluation.bootstrap_module(options)
        return

    result = evaluation.bootstrap_module(options)
    assert len(result.boot_deriv_time) == options["log_time_size"]
    np.testing.assert_array_equal(result.boot_spectrum_time, spectrum_grid)
    np.testing.assert_array_equal(bootstrap_comparison(result).log_time_constants, spectrum_grid)
    evaluation.save_as_csv()
    for prefix in ("820", "830"):
        path, = (tmp_path / result.label / "csv").glob(f"{prefix}_*.csv")
        np.testing.assert_array_equal(np.loadtxt(path)[:, 0], np.exp(spectrum_grid))


@pytest.mark.parametrize("grid", [[-4., 0., -2.], [-4., -2., -2.], [-4., -2., np.inf]])
def test_bootstrap_rejects_an_invalid_independent_spectrum_grid(grid):
    values = np.array([1., 2., 3.])
    replica = ReplicaResult(*(values,) * 7, spectrum_log_time=np.array(grid))
    output = StructureFunction({})
    with pytest.raises(ValueError, match="replica 1 requires a finite, increasing spectrum grid"):
        run_bootstrap(output, 1, [replica], lambda *args: pytest.fail("invalid spectrum must not aggregate"))
    assert not hasattr(output, "boot_results_timeconst")


@pytest.mark.parametrize(
    "axis, name, reuse_storage",
    [("impedance_log_time", "impedance", False), ("response_log_time", "response", True)],
)
def test_bootstrap_rejects_shifted_replica_grids(options, monkeypatch, axis, name, reuse_storage):
    strategy = _WithSinglePole._estimators["single_pole"]
    first_grid = None

    def project_shifted(model):
        nonlocal first_grid
        result = strategy.replica(model)
        grid = getattr(result, axis)
        if first_grid is None:
            first_grid = grid
            return result
        if reuse_storage:
            first_grid += 0.125
            grid = first_grid
        else:
            grid = grid + 0.125
        return result._replace(**{axis: grid})

    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators,
        "single_pole": strategy._replace(replica=project_shifted),
    })
    with pytest.raises(ValueError, match=f"Bootstrap replica 2 has a different {name} grid"):
        evaluation.bootstrap_module({
            **options, "evaluation_type": "bootstrap_single_pole", "bootstrap_mode": "from_theo",
        })

    reference, = evaluation.modules.values()
    assert "boot" not in reference.data_handlers
    assert not hasattr(reference, "boot_deriv_time")
    assert np.any(reference.boot_results_imp[0])
    assert not np.any(reference.boot_results_imp[1:])


def test_bootstrap_accepts_legacy_column_vectors(options, monkeypatch):
    strategy = _WithSinglePole._estimators["single_pole"]
    calls = 0

    def project_columns(model):
        nonlocal calls
        calls += 1
        result = strategy.replica(model)
        dtype = np.float32 if calls < 3 else np.float64
        return result._replace(
            impedance_log_time=result.impedance_log_time.astype(np.float32).astype(dtype)[:, None],
            impedance=result.impedance[:, None],
            response_log_time=result.response_log_time.astype(np.float32).astype(dtype)[:, None],
            derivative=result.derivative[:, None],
            spectrum=result.spectrum[:, None],
        )

    options = {**options, "evaluation_type": "bootstrap_single_pole", "bootstrap_mode": "from_theo"}
    expected = _WithSinglePole().bootstrap_module(options)
    evaluation = _WithSinglePole()
    monkeypatch.setattr(evaluation, "_estimators", {
        **evaluation._estimators,
        "single_pole": strategy._replace(replica=project_columns),
    })
    result = evaluation.bootstrap_module(options)
    assert calls == 3
    for field in ("boot_results_imp", "boot_results_deriv", "boot_results_timeconst"):
        np.testing.assert_array_equal(getattr(result, field), getattr(expected, field))
    for field in ("boot_imp_time", "boot_deriv_time"):
        grid = getattr(result, field)
        assert grid.dtype == np.float64
        np.testing.assert_array_equal(grid, getattr(expected, field).astype(np.float32))


@pytest.mark.parametrize("bootstrap", [False, True])
def test_third_estimator_comparison_projects_raw_or_cumulative_spectra(options, bootstrap):
    evaluation = _WithSinglePole()
    result = evaluation.comparison_module({
        **options, "evaluation_type": "bootstrap_single_pole" if bootstrap else "single_pole",
        "iterable_keywords": ["log_time_size"], "log_time_size": [400],
    })
    row = evaluation.modules["pole_log_time_size_0"]
    if bootstrap:
        _check_bootstrap(row, row.theo_log_time, row.theo_impedance, row.theo_impedance[-1] / 50.0, 400)
        reference = row
        axis = row.boot_deriv_time
        spectrum = row.boot_sum_time_spec_av
        resistance, capacitance = row.boot_struc_res_fine, row.boot_struc_cap_av
    else:
        assert isinstance(row, _PoleModel)
        reference = evaluation.modules["pole"]
        axis = row.estimate.response_log_time
        spectrum = np.cumsum(row.estimate.spectrum)
        resistance, capacitance = row.estimate.resistance, row.estimate.capacitance
    np.testing.assert_allclose(result.time_const_comparison, [
        l2_norm_time_const(reference.theo_log_time, reference.theo_time_const, axis, spectrum, sum_given=True),
    ])
    np.testing.assert_allclose(result.structure_comparison, [
        norm_structure(reference.theo_int_cau_res, reference.theo_int_cau_cap, resistance, capacitance),
    ])
    np.testing.assert_allclose(result.total_resist_diff, [abs(resistance[-1] - reference.theo_int_cau_res[-1])])


def test_third_estimator_prediction_uses_its_response(options):
    power = np.array([[0.0, 1.0], [2.0, 1.0]])
    result = _WithSinglePole().temperature_prediction_module({
        **options, "power_data": power, "lin_sampling_period": 2e-4,
    })
    assert isinstance(result, _PoleModel) and result.imp_deriv_interp is None
    np.testing.assert_allclose(
        result.reference_impulse_response, 2.0 * np.exp(-result.reference_time / _TAU) / _TAU,
    )
    times = np.array([0.025, 0.1, 0.3, 1.0])
    predicted = np.interp(times, result.lin_time_pos, result.predicted_temperature)
    np.testing.assert_allclose(predicted, -2.0 * np.expm1(-times / _TAU), rtol=0.02, atol=0.002)

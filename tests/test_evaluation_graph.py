"""Contracts for the opt-in graph over the real MOSFET thermal transient."""

from collections import Counter

import gmpy2
import numpy as np
import pytest
import warnings
from scipy.signal import fftconvolve

from PyRth import Evaluation
from PyRth import _evaluation_graph as graph
from PyRth.transient_core import StructureFunction
from PyRth._workflows import run_deconvolution
from PyRth.transient_optimizer import TransientOptimizer
from PyRth.utils.perf_monitor import PerformanceMonitor
from tests.data.measurement_data import MOSFET_CALIB_DATA, MOSFET_TIM_DATA


def mosfet_nodes():
    source = graph.Identify(
        MOSFET_TIM_DATA, input_mode="volt", calibration_data=MOSFET_CALIB_DATA,
        fit_limits=(5e-4, 1e-3), grid_size=80, bayesian_steps=18,
    )
    fit = graph.Optimize(source, (1e-7, 100.), 300, 0.07, 2, 5e-4, "x_sampling")
    power = graph.Excitation(np.array([[0., 0.], [0.05, 1.], [0.19, 1.], [0.8, 0.]]), 0.004)
    return source, fit, graph.Predict(source, power), graph.Predict(fit, power)


def identification_parameters(node):
    lower, upper = node.fit_limits
    return dict(
        data=node.measurement, calib=node.calibration, input_mode=node.input_mode,
        lower_fit_limit=lower, upper_fit_limit=upper, power_step=node.power_step,
        optical_power=node.optical_power, log_time_size=node.grid_size, bay_steps=node.bayesian_steps,
    )


def direct_identification(node):
    measured = StructureFunction(identification_parameters(node))
    measured.perf_monitor = PerformanceMonitor()
    measured.make_z()
    run_deconvolution(measured)
    measured.foster_network()
    measured.lanczos()
    return measured


def direct_fit(node, measured):
    solver = TransientOptimizer()
    grid = np.linspace(*np.log(node.time_range), node.grid_size)
    init_r, init_c = solver.struc_x_sample(measured.int_cau_res, measured.int_cau_cap, node.layers)
    start = np.searchsorted(measured.time, node.minimum_time)
    r, c, _ = solver.optimize_to_imp(
        init_r, init_c, grid, measured.impedance[start:] - measured.step_offset, measured.log_time[start:],
        node.contour_angle, node.method,
    )
    r = solver.sort_and_lim_diff(r)
    c = solver.sort_and_lim_diff(c)
    spectrum = solver.struc_to_time_const(grid, node.contour_angle, r, c)
    derivative, impedance = solver.time_const_to_imp(grid, spectrum)
    return grid, derivative, impedance, r, c


def direct_prediction(log_time, logarithmic_derivative, excitation):
    power = excitation.power
    impulse_time = np.exp(log_time)
    impulse = logarithmic_derivative / impulse_time
    end = power[-1, 0] + impulse_time[-1]
    samples = int((end - -end) / excitation.sampling_period)
    grid, dt = np.linspace(-end, end, samples, retstep=True)
    sampled_power = np.interp(grid, power[:, 0], power[:, 1], left=0.)
    sampled_impulse = np.interp(grid, impulse_time, impulse, left=0., right=0.)
    start = samples // 2 - 1
    return grid[start:], (fftconvolve(sampled_power, sampled_impulse, mode="same") * dt)[start:]


def assert_prediction(result, reference):
    time, temperature = reference
    np.testing.assert_array_equal(result.time.array, time)
    np.testing.assert_array_equal(result.temperature.array, temperature)


@pytest.mark.parametrize("optimized_first", [False, True])
def test_mosfet_fanout_uses_explicit_models_and_ignores_registry(optimized_first, monkeypatch):
    source, fit, original, fitted = mosfet_nodes()
    measured = direct_identification(source)
    theo_time, theo_derivative, theo_impedance, r, c = direct_fit(fit, measured)

    legacy = Evaluation()
    unrelated = legacy.standard_module({"data": np.array([[1., 0.], [2., 1.]]), "only_make_z": True})
    counters = legacy.module_counters.copy()

    def forbid_evaluation(*args, **kwargs):
        pytest.fail("the graph entered an Evaluation hook")

    monkeypatch.setattr(Evaluation, "_standard_module", forbid_evaluation)
    monkeypatch.setattr(Evaluation, "_optimization_module", forbid_evaluation)
    execution = graph.Execution(graph.Plan((original, fitted, fit, source)))
    for node in ((fitted, original) if optimized_first else (original, fitted)):
        execution.predict(node)
    standard_result = execution.predict(original)
    fitted_result = execution.predict(fitted)
    np.testing.assert_array_equal(standard_result.model.impedance.array, measured.impedance)
    np.testing.assert_array_equal(fitted_result.model.impedance.array, theo_impedance)
    np.testing.assert_array_equal(fitted_result.model.resistances.array, r)
    np.testing.assert_array_equal(fitted_result.model.capacitances.array, c)
    assert_prediction(standard_result, direct_prediction(
        measured.response_log_time, measured.imp_deriv_interp, original.excitation,
    ))
    assert_prediction(fitted_result, direct_prediction(theo_time, theo_derivative, fitted.excitation))
    sample_times = np.array([0.1, 0.2, 0.7])
    original_samples = np.interp(sample_times, standard_result.time.array, standard_result.temperature.array)
    fitted_samples = np.interp(sample_times, fitted_result.time.array, fitted_result.temperature.array)
    assert np.max(np.abs(original_samples - fitted_samples)) > 0.01
    assert standard_result.source is original and standard_result.model.source is source
    assert fitted_result.source is fitted and fitted_result.model.source is fit
    assert fitted_result.model.identification is standard_result.model
    assert list(legacy.modules.values()) == [unrelated]
    assert legacy.module_counters == counters


@pytest.mark.parametrize("use_fit", [False, True])
def test_graph_and_legacy_match_for_equivalent_options(use_fit):
    source, fit, original, fitted = mosfet_nodes()
    params = identification_parameters(source)
    node = fitted if use_fit else original
    params.update(
        evaluation_type="optimization" if use_fit else "standard",
        power_data=node.excitation.power.copy(), lin_sampling_period=node.excitation.sampling_period,
    )
    if use_fit:
        assert fit.minimum_time == params["lower_fit_limit"]
        params.update(
            theo_time=fit.time_range, theo_time_size=fit.grid_size, theo_delta=fit.contour_angle,
            opt_model_layers=fit.layers, struc_init_method=fit.initial_model, opt_method=fit.method,
            opt_use_extrapolate=False,
        )

    legacy = Evaluation()
    result = legacy.temperature_prediction_module(params)
    graph_result = graph.Execution(graph.Plan((source, fit, original, fitted))).predict(node)
    assert_prediction(graph_result, (result.lin_time_pos, result.predicted_temperature))
    assert legacy.modules[result.label] is result
    assert "prediction" in result.data_handlers
    assert np.shares_memory(result.power_t, params["power_data"])
    if use_fit:
        if result.step_offset:
            start = np.searchsorted(result.time, fit.minimum_time)
            np.testing.assert_array_equal(result.opt_imp, result.impedance[start:] - result.step_offset)
        else:
            assert np.shares_memory(result.opt_imp, result.impedance)
        assert result.cau_res_opt is result.int_cau_res


def test_reuse_changed_excitation_and_failed_retry(monkeypatch):
    source, fit, original, fitted = mosfet_nodes()
    counts = Counter()

    def spy(name, fn):
        def count(node, *args):
            counts[node] += 1
            return fn(node, *args)
        monkeypatch.setattr(graph, name, count)

    spy("_identify", graph._identify)
    spy("_optimize", graph._optimize)
    spy("_predict", graph._predict)
    execution = graph.Execution(graph.Plan((fitted, fit, source, original)))
    original_result = execution.predict(original)
    first_fit = execution.predict(fitted)
    identity = first_fit.model.identification
    assert identity.impedance._external is None
    assert identity.response.derivative._external is None
    assert first_fit.model.response.derivative._external is None
    assert first_fit.temperature._external is None
    assert execution.predict(original) is original_result
    assert execution.predict(fitted) is first_fit
    assert counts == {source: 1, fit: 1, original: 1, fitted: 1}
    replacement = graph.Excitation(np.array([[0., 0.], [0.05, 3.], [0.8, 0.]]), 0.005)
    execution.replace_excitation(fitted, replacement)

    def fail_convolution(*args):
        raise ArithmeticError("injected convolution failure")

    with monkeypatch.context() as patch:
        patch.setattr(graph, "fftconvolve", fail_convolution)
        with pytest.raises(ArithmeticError, match="injected"):
            execution.predict(fitted)
        assert execution.predict(original) is original_result
    new_result = execution.predict(fitted)
    assert new_result is not first_fit
    assert new_result.model is first_fit.model
    assert new_result.excitation is replacement
    assert_prediction(new_result, direct_prediction(
        new_result.model.response.log_time.array, new_result.model.response.derivative.array, replacement,
    ))
    execution.replace_excitation(fitted, replacement)
    assert execution.predict(fitted) is new_result
    assert counts == {source: 1, fit: 1, original: 1, fitted: 3}


def test_failure_in_fit_leaves_identification_available(monkeypatch):
    source, fit, original, fitted = mosfet_nodes()
    execution = graph.Execution(graph.Plan((source, fit, original, fitted)))

    def fail_refinement(*args):
        raise ArithmeticError("injected fit failure")

    with monkeypatch.context() as patch:
        patch.setattr(graph, "refine_identification", fail_refinement)
        with pytest.raises(ArithmeticError, match="injected"):
            execution.predict(fitted)
        original_result = execution.predict(original)
    assert execution.predict(fitted).model.identification is original_result.model


def test_array_snapshots_and_views_reject_mutation_and_isolate_metadata():
    data = MOSFET_TIM_DATA.copy()
    calibration = MOSFET_CALIB_DATA.copy()
    raw_power = np.array([[0., 0.], [0.5, 1.], [1., 0.]])
    source = graph.Identify(data, "volt", calibration, (5e-4, 1e-3), grid_size=80, bayesian_steps=18)
    power = graph.Excitation(raw_power, 0.01)
    node = graph.Predict(source, power)
    execution = graph.Execution(graph.Plan((node, source)))
    data[:, 1] = 0.
    calibration[:, 1] = 0.
    raw_power[:, 1] = 0.
    np.testing.assert_array_equal(source.measurement, MOSFET_TIM_DATA)
    np.testing.assert_array_equal(source.calibration, MOSFET_CALIB_DATA)
    result = execution.predict(node)

    for array in (source.measurement, source.calibration, power.power, result.temperature.array,
                  result.model.impedance.array, result.model.response.derivative.array):
        with pytest.raises(ValueError):
            array.flat[0] = 0.
        with pytest.raises(ValueError):
            array.setflags(write=True)
        # Follow the public NumPy base chain, rather than only testing the flag
        # on the outer view. A memoryview can reveal a writable ndarray via obj.
        cursor = array
        while isinstance(cursor, (np.ndarray, memoryview)):
            cursor = cursor.base if isinstance(cursor, np.ndarray) else cursor.obj
        assert isinstance(cursor, bytes)
    edited_view = source.measurement
    derivative_view = result.model.response.derivative.array
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting the shape", category=DeprecationWarning)
        edited_view.shape = (-1,)
        derivative_view.shape = (1, -1)
        derivative_view.base.shape = (1, -1)
    assert source.measurement.shape == MOSFET_TIM_DATA.shape
    assert result.model.response.derivative.array.ndim == 1
    assert np.shares_memory(derivative_view, result.model.response.derivative.array)
    assert not np.shares_memory(derivative_view, result.model.response.derivative._buffer)
    assert execution.predict(node) is result

    # A new upstream source requires a new plan/context.
    changed = np.column_stack((result.model.time.array, 2 * result.model.impedance.array))
    rebuilt = graph.Identify(changed, grid_size=80, bayesian_steps=18)
    with pytest.raises(ValueError, match="outside this plan"):
        execution.identify(rebuilt)
    rebuilt_result = graph.Execution(graph.Plan((rebuilt,))).identify(rebuilt)
    np.testing.assert_array_equal(rebuilt_result.impedance.array, changed[:, 1])
    assert execution.predict(node) is result


def test_invalid_plans_and_references_fail_before_math(monkeypatch):
    source, fit, original, fitted = mosfet_nodes()

    def unexpected_math(*args):
        pytest.fail("invalid node reached math")

    for name in ("_identify", "_optimize", "_predict"):
        monkeypatch.setattr(graph, name, unexpected_math)
    with pytest.raises(ValueError, match="duplicate"):
        graph.Plan((source, source))
    with pytest.raises(ValueError, match="identification node"):
        graph.Plan((fit, fitted))
    with pytest.raises(ValueError, match="model node"):
        graph.Plan((source, fitted))
    incompatible = graph.Predict(original, original.excitation)
    with pytest.raises(ValueError, match="model node"):
        graph.Plan((source, original, incompatible))
    bad_cutoff = graph.Optimize(source, (1e-7, 100.), 300, 0.07, 2, 1e9)
    with pytest.raises(ValueError, match="fit window"):
        graph.Plan((source, bad_cutoff))
    with pytest.raises(ValueError, match="excitation"):
        graph.Plan((source, graph.Predict(source, object())))
    with pytest.raises(ValueError, match="strictly increasing"):
        graph.Excitation(np.array([[1., 0.], [0., 0.]]), 0.01)
    execution = graph.Execution(graph.Plan((source, fit, original)))
    with pytest.raises(ValueError, match="outside this plan"):
        execution.predict(fitted)
    with pytest.raises(ValueError, match="wrong kind"):
        execution.optimize(source)


def test_identification_restores_mpfr_precision_after_a_failed_stage(monkeypatch):
    source, _, _, _ = mosfet_nodes()
    execution = graph.Execution(graph.Plan((source,)))

    def fail_identification(module):
        raise ArithmeticError("injected identification failure")

    context = gmpy2.get_context()
    previous = context.precision
    context.precision = 167
    try:
        with monkeypatch.context() as patch:
            patch.setattr(StructureFunction, "foster_network", fail_identification)
            with pytest.raises(ArithmeticError, match="injected"):
                execution.identify(source)
            assert context.precision == 167
        execution.identify(source)
        assert context.precision == 167
    finally:
        context.precision = previous

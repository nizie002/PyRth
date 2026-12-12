"""Contract checks for the mutable result and evaluation session."""

from collections import UserDict
from dataclasses import fields
from inspect import Parameter, signature

import gmpy2
import numpy as np
import pytest

from PyRth import Evaluation
from PyRth import transient_scripts
from PyRth.transient_core import StructureFunction
from PyRth.transient_defaults import EvalDefaults, OutputDefaults, StructureParameters


def trace(dtype=np.float64):
    time = np.geomspace(1e-6, 2.0, 250)
    return np.column_stack((time, -2.0 * np.expm1(-time / 0.1))).astype(dtype)


def test_facade_identity_and_signatures():
    assert Evaluation is transient_scripts.Evaluation
    assert transient_scripts.StructureFunction is StructureFunction
    assert list(signature(Evaluation).parameters) == []
    for name in (
        "standard_module", "standard_module_set", "optimization_module",
        "theoretical_module", "bootstrap_module", "comparison_module",
        "temperature_prediction_module",
    ):
        assert list(signature(getattr(Evaluation(), name)).parameters) == ["parameters"]
    assert {f.name for f in fields(StructureParameters)} == {
        f.name for cls in (EvalDefaults, OutputDefaults) for f in fields(cls)
    }


@pytest.mark.parametrize("as_dataclass", [False, True])
def test_structure_input_isolation_and_live_array_aliases(as_dataclass):
    measurement = trace(np.float32)
    kwargs = dict(data=measurement, only_make_z=True)
    params = StructureParameters(**kwargs) if as_dataclass else UserDict(kwargs)
    module = StructureFunction(params)
    assert module.time_spec is None
    assert module.cau_res.shape == (0,)
    assert not hasattr(module, "back_imp")
    assert module.make_z() is None
    assert module.impedance.dtype == np.float32
    assert np.shares_memory(module.impedance, module.data)
    module.impedance[0] = 123
    assert module.data[0, 1] == 123
    assert measurement[0, 1] != 123


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_derivative_axes_and_repeated_stage(dtype):
    module = StructureFunction({
        "data": trace(dtype), "log_time_size": 80,
        "pad_factor_pre": 0.1, "pad_factor_after": 0.2,
    })
    module.make_z()
    assert module.z_fit_deriv() is None
    assert module.imp_smooth.shape == module.log_time_interp.shape == (80,)
    assert module.imp_deriv_interp.shape == module.log_time_pad.shape == (104,)
    assert module.imp_smooth_full.shape == (250,)
    derivative = module.imp_deriv_interp.copy()
    # SURE receives a standard deviation in impedance units, so doubling
    # both the data and the noise scale preserves the selected windows.
    module.impedance *= 2
    module.expected_var = 0.18
    module.z_fit_deriv()
    np.testing.assert_allclose(module.imp_deriv_interp, derivative * 2)


def test_zero_derivative_failure_publishes_kernel_outputs():
    module = StructureFunction({"log_time_size": 60})
    module.impedance = np.linspace(2.0, 1.0, 250)
    module.log_time = np.linspace(-12, 1, 250)
    with pytest.raises(ValueError, match="Impedance derivative is empty"):
        module.z_fit_deriv()
    assert module.imp_smooth.shape == (60,)
    assert module.pad_time_size == len(module.imp_deriv_interp)
    assert not np.any(module.imp_deriv_interp)
    assert module.bz_curve.size == 0


def test_reused_evaluation_and_collision_registration():
    evaluation = Evaluation()
    original_parameters = evaluation.parameters
    first = evaluation.standard_module({"data": trace().tolist(), "only_make_z": True, "label": "x"})
    assert evaluation.parameters is not original_parameters
    second = evaluation.standard_module({})
    third = evaluation.standard_module({})
    assert [first.label, second.label, third.label] == ["x", "x_1", "x_1"]
    assert list(evaluation.modules) == ["x", "x_1"]
    assert evaluation.modules["x"] is first and evaluation.modules["x_1"] is third
    assert evaluation.io_manager.modules is evaluation.modules
    with pytest.raises(TypeError, match="must be provided as a dictionary"):
        evaluation.standard_module(UserDict())


def test_failed_set_keeps_second_parameters_and_first_normalization():
    evaluation = Evaluation()
    with pytest.raises(ValueError, match="Data has not been given"):
        evaluation.standard_module_set({
            "label": "series", "evaluation_type": "standard", "iterable_keywords": ["data"],
            "data": [trace(), None], "only_make_z": True,
            "normalize_impedance_to_previous": True,
        })
    assert evaluation.set_length == 1
    assert evaluation.parameters["data"] is None
    assert "iterable_keywords" not in evaluation.parameters
    assert evaluation.stored_early_zth is not None
    assert not evaluation.modules


def test_standard_spectrum_only_reconstructs_without_cauer():
    evaluation = Evaluation()
    module = evaluation.standard_module({
        "data": trace(), "deconv_mode": "bayesian", "calc_struc": False, "perf_eval": True,
        "save_back_impedance": True, "bay_steps": 12, "log_time_size": 60,
    })
    assert evaluation.modules[module.label] is module
    assert module.data_handlers == {"impedance", "perf", "time_spec"}
    assert module.cau_res.size == 0
    assert module.back_imp.shape == module.back_imp_deriv.shape == module.log_time_pad.shape
    assert np.isfinite(module.back_imp).all()
    assert [name for name, _ in module.perf_monitor.spans()] == [
        "make_z", "z_fit_deriv", "bayesian_deconvolution", "foster_network",
    ]


def test_failed_backward_stage_keeps_standard_normalization(monkeypatch):
    evaluation = Evaluation()

    def fail_reconstruction(self, log_time, time_spec):
        assert len(log_time) == len(time_spec)
        assert evaluation.stored_early_zth is not None
        raise ArithmeticError("backward reconstruction failed")

    monkeypatch.setattr(transient_scripts.trop.TransientOptimizer, "time_const_to_imp", fail_reconstruction)
    with pytest.raises(ArithmeticError, match="backward reconstruction failed"):
        evaluation.standard_module({
            "data": trace(), "deconv_mode": "bayesian", "normalize_impedance_to_previous": True,
            "save_back_impedance": True, "bay_steps": 12, "log_time_size": 60,
        })
    assert evaluation.parameters["save_back_impedance"] is True
    assert evaluation.stored_early_zth is not None
    assert not evaluation.modules


@pytest.mark.parametrize("use_extrapolated", [True, False])
def test_optimization_keeps_identification_views(use_extrapolated):
    evaluation = Evaluation()
    unrelated = evaluation.standard_module({"data": trace() * (1., 3.), "only_make_z": True})
    fitted = evaluation.optimization_module({
        "data": trace(), "deconv_mode": "bayesian", "only_make_z": False, "label": "fitted", "bay_steps": 12,
        "log_time_size": 60, "lower_fit_limit": 0.02,
        "opt_use_extrapolate": use_extrapolated, "struc_init_method": "x_sampling",
        "opt_model_layers": 2, "theo_time": [1e-6, 2.], "theo_time_size": 200,
        "theo_delta": 0.08,
    })
    start = 0 if use_extrapolated else np.searchsorted(fitted.time, 0.02)
    np.testing.assert_array_equal(fitted.opt_log_time, fitted.log_time[start:])
    np.testing.assert_array_equal(fitted.opt_imp, fitted.impedance[start:])
    assert fitted.cau_res_opt is fitted.int_cau_res
    assert fitted.cau_cap_opt is fitted.int_cau_cap
    assert np.shares_memory(fitted.opt_log_time, fitted.log_time)
    assert np.shares_memory(fitted.opt_imp, fitted.impedance)
    fitted.opt_imp[0] = 123.
    assert fitted.impedance[start] == 123.
    assert list(evaluation.modules.values()) == [unrelated, fitted]


def test_optimization_cutoff_failure_keeps_identification_and_grid(monkeypatch):
    evaluation = Evaluation()
    identify = evaluation._standard_module
    identified = []

    def retain_identification():
        module = identify()
        identified.append(module)
        return module

    monkeypatch.setattr(evaluation, "_standard_module", retain_identification)
    with pytest.raises(ValueError, match="lower_fit_limit exceeds the measured time range"):
        evaluation.optimization_module({
            "data": trace(), "bay_steps": 12, "log_time_size": 60, "lower_fit_limit": 20.,
            "opt_use_extrapolate": False, "normalize_impedance_to_previous": True,
            "theo_time": [1e-6, 2.], "theo_time_size": 200,
        })
    module, = identified
    np.testing.assert_array_equal(module.theo_log_time, np.linspace(np.log(1e-6), np.log(2.), 200))
    assert module.data_handlers == {"impedance", "time_spec", "structure"}
    assert evaluation.stored_early_zth is not None
    assert not evaluation.modules


def test_failed_inverse_specs_retains_live_parameters():
    evaluation = Evaluation()
    with pytest.raises(ValueError, match="theo_capacitances must be provided"):
        evaluation.theoretical_module({"theo_inverse_specs": {"theo_resistances": [1.0]}})
    assert "theo_inverse_specs" not in evaluation.parameters
    assert evaluation.parameters["theo_resistances"] == [1.0]


def test_successful_theory_publishes_override_then_restores_outer_parameters():
    evaluation = Evaluation()
    outer = [1.]
    overrides = {"theo_resistances": [2.], "theo_capacitances": [0.2], "label": "reference"}
    module = evaluation.theoretical_module({
        "label": "outer", "theo_resistances": outer, "theo_capacitances": [0.1],
        "theo_time_size": 100, "theo_inverse_specs": overrides,
    })
    assert evaluation.modules == {"reference": module}
    assert module.theo_resistances == [2.]
    assert evaluation.parameters["label"] == "outer"
    assert evaluation.parameters["theo_resistances"] is outer
    assert evaluation.parameters["theo_inverse_specs"] is overrides


def test_precision_belongs_to_the_active_mpfr_context():
    previous = gmpy2.get_context().precision
    try:
        first = StructureFunction({"precision": 100})
        StructureFunction({"precision": 173})
        assert first.precision == 100
        assert gmpy2.get_context().precision == 173
        first.therm_resist_fost = np.array([0.75])
        first.therm_capa_fost = np.array([0.5])
        first.mpfr_foster_impedance()
        assert first.mpfr_resist_fost[0].precision == 173
    finally:
        gmpy2.get_context().precision = previous


def test_sweep_restarts_a_factory_and_consumes_one_shot_iterators():
    evaluation = Evaluation()
    calls = []

    def data_factory():
        calls.append(None)
        return iter([trace(), trace()])

    params = {
        "label": "factory", "evaluation_type": "standard",
        "iterable_keywords": ["data"], "only_make_z": True,
    }
    modules = evaluation.standard_module_set({**params, "data": data_factory})
    assert len(calls) == 2
    assert [module.label for module in modules] == ["factory_data_0", "factory_data_1"]
    assert evaluation.standard_module_set({**params, "data": iter([trace()])}) == []
    assert evaluation.set_length == 0


def test_sweep_length_failure_preserves_previous_count_and_registry():
    evaluation = Evaluation()
    existing = evaluation.standard_module_set({
        "label": "set", "evaluation_type": "standard", "iterable_keywords": ["data"],
        "data": [trace()], "only_make_z": True,
    })
    with pytest.raises(ValueError, match="Iterables do not have the same length"):
        evaluation.standard_module_set({
            "label": "bad", "evaluation_type": "standard",
            "iterable_keywords": ["data", "power_step"], "data": [trace()], "power_step": [1., 2.],
        })
    assert evaluation.set_length == 1
    assert list(evaluation.modules.values()) == existing
    assert "iterable_keywords" not in evaluation.parameters


def test_bootstrap_retains_seeded_trace_and_registered_reference_on_failure(monkeypatch):
    evaluation = Evaluation()
    identify = evaluation._standard_module
    sampled = []

    def fail_second_replica():
        sampled.append(evaluation.parameters["data"].copy())
        if len(sampled) == 2:
            raise ArithmeticError("second replica failed")
        return identify()

    monkeypatch.setattr(evaluation, "_standard_module", fail_second_replica)
    with pytest.raises(ArithmeticError, match="second replica failed"):
        evaluation.bootstrap_module({
            "label": "reference", "repetitions": 3, "random_seed": 193,
            "theo_resistances": [2.], "theo_capacitances": [0.1],
            "theo_time": [1e-6, 2.], "theo_time_size": 400, "theo_delta": 0.08,
            "log_time_size": 120, "bay_steps": 12, "signal_to_noise_ratio": 50,
            "evaluation_type": "bootstrap_standard", "bootstrap_mode": "from_theo",
        })

    reference, = evaluation.modules.values()
    rng = np.random.default_rng(193)
    width = reference.theo_impedance[-1] / 50
    for data in sampled:
        noise = rng.normal(0., width, len(reference.theo_impedance))
        np.testing.assert_array_equal(data[:, 0], np.exp(reference.theo_log_time))
        np.testing.assert_array_equal(data[:, 1], reference.theo_impedance + noise)
    assert reference.boot_results_struc_res[1:] == [0, 0]
    assert reference.boot_results_struc_cap[1:] == [0, 0]
    assert "boot" not in reference.data_handlers


@pytest.mark.parametrize("repetitions, error", [(0, ValueError), (-3, ValueError), (1.5, TypeError)])
def test_bootstrap_rejects_invalid_repetitions_before_preparing_reference(repetitions, error, monkeypatch):
    evaluation = Evaluation()

    def unexpected_reference(*args):
        pytest.fail("an invalid replica count must fail before preparing a reference")

    monkeypatch.setattr(evaluation, "theoretical_module", unexpected_reference)
    monkeypatch.setattr(evaluation, "_standard_module", unexpected_reference)
    with pytest.raises(error):
        evaluation.bootstrap_module({
            "evaluation_type": "bootstrap_standard", "bootstrap_mode": "from_theo", "repetitions": repetitions,
        })
    assert not evaluation.modules


def test_identification_selector_preserves_positional_defaults():
    for default_type in (EvalDefaults, StructureParameters):
        parameters = signature(default_type).parameters
        assert parameters["identification_type"].kind is Parameter.KEYWORD_ONLY
        assert parameters["input_mode"].kind is Parameter.POSITIONAL_OR_KEYWORD


def test_comparison_uses_its_theory_and_publishes_rows_before_metrics(monkeypatch):
    evaluation = Evaluation()
    unrelated = evaluation.standard_module({"data": trace(), "only_make_z": True, "label": "unrelated"})

    def fail_metrics(reference_time, reference_spectrum, candidate_time, candidate_spectrum, *, sum_given):
        labels = ["unrelated", "comparison", "comparison_bay_steps_0", "comparison_bay_steps_1"]
        assert list(evaluation.modules) == labels
        reference = evaluation.modules["comparison"]
        first = evaluation.modules["comparison_bay_steps_0"]
        assert reference_time is reference.theo_log_time and reference_spectrum is reference.theo_time_const
        assert candidate_time is first.log_time_pad and candidate_spectrum is first.time_spec
        assert not sum_given
        raise ArithmeticError("comparison metrics failed")

    monkeypatch.setattr(transient_scripts.optu, "l2_norm_time_const", fail_metrics)
    with pytest.raises(ArithmeticError, match="comparison metrics failed"):
        evaluation.comparison_module({
            "label": "comparison", "evaluation_type": "standard", "only_make_z": False,
            "iterable_keywords": ["bay_steps"], "bay_steps": [8, 12], "log_time_size": 120,
            "theo_resistances": [2.], "theo_capacitances": [0.1],
            "theo_time": [1e-6, 2.], "theo_time_size": 400, "theo_delta": 0.08,
        })
    assert evaluation.modules["unrelated"] is unrelated
    assert evaluation.set_length == 2
    assert not any("comparison" in module.data_handlers for module in evaluation.modules.values())


def test_export_reads_updated_flags_and_view(tmp_path):
    evaluation = Evaluation()
    module = evaluation.standard_module({
        "data": trace(), "only_make_z": True, "save_impedance": False,
        "output_dir": str(tmp_path), "label": "live",
    })
    evaluation.save_as_csv()
    output_dir = tmp_path / "live" / "csv"
    assert not list(output_dir.glob("*.csv"))
    module.save_impedance = True
    module.data[:, 1] = 4
    evaluation.save_as_csv()
    output_file, = output_dir.glob("*.csv")
    np.testing.assert_array_equal(np.loadtxt(output_file)[:, 1], module.impedance)


def test_prediction_requires_power_on_this_call():
    evaluation = Evaluation()
    evaluation.standard_module({
        "data": trace(), "only_make_z": True, "power_data": np.ones((2, 2)),
    })
    previous_parameters = evaluation.parameters
    with pytest.raises(ValueError, match="power_data must be provided in parameters"):
        evaluation.temperature_prediction_module({})
    assert evaluation.parameters is previous_parameters


@pytest.mark.parametrize("evaluation_type", ["standard", "optimization"])
def test_prediction_publishes_the_selected_response_and_power_views(evaluation_type):
    evaluation = Evaluation()
    unrelated = evaluation.standard_module({"data": trace() * (1., 3.), "only_make_z": True})
    power = np.array([[0., 1.], [0.2, 0.5], [2., 1.]], dtype=np.float32)
    module = evaluation.temperature_prediction_module({
        "data": trace(), "power_data": power, "evaluation_type": evaluation_type,
        "only_make_z": False, "calc_struc": evaluation_type == "optimization",
        "label": "selected", "bay_steps": 12, "log_time_size": 60,
        "struc_init_method": "x_sampling", "opt_model_layers": 2,
        "theo_time": [1e-6, 2.], "theo_time_size": 211, "theo_delta": 0.08,
    })
    if evaluation_type == "standard":
        log_time, derivative = module.response_log_time, module.imp_deriv_interp
        assert module.cau_res.size == 0
    else:
        log_time, derivative = module.theo_log_time, module.theo_imp_deriv
    np.testing.assert_array_equal(module.reference_time, np.exp(log_time))
    np.testing.assert_array_equal(module.reference_impulse_response, derivative / module.reference_time)
    assert module.power_t.dtype == module.power_function.dtype == power.dtype
    assert np.shares_memory(module.power_t, power)
    assert np.shares_memory(module.power_function, power)
    assert np.shares_memory(module.lin_time_pos, module.lin_time)
    module.power_function[1] = 4.
    assert power[1, 1] == 4.
    assert list(evaluation.modules.values()) == [unrelated, module]


def test_prediction_failure_exposes_partial_result_to_stage_hook(monkeypatch):
    evaluation = Evaluation()
    identify = evaluation._standard_module
    identified = []
    power = np.array([[0., 1.], [2., 1.]])

    def retain_identification():
        module = identify()
        identified.append(module)
        return module

    def fail_convolution(power_function, impulse_response, mode):
        assert power_function.shape == impulse_response.shape
        assert mode == "same"
        raise ArithmeticError("convolution failed")

    monkeypatch.setattr(evaluation, "_standard_module", retain_identification)
    monkeypatch.setattr(transient_scripts, "fftconvolve", fail_convolution)
    with pytest.raises(ArithmeticError, match="convolution failed"):
        evaluation.temperature_prediction_module({
            "data": trace(), "bay_steps": 12, "log_time_size": 60,
            "power_data": power, "calc_struc": False,
        })
    module, = identified
    assert np.shares_memory(module.power_function, power)
    assert module.reference_time.shape == module.response_log_time.shape
    assert module.lin_time.shape == module.power_function_int.shape == module.impulse_response_int.shape
    assert not hasattr(module, "predicted_temperature")
    assert "prediction" not in module.data_handlers
    assert not evaluation.modules


@pytest.mark.parametrize("kind", ["standard", "optimization"])
def test_prediction_reuses_one_fit_across_excitations(kind, monkeypatch, tmp_path):
    evaluation = Evaluation()
    options = {
        "data": trace(), "bay_steps": 12, "log_time_size": 60,
        "struc_init_method": "x_sampling", "opt_model_layers": 2,
        "theo_time": [1e-6, 2.], "theo_time_size": 211, "theo_delta": 0.08,
    }
    calls = []
    identify = evaluation._standard_module
    optimize = evaluation._optimization_module

    def count_identification():
        calls.append("standard")
        return identify()

    def count_optimization():
        calls.append("optimization")
        return optimize()

    monkeypatch.setattr(evaluation, "_standard_module", count_identification)
    monkeypatch.setattr(evaluation, "_optimization_module", count_optimization)
    fit = evaluation.standard_module if kind == "standard" else evaluation.optimization_module
    source = fit({
        **options, "label": "fitted", "evaluation_type": "standard" if kind == "optimization" else "optimization",
    })
    source_fields = vars(source).copy()
    excitation_a = np.array([[0., 1.], [2., 1.]])
    excitation_b = np.array([[0., 0.], [0.2, 0.5], [2., 1.]])
    predictions = []
    for label, power in (("step", excitation_a), ("ramp", excitation_b)):
        expected = Evaluation().temperature_prediction_module({
            **options, "evaluation_type": kind, "power_data": power, "lin_sampling_period": 1e-3,
        })
        predicted = evaluation.temperature_prediction_module({
            "model": source, "power_data": power, "lin_sampling_period": 1e-3,
            "label": label, "save_prediction": True, "output_dir": str(tmp_path),
        })
        assert predicted is evaluation.modules[label]
        assert predicted.data_handlers == {"prediction"}
        assert predicted.evaluation_type == kind
        assert predicted.data is None
        assert np.shares_memory(predicted.power_function, power)
        np.testing.assert_array_equal(predicted.reference_impulse_response, expected.reference_impulse_response)
        np.testing.assert_array_equal(predicted.lin_time_pos, expected.lin_time_pos)
        np.testing.assert_array_equal(predicted.predicted_temperature, expected.predicted_temperature)
        predictions.append(predicted)

    assert calls == (["standard"] if kind == "standard" else ["optimization", "standard"])
    assert evaluation.modules["fitted"] is source
    assert "model" not in evaluation.parameters
    assert vars(source).keys() == source_fields.keys()
    assert all(value is vars(source)[key] for key, value in source_fields.items())
    assert not np.shares_memory(predictions[0].reference_impulse_response, predictions[1].reference_impulse_response)
    assert not np.shares_memory(predictions[0].predicted_temperature, predictions[1].predicted_temperature)
    evaluation.save_as_csv()
    for prediction in predictions:
        assert (tmp_path / prediction.label / "csv" / "700_impedance_prediction.csv").is_file()

    if kind == "optimization":
        source.imp_deriv_interp *= 2
        original = evaluation.temperature_prediction_module({
            "model": source, "evaluation_type": "standard", "power_data": excitation_a, "label": "original",
        })
        np.testing.assert_array_equal(
            original.reference_impulse_response, source.imp_deriv_interp / np.exp(source.response_log_time),
        )
        assert calls == ["optimization", "standard"]


def test_prediction_rejects_an_ingest_only_model_before_publishing():
    evaluation = Evaluation()
    source = evaluation.standard_module({"data": trace(), "only_make_z": True})
    parameters = evaluation.parameters
    with pytest.raises(ValueError, match="completed response"):
        evaluation.temperature_prediction_module({
            "model": source, "power_data": np.array([[0., 1.], [2., 1.]]),
        })
    assert evaluation.parameters is parameters
    assert list(evaluation.modules.values()) == [source]


def test_repeated_prediction_from_model_keeps_all_results_with_the_default_label():
    evaluation = Evaluation()
    source = evaluation.standard_module({
        "data": trace(), "bay_steps": 12, "log_time_size": 60, "calc_struc": False, "label": "source",
    })
    first = evaluation.temperature_prediction_module({
        "model": source, "power_data": np.array([[0., 1.], [2., 1.]]),
    })
    ordinary = evaluation.standard_module({"label": "source", "only_make_z": True})
    second = evaluation.temperature_prediction_module({
        "model": source, "power_data": np.array([[0., 0.], [2., 1.]]),
    })
    assert [source.label, first.label, ordinary.label, second.label] == ["source", "source_1", "source_2", "source_3"]
    assert list(evaluation.modules.values()) == [source, first, ordinary, second]


def test_legacy_registration_skips_an_explicit_reused_result_suffix():
    evaluation = Evaluation()
    source = evaluation.standard_module({
        "data": trace(), "bay_steps": 12, "log_time_size": 60, "calc_struc": False, "label": "source",
    })
    reused = evaluation.temperature_prediction_module({
        "model": source, "power_data": np.array([[0., 1.], [2., 1.]]), "label": "source_1",
    })
    ordinary = evaluation.standard_module({"label": "source", "only_make_z": True})
    assert [source.label, reused.label, ordinary.label] == ["source", "source_1", "source_2"]
    assert list(evaluation.modules.values()) == [source, reused, ordinary]


@pytest.mark.parametrize("source_options,selected", [
    ({}, ("ridge", "analytic_foster")),
    ({"deconv_mode": "bayesian", "derivative_method": "monotone_spline"}, ("bayesian", "monotone_spline")),
])
def test_reused_optimization_retains_the_original_response_and_uses_call_local_selection(
    monkeypatch, source_options, selected,
):
    evaluation = Evaluation()
    options = {
        "data": trace(), "bay_steps": 12, "log_time_size": 60, "label": "identified",
        "struc_init_method": "x_sampling", "opt_model_layers": 2,
        "theo_time": [1e-6, 2.], "theo_time_size": 211, "theo_delta": 0.08,
        "identification_type": "other_sticky_selection",
        **source_options,
    }
    original = evaluation.standard_module(options)

    def unexpected_identification():
        pytest.fail("the completed identification must not run again")

    monkeypatch.setattr(evaluation, "_standard_module", unexpected_identification)
    fit = evaluation.optimization_module({"model": original, "label": "fit"})
    assert fit.identification_type == "standard"
    assert (fit.selected_deconv_mode, fit.selected_derivative_method) == selected
    assert not np.shares_memory(fit.imp_deriv_interp, original.imp_deriv_interp)
    assert not np.shares_memory(fit.log_time_pad, original.log_time_pad)
    original_prediction = evaluation.temperature_prediction_module({
        "model": original, "power_data": np.array([[0., 1.], [2., 1.]]), "label": "original_prediction",
    })
    reused_prediction = evaluation.temperature_prediction_module({
        "model": fit, "evaluation_type": "standard",
        "power_data": np.array([[0., 1.], [2., 1.]]), "label": "reused_prediction",
    })
    assert (reused_prediction.selected_deconv_mode, reused_prediction.selected_derivative_method) == selected
    np.testing.assert_array_equal(reused_prediction.reference_time, original_prediction.reference_time)
    np.testing.assert_array_equal(reused_prediction.predicted_temperature, original_prediction.predicted_temperature)


@pytest.mark.parametrize("kind", ["reversed", "tiny_step"])
def test_optimization_rejects_an_invalid_reused_spectrum_grid(kind, monkeypatch):
    evaluation = Evaluation()
    model = evaluation.standard_module({"data": trace(), "deconv_mode": "bayesian", "bay_steps": 12, "log_time_size": 60})
    if kind == "reversed":
        model.log_time_pad = model.log_time_pad[::-1]
    else:
        model.log_time_pad[1] = np.nextafter(model.log_time_pad[0], model.log_time_pad[2])
    parameters = evaluation.parameters

    def unexpected_fit(**kwargs):
        pytest.fail("a malformed grid must fail before fitting")

    monkeypatch.setattr("PyRth._public_workflows.refine_identification", unexpected_fit)
    with pytest.raises(ValueError, match="uniformly spaced, increasing spectrum grid"):
        evaluation.optimization_module({"model": model, "label": "invalid"})
    assert evaluation.parameters is parameters
    assert list(evaluation.modules.values()) == [model]


def test_prediction_can_reuse_a_theoretical_model_from_another_evaluation():
    source = Evaluation().theoretical_module({
        "theo_resistances": [2.], "theo_capacitances": [0.1],
        "theo_time": [1e-6, 2.], "theo_time_size": 211, "theo_delta": 0.08, "precision": 137,
    })
    evaluation = Evaluation()
    with gmpy2.context(precision=193):
        result = evaluation.temperature_prediction_module({
            "model": source, "power_data": np.array([[0., 1.], [2., 1.]]),
        })
        assert gmpy2.get_context().precision == 193
    assert result.precision == source.precision == 137
    assert list(evaluation.modules.values()) == [result]
    np.testing.assert_array_equal(result.reference_time, np.exp(source.theo_log_time))
    np.testing.assert_array_equal(result.reference_impulse_response, source.theo_imp_deriv / result.reference_time)


@pytest.mark.parametrize("problem", ["nonfinite", "unordered", "overflow", "subnormal", "rounded"])
def test_prediction_rejects_an_invalid_edited_response(problem):
    evaluation = Evaluation()
    source = evaluation.standard_module({
        "data": trace(), "deconv_mode": "bayesian", "bay_steps": 12, "log_time_size": 60, "calc_struc": False,
    })
    if problem == "nonfinite":
        source.imp_deriv_interp[0] = np.nan
    elif problem == "unordered":
        source.log_time_pad[1] = source.log_time_pad[0]
    elif problem == "overflow":
        source.log_time_pad[-1] = 1000.
    elif problem == "subnormal":
        source.log_time_pad[0] = -740.
        source.imp_deriv_interp[0] = 1.
    else:
        source.log_time_pad = np.array([-1., 0., np.nextafter(0., 1.), 1.])
        source.imp_deriv_interp = np.ones(4)
    parameters = evaluation.parameters
    with pytest.raises(ValueError, match="completed response"):
        evaluation.temperature_prediction_module({
            "model": source, "power_data": np.array([[0., 1.], [2., 1.]]),
        })
    assert evaluation.parameters is parameters
    assert list(evaluation.modules.values()) == [source]

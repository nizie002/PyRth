"""Public and numerical regressions for the step estimators."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from PyRth import Evaluation
from PyRth.identification.derivative import differentiate
from PyRth._ensemble_workflows import fit_bootstrap_residual
from PyRth.identification.ridge import ridge_fit
from PyRth.identification.smoothing import covariance_lowess, monotone_spline
from benchmarks.standard_step.ridge_reference import ladder_error


def trace(n=160):
    t = np.geomspace(1e-5, 5, n)
    return t, (1 - np.exp(-t[:, None] / [.006, .25])) @ [.6, 2.]


@pytest.mark.parametrize("method,weighted", [
    ("ridge", False), ("ridge", True), ("bounded_refit", False), ("compact_foster", False),
])
def test_direct_methods_return_a_physical_spectrum(method, weighted):
    t, y = trace()
    fit = Evaluation().standard_module({
        "data": np.column_stack((t, y)), "deconv_mode": method, "compact_order": 3,
        "ridge_observability_weighted": weighted, "save_back_impedance": True,
    })
    fit_z, slope = fit.predict_step(t)
    assert np.max(abs(fit_z - y)) < .02
    assert np.all(slope >= 0)
    assert fit.selected_derivative_method == "analytic_foster"
    assert fit.response_log_time.shape == fit.back_imp.shape == fit.imp_deriv_interp.shape
    if method == "compact_foster":
        assert len(fit.therm_resist_fost) <= 3
        assert fit.step_fit_evaluations <= 180 and fit.step_fit_converged
    assert ladder_error(fit.therm_resist_fost, np.exp(fit.crop_log_time), fit.cau_res, fit.cau_cap) < 1e-10


def test_supplied_impedance_keeps_the_rise_before_the_first_sample():
    time = np.geomspace(.04, 4., 160)
    resistance = np.array([.55, 1.4])
    impedance = -np.expm1(-time[:, None] / [.0005, .2]) @ resistance
    model = Evaluation().standard_module({"data": np.column_stack((time, impedance))})

    level, _ = model.predict_step(np.r_[1e-12, time[[0, -1]]])
    np.testing.assert_array_equal(model.time, time)
    np.testing.assert_array_equal(model.impedance, impedance)
    assert level[0] == pytest.approx(0., abs=1e-8)
    assert level[1] == pytest.approx(impedance[0], abs=.02 * sum(resistance))
    assert level[2] == pytest.approx(impedance[-1], abs=.02)
    assert sum(model.cau_res) == pytest.approx(sum(resistance), abs=.02)


def test_temperature_ridge_measurement_level_stays_out_of_physical_ladder():
    t, y = trace()
    fits = [Evaluation().standard_module({
        "data": np.column_stack((np.r_[0., t], np.r_[25., 25. + y + offset])),
        "input_mode": "temp", "deconv_mode": "ridge", "extrapolate": False,
        "data_cut_lower": 1, "temp_0_avg_range": (0, 1),
        "power_step": 1., "is_heating": True,
    }) for offset in (0., .75)]
    np.testing.assert_allclose(fits[0].time_spec, fits[1].time_spec, atol=1e-10)
    assert fits[1].step_offset - fits[0].step_offset == pytest.approx(.75)


@pytest.mark.parametrize("method", ["ridge", "bounded_refit"])
def test_measured_temperature_bootstrap_preserves_ridge_level_policy(method):
    time = np.geomspace(.008, 2., 120)
    clean = -np.expm1(-time[:, None] / [.02, .25]) @ [.6, 1.4]
    measured = clean + .75 + .001 * np.cos(np.log(time) * 32.)
    temperature = np.column_stack((np.r_[0., time], np.r_[25., 25. + measured]))
    evaluation = Evaluation()
    result = evaluation.bootstrap_module({
        "data": temperature, "input_mode": "temp", "extrapolate": False,
        "data_cut_lower": 1, "temp_0_avg_range": (0, 1),
        "power_step": 1., "is_heating": True, "deconv_mode": method, "ridge_penalty": .002,
        "evaluation_type": "bootstrap_standard", "bootstrap_mode": "from_data",
        "repetitions": 2, "random_seed": 323,
    })

    assert result.step_offset == pytest.approx(.75, abs=.02)
    np.testing.assert_allclose(result.boot_results_sum_timeconst[:, -1], 2., atol=.02)
    assert evaluation.parameters["input_mode"] == "impedance"
    supplied = evaluation.standard_module({"data": np.column_stack((time, clean + .75)),
                                           "normalize_impedance_to_previous": False})
    assert supplied.step_offset == 0.
    assert sum(supplied.therm_resist_fost) == pytest.approx(2.75, abs=.02)


def test_bounded_refit_keeps_the_native_clock_and_bounds_an_unresolved_slow_pole():
    time = np.geomspace(.008, .07, 160)
    impedance = -1.5 * np.expm1(-time / .6)
    # Keep both observations at each timestamp in the native-time objective.
    time = np.repeat(time, 2)
    impedance = np.repeat(impedance, 2) + np.tile([-.005, .005], 160)
    fit = Evaluation().standard_module({
        "data": np.column_stack((time, impedance)), "deconv_mode": "bounded_refit",
    })

    assert fit.selected_deconv_mode == "bounded_refit"
    assert fit.ridge_penalty == fit.step_selection.penalty
    assert fit.step_fit_seed_grid_size >= len(fit.time_spec)
    assert fit.step_offset == 0.
    assert 0 < fit.step_fit_evaluations <= 350
    np.testing.assert_array_equal(fit.time, time)
    np.testing.assert_array_equal(fit.impedance, impedance)
    np.testing.assert_allclose(fit.predict_step(time)[0], fit.imp_smooth_full, atol=1e-10)
    assert .999 * time[-1] <= np.exp(fit.crop_log_time[-1]) <= time[-1]


@pytest.mark.parametrize("method", ["ridge", "bounded_refit"])
def test_zero_trace_can_be_predicted_without_a_passive_branch(method):
    t, _ = trace()
    model = Evaluation().standard_module({"data": np.column_stack((t, np.zeros_like(t))),
                                          "deconv_mode": method,
                                          "calc_struc": False})
    level, slope = model.predict_step(t[[0, -1]])
    assert len(model.therm_resist_fost) == 0
    np.testing.assert_array_equal(level, [0, 0])
    np.testing.assert_array_equal(slope, [0, 0])


@pytest.mark.parametrize("smoother", ["spline", "covariance", "endpoint"])
def test_smoothers_round_trip_and_preserve_the_level_derivative_identity(smoother):
    t, y = trace()
    x = np.log(t)
    fit = monotone_spline(x, y) if smoother == "spline" else covariance_lowess(
        x, y, smooth_endpoints=smoother == "endpoint"
    )
    restored = pickle.loads(pickle.dumps(fit))
    q = np.r_[x[0], x[8:-8:7], x[-1]]
    level, g = restored(q)
    np.testing.assert_allclose(level, fit(q)[0])
    measured = (restored(q + 1e-6)[0] - restored(q - 1e-6)[0]) / 2e-6
    np.testing.assert_allclose(measured, g, atol=1e-6)


@pytest.mark.parametrize("samples,noise,penalty", [
    (225, 0., .002), (225, .04, .006), (33, 0., .002), (33, .04, .006),
    (12, 0., .006),  # At this spacing even a clean step has visible local curvature.
])
def test_default_log_fit_matches_fixed_ridge_with_the_selected_penalty(samples, noise, penalty):
    t = np.geomspace(1e-6, 8, samples)
    y = -np.expm1(-t / .2) + noise * np.random.default_rng(42).standard_normal(samples)
    params = {"data": np.column_stack((t, y))}
    adaptive = Evaluation().standard_module(params)
    fixed = Evaluation().standard_module(dict(params, deconv_mode="ridge", ridge_penalty=penalty))
    assert adaptive.selected_deconv_mode == "ridge"
    assert adaptive.selected_derivative_method == "analytic_foster"
    assert adaptive.step_selection.penalty == penalty
    for field in ("crop_log_time", "therm_resist_fost", "cau_res", "cau_cap"):
        np.testing.assert_array_equal(getattr(adaptive, field), getattr(fixed, field))


@pytest.mark.parametrize("noise,penalty,other_penalty", [(0., .002, .006), (.04, .006, .002)])
def test_observability_weighting_preserves_the_adaptive_and_fixed_penalty_choices(noise, penalty, other_penalty):
    t, y = trace(225)
    noisy = y + noise * np.random.default_rng(42).standard_normal(len(t))
    options = dict(data=np.column_stack((t, noisy)), ridge_observability_weighted=True)
    adaptive = Evaluation().standard_module(dict(options, deconv_mode="ridge", ridge_penalty=None))
    matched = Evaluation().standard_module(dict(options, ridge_penalty=penalty))
    unmatched = Evaluation().standard_module(dict(options, ridge_penalty=other_penalty))

    assert adaptive.step_selection.penalty == penalty
    assert unmatched.ridge_penalty == other_penalty
    np.testing.assert_array_equal(adaptive.time_spec, matched.time_spec)
    assert np.max(np.abs(unmatched.time_spec - matched.time_spec)) > 1e-3
    if noise:
        unweighted = Evaluation().standard_module(dict(options, ridge_observability_weighted=False))
        assert np.max(np.abs(adaptive.time_spec - unweighted.time_spec)) > 1e-4


def test_measured_ridge_bootstrap_freezes_the_reference_penalty_for_replicas():
    time, levels = trace()
    # One large residual leaves the robust selection on its low-noise arm,
    # while the residual variance yields replicas on the high-noise arm.
    levels[len(levels) // 2] += .8
    data = np.column_stack((time, levels))
    evaluation = Evaluation()
    result = evaluation.bootstrap_module({
        "data": data, "ridge_observability_weighted": True, "log_time_size": 60,
        "evaluation_type": "bootstrap_standard", "bootstrap_mode": "from_data",
        "random_seed": 2026, "repetitions": 2,
    })

    assert result.step_selection.penalty == .002
    assert evaluation.parameters["ridge_penalty"] is None
    width = np.std(levels - result.imp_smooth_full)
    rng = np.random.default_rng(2026)
    for spectrum in result.boot_results_timeconst:
        sampled = result.imp_smooth_full + rng.normal(0., width, len(time))
        options = dict(data=np.column_stack((np.exp(result.log_time), sampled)),
                       ridge_observability_weighted=True, log_time_size=60)
        fixed = Evaluation().standard_module(dict(options, ridge_penalty=.002))
        adaptive = Evaluation().standard_module(options)
        assert adaptive.step_selection.penalty == .006
        np.testing.assert_allclose(spectrum, fixed.time_spec, atol=1e-10)


def test_repeated_timestamps_stay_in_the_fit_and_use_time_means_for_noise():
    t, y = trace()
    repeated = np.column_stack((np.repeat(t, 2), np.repeat(y, 2) + np.tile([-.03, .03], len(t))))
    auto = Evaluation().standard_module({"data": repeated})
    reference = Evaluation().standard_module({"data": np.column_stack((t, y))})
    assert auto.step_selection.penalty == reference.step_selection.penalty == .002
    assert len(auto.imp_smooth_full) == len(repeated)
    np.testing.assert_allclose(auto.predict_step(t), reference.predict_step(t), atol=1e-9)


@pytest.mark.parametrize("method", ["lowess_sure", "covariance_lowess", "monotone_spline"])
def test_explicit_front_end_uses_bayesian_inversion(method):
    t, y = trace()
    model = Evaluation().standard_module({
        "data": np.column_stack((t, y)), "deconv_mode": "bayesian", "derivative_method": method,
        "expected_var": .001, "bay_steps": 50,
    })
    assert model.selected_deconv_mode == "bayesian"
    assert model.selected_derivative_method == method
    assert np.isfinite(model.cau_res).all()


@pytest.mark.parametrize("mode", ["auto", "adaptive"])
def test_removed_deconvolution_names_are_rejected(mode):
    t, y = trace()
    with pytest.raises(ValueError, match="deconv"):
        Evaluation().standard_module({"data": np.column_stack((t, y)), "deconv_mode": mode})


@pytest.mark.parametrize("mode", [None, "ridge", "bounded_refit", "compact_foster", "lasso"])
def test_direct_step_modes_reject_an_explicit_derivative_front_end(mode):
    t, y = trace()
    options = {"data": np.column_stack((t, y)), "derivative_method": "monotone_spline"}
    if mode is not None:
        options["deconv_mode"] = mode
    with pytest.raises(ValueError, match="derivative_method"):
        Evaluation().standard_module(options)


@pytest.mark.parametrize("mode", ["bayesian", "fourier", "adaptive_lasso"])
def test_derivative_inversion_defaults_to_lowess_sure(mode):
    time, levels = trace(81)
    options = dict(data=np.column_stack((time, levels)), deconv_mode=mode, expected_var=.001,
                   log_time_size=70, bay_steps=10, calc_struc=False)
    default = Evaluation().standard_module(options)
    explicit = Evaluation().standard_module(dict(options, derivative_method="lowess_sure",
                                                  lowess_minimum_support=12))
    assert default.selected_deconv_mode == mode
    assert default.selected_derivative_method == "lowess_sure"
    np.testing.assert_array_equal(default.imp_deriv_interp, explicit.imp_deriv_interp)
    np.testing.assert_allclose(default.time_spec, explicit.time_spec, atol=1e-10)


def test_lowess_minimum_support_changes_the_derivative():
    time, levels = trace(81)
    options = dict(data=np.column_stack((time, levels)), deconv_mode="bayesian",
                   expected_var=.001, log_time_size=70, bay_steps=10, calc_struc=False)
    default = Evaluation().standard_module(options)
    wider_support = Evaluation().standard_module(dict(options, lowess_minimum_support=35))
    assert np.max(abs(wider_support.imp_deriv_interp - default.imp_deriv_interp)) > .01


@pytest.mark.parametrize("support", [3, 12.5, True])
def test_lowess_minimum_support_requires_an_integer_of_at_least_four(support):
    time, levels = trace()
    with pytest.raises(ValueError, match="lowess_minimum_support"):
        Evaluation().standard_module({
            "data": np.column_stack((time, levels)), "deconv_mode": "bayesian",
            "lowess_minimum_support": support,
        })


@pytest.mark.parametrize("method", ["legacy", "tuned_lowess_sure"])
def test_removed_derivative_methods_point_to_lowess_sure(method):
    time, levels = trace()
    with pytest.raises(ValueError, match=rf"{method}.*lowess_sure"):
        Evaluation().standard_module({
            "data": np.column_stack((time, levels)), "deconv_mode": "bayesian",
            "derivative_method": method,
        })


@pytest.mark.parametrize(("key", "migration"), [
    ("tuned_lowess_minimum_support", "lowess_minimum_support"),
    ("minimum_window_size", "lowess_minimum_support"),
    ("minimum_window_length", "delete|remove|omit"),
    ("maximum_window_length", "delete|remove|omit"),
    ("window_increment", "delete|remove|omit"),
    ("min_index", "delete|remove|omit"),
])
def test_removed_lowess_parameters_explain_how_to_migrate(key, migration):
    time, levels = trace()
    with pytest.raises(ValueError, match=rf"(?i){key}.*(?:{migration})"):
        Evaluation().standard_module({
            "data": np.column_stack((time, levels)), "deconv_mode": "bayesian", key: 12,
        })


def test_lowess_recovers_a_log_time_line_from_four_irregular_samples():
    # Every viable weighted local line has this slope. The zero first level
    # also exercises the repaired SURE calculation at the measurement edge.
    log_time = np.array([-4., -3.5, -1.5, 0.])
    levels = .25 * (log_time + 4)
    result = differentiate(levels, log_time, 8, 12, .01, .25, .375)
    grid = np.arange(-4., 0., .5)

    assert result.log_time_step == .5
    np.testing.assert_array_equal(result.interpolated_log_time, grid)
    np.testing.assert_array_equal(result.padded_log_time, np.arange(-5., 1.5, .5))
    np.testing.assert_allclose(result.smooth_impedance, .25 * (grid + 4), atol=1e-14)
    np.testing.assert_allclose(result.measured_grid_smooth_impedance, [0., .125, .625, .875],
                               atol=1e-14)
    np.testing.assert_allclose(result.log_derivative, np.r_[0., 0., np.full(8, .25), 0., 0., 0.],
                               atol=1e-14)


@pytest.mark.parametrize("fit_offset,weighted", [(True, False), (False, False), (False, True)])
def test_long_trace_ridge_qr_matches_dense_objective(fit_offset, weighted):
    t, y = trace(16000)
    x = np.log(t)
    fit = ridge_fit(x, y, .002, weighted, fit_offset=fit_offset)
    steps = -np.expm1(-t[:, None] / np.exp(fit.log_tau))
    from scipy.optimize import nnls
    norm = np.sqrt(len(t))
    variation = steps.std(axis=0)
    penalty = .002 * (1 + 4 * np.maximum(.3 / np.maximum(variation, .03) - 1, 0)) if weighted else .002
    design = steps - steps.mean(axis=0) if fit_offset else steps
    target = y - y.mean() if fit_offset else y
    expected, _ = nnls(np.vstack((design / norm, penalty * np.eye(steps.shape[1]))),
                       np.r_[target / norm, np.zeros(steps.shape[1])])
    np.testing.assert_allclose(fit.resistance, expected, atol=2e-8)


@pytest.mark.parametrize("method", ["compact_foster", "bounded_refit", "smooth_cauer", "generalized_cauer", "adaptive_foster"])
def test_moving_pole_bootstrap_has_independent_response_and_spectrum_grids(method):
    t, y = trace()
    result = Evaluation().bootstrap_module({
        "data": np.column_stack((t, y)), "deconv_mode": method, "compact_order": 2,
        "bootstrap_mode": "from_data", "repetitions": 2, "random_seed": 78,
        "evaluation_type": "bootstrap_standard",
        "log_time_size": 60,
    })
    assert result.boot_results_deriv.shape == result.boot_results_timeconst.shape == (2, 60)
    np.testing.assert_allclose(result.boot_results_sum_timeconst[:, -1], 2.6, atol=.03)


@pytest.mark.parametrize("high", [.05, np.nextafter(.05, 1.)])
def test_native_bootstrap_residual_width_on_a_narrow_histogram(high):
    output = SimpleNamespace(selected_deconv_mode="ridge", data_handlers=set())
    residual = np.tile([.05, high], 80)
    width = fit_bootstrap_residual(output, residual, np.zeros_like(residual))
    assert width == (high - .05) / 2
    assert output.hist.sum() == len(residual)


@pytest.mark.parametrize("spacing", ["independent", "equal", "unequal"])
def test_covariance_weighting_matches_explicit_sample_correlations(spacing):
    from PyRth.identification.smoothing import apply_ou

    # A level average and two slope contrasts see different noise variances.
    rows = np.array([[.25, .25, .25, .25], [-1., 1., 0., 0.], [0., 0., -1., 1.]])
    sigma = np.array([.02, .04, .03, .06])
    x = np.array([0., .1, .6, 2.]) if spacing == "unequal" else np.arange(4.)
    rho = 0. if spacing == "independent" else .85
    steps = rho ** np.diff(x) if spacing == "unequal" else None
    covariance = np.outer(sigma, sigma) * rho ** np.abs(x[:, None] - x[None, :])
    actual = apply_ou(rows, sigma, rho, steps)
    np.testing.assert_allclose(actual, rows @ covariance, atol=1e-16)

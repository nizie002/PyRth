"""Physical regression tests for direct RC-line identification."""

from inspect import Parameter, signature
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pytest

from PyRth import Evaluation
from PyRth.transient_defaults import EvalDefaults, StructureParameters
from PyRth.transient_engine import rc_line_response
from PyRth.transient_optimizer import TransientOptimizer


def two_section_reference(time):
    # Equal section RC products give poles at tan(v)^2 = R1/R2.
    # For a shorted line the step residues are -R1/v^2.
    angle = np.arctan(0.5)
    periods = np.arange(1, 400) * np.pi
    modes = np.r_[angle, periods + angle, periods - angle] ** 2
    exponentials = np.exp(-time[:, None] * modes / 0.08)
    return 5 - (exponentials / modes).sum(axis=1), time / 0.08 * exponentials.sum(
        axis=1
    )


def test_line_response_matches_independent_poles_and_sensitivities():
    t = np.geomspace(1e-4, 10, 80)
    r, c = np.array([1.0, 4.0]), np.array([0.08, 0.02])
    step, deriv, jac = rc_line_response(np.log(t), r, c, jacobian=True)
    expected, slope = two_section_reference(t)
    np.testing.assert_allclose(step, expected, atol=2e-9)
    np.testing.assert_allclose(deriv, slope, atol=8e-9)
    log_rc = np.log(np.r_[r, c])
    for column, offset in enumerate(1e-4 * np.eye(4)):
        plus = rc_line_response(np.log(t), *np.split(np.exp(log_rc + offset), 2))[0]
        minus = rc_line_response(np.log(t), *np.split(np.exp(log_rc - offset), 2))[0]
        np.testing.assert_allclose(jac[:, column], (plus - minus) / 2e-4, atol=3e-8)


@pytest.fixture
def two_section_params():
    times = np.geomspace(1e-4, 10, 420)
    measured, _ = two_section_reference(times)
    return {
        "data": np.column_stack((times, measured)),
        "opt_model_layers": 2,
        "theo_time_size": 220,
        "theo_time": [1e-4, 10],
        "theo_delta": 0.13,
        "deconv_mode": "fourier",
        "log_time_size": 160,
    }


def test_facade_recovers_two_sections_and_exports_the_fitted_step(two_section_params):
    with TestCase().assertNoLogs("PyRthLogger", level="WARNING"):
        module = Evaluation().optimization_module(two_section_params | {"opt_method": "trf"})
    assert module.opt_method == "trf"
    assert module.opt_max_nfev == 1000
    assert module.optimization_result.success
    np.testing.assert_allclose(module.fin_res_diff, [1, 4], rtol=3e-4)
    np.testing.assert_allclose(module.fin_cap_diff, [0.08, 0.02], rtol=3e-4)
    step, deriv = two_section_reference(np.exp(module.theo_log_time))
    np.testing.assert_allclose(module.theo_impedance, step, atol=3e-6)
    np.testing.assert_allclose(module.theo_imp_deriv, deriv, atol=3e-6)


def test_capped_fit_returns_sections_and_warns_once(two_section_params):
    with TestCase().assertLogs("PyRthLogger", level="WARNING") as captured:
        module = Evaluation().optimization_module(
            dict(two_section_params, label="sample", opt_method="trf", opt_max_nfev=1)
        )
    result = module.optimization_result
    assert result.status == 0
    assert result.nfev == 1
    assert np.all(np.isfinite(module.theo_impedance))
    warning, = captured.records
    assert warning.levelname == "WARNING"
    message = warning.getMessage()
    assert "sample" in message and "trf" in message
    assert "limit of 1 residual" in message and "opt_max_nfev" in message


def test_reused_identification_exposes_the_applied_trf_budget(two_section_params):
    evaluation = Evaluation()
    parent = evaluation.standard_module(two_section_params | {"label": "identification"})
    result = evaluation.optimization_module(
        {"model": parent, "label": "fit", "opt_method": "trf", "opt_max_nfev": 1}
    )
    assert result.opt_max_nfev == result.optimization_result.nfev == 1
    assert parent.opt_max_nfev == 1000


def test_trf_is_opt_in_and_budget_keeps_legacy_positional_parameters():
    assert EvalDefaults().opt_method == "Powell"
    helper = signature(TransientOptimizer.optimize_to_imp).parameters
    assert helper["opt_method"].default == "COBYLA"
    for defaults in (EvalDefaults, StructureParameters):
        assert signature(defaults).parameters["opt_max_nfev"].kind == Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_trf_requires_positive_integer_limit(limit):
    x = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="opt_max_nfev must be a positive integer"):
        TransientOptimizer().optimize_to_imp(x, x, x, x, x, 0.02, "trf", opt_max_nfev=limit)


def test_converged_trf_reports_the_bound_on_a_truncated_trace(caplog):
    time = np.geomspace(0.001, 0.3, 160)
    poles = (np.pi * (np.arange(150) + 0.5)) ** 2
    step = 2 * (1 - 2 * (np.exp(-time[:, None] * poles / 6) / poles).sum(axis=1))
    axis = np.log(time)
    resistance, _, fit = TransientOptimizer().optimize_to_imp(
        np.array([0.6]), np.array([0.8]), axis, step, axis, 0.02, "trf"
    )
    assert fit.success
    assert resistance[-1] == pytest.approx(1.3 * step[-1], rel=1e-6)
    assert "reached its total-resistance bound" in caplog.text


def test_one_section_structure_seed_and_fit():
    solver = TransientOptimizer()
    r = np.linspace(0.005, 2.0, 90)
    (r0, c0, _, _), _ = solver.optimize_theo_struc(r, 1.5 * r, 1)
    np.testing.assert_allclose(r0, [2.0])
    np.testing.assert_allclose(c0, [3.0], rtol=0.01)
    time = np.geomspace(0.01, 100, 80)
    poles = (np.pi * (np.arange(150) + 0.5)) ** 2
    step = 2 * (1 - 2 * (np.exp(-time[:, None] * poles / 6) / poles).sum(axis=1))
    rr, cc, _ = solver.optimize_to_imp(
        r0 * 1.2, c0 * 1.7, np.log(time), step, np.log(time), 0.02, "trf"
    )
    np.testing.assert_allclose(rr, [2.0], rtol=1e-7)
    np.testing.assert_allclose(cc, [3.0], rtol=1e-7)


def test_legacy_fit_publishes_response_before_initial_spectrum_failure(
    monkeypatch, two_section_params
):
    evaluation = Evaluation()
    parent = evaluation.standard_module(two_section_params | {"label": "identification"})
    monkeypatch.setattr(evaluation, "_standard_module", lambda: parent)

    def fitted_sections(*_args):
        return np.array([1., 5.]), np.array([.08, .10]), SimpleNamespace(
            success=True, message="test sections"
        )

    monkeypatch.setattr(TransientOptimizer, "optimize_to_imp", fitted_sections)

    calls = 0

    def spectrum(_self, grid, *_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("initial spectrum failed")
        return np.ones(len(grid))

    monkeypatch.setattr(TransientOptimizer, "struc_to_time_const", spectrum)
    with pytest.raises(ValueError, match="initial spectrum failed"):
        evaluation.optimization_module(two_section_params | {"opt_method": "Powell"})

    assert calls == 2
    assert np.isfinite(parent.theo_impedance).all()
    assert np.isfinite(parent.theo_imp_deriv).all()

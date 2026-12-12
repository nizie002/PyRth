"""Numerical contracts for adaptive Foster model selection and line export."""

import numpy as np
import pytest

from PyRth.identification.adaptive_foster import fit_adaptive_foster
from PyRth.identification.response import foster_response
from PyRth.transient_engine import rc_line_response


def test_selects_two_movable_modes_from_noisy_native_samples():
    rng = np.random.default_rng(42)
    time = np.sort(np.exp(rng.uniform(-10, 3, 400)))
    measured = -np.expm1(-time[:, None] / [.006, .5]) @ [.4, 1.2]
    measured += rng.normal(0., .001, len(time))
    before = np.column_stack((time, measured))
    fit = fit_adaptive_foster(time, measured)

    np.testing.assert_array_equal(np.column_stack((time, measured)), before)
    assert fit.choice == "movable"
    assert fit.resistance is None and fit.capacitance is None
    assert fit.converged and fit.evaluations > 0
    np.testing.assert_allclose(fit.tau, [.006, .5], rtol=.01)
    np.testing.assert_allclose(fit.mass, [.4, 1.2], rtol=.005)


def test_refit_keeps_a_fast_boundary_pole_feasible_after_log_round_trip():
    # A saturated fast mode pushes the initial fit to the lower bound.
    # On this clock log(exp(p + log(t_end)) / t_end) can lie one ulp below p.
    time = np.geomspace(.00012, 21.15481935708215, 64)
    measured = -np.expm1(-time[:, None] / [1e-8, .2]) @ [.1, 1.]
    fit = fit_adaptive_foster(time, measured)

    assert fit.choice == "movable"
    assert fit.tau[0] == pytest.approx(time[0] * np.exp(-.7), rel=1e-7)
    assert fit.tau[-1] == pytest.approx(.2, rel=.01)
    assert fit.mass.sum() == pytest.approx(1.1, rel=.001)


@pytest.mark.parametrize("choice", ["uniform", "two_section"])
def test_line_selection_exports_the_physical_ladder_and_its_port(choice):
    time = np.geomspace(1e-5, 10., 128)
    if choice == "uniform":
        # Independent eigenfunction series for a uniform line with a fixed sink.
        odd = np.arange(1., 3000., 2.)
        tau = 4 * 1.4 * 2.5 / (np.pi * odd)**2
        step = 1.4 * (1 - np.exp(-time[:, None] / tau) @ (8 / (np.pi * odd)**2))
    else:
        step, _, _ = rc_line_response(np.log(time), [.5, .9], [.1, 2.4])
    fit = fit_adaptive_foster(time, step)

    assert fit.choice == choice
    assert fit.resistance.shape == fit.capacitance.shape == (500,)
    assert np.all(fit.resistance > 0) and np.all(fit.capacitance > 0)
    assert fit.resistance.sum() == pytest.approx(1.4, rel=1e-6)
    assert np.all(np.diff(fit.tau) > 0) and np.all(fit.mass > 0)
    level, _ = foster_response(np.log(time), np.log(fit.tau), fit.mass)
    np.testing.assert_allclose(level, step, atol=1e-5, rtol=0.)

    # Test the finite representations separately from the continuum approximation.
    frequency = 1j * np.r_[0., np.geomspace(.001, 1e5, 61)]
    port = np.zeros_like(frequency)
    for r, c in zip(fit.resistance[::-1], fit.capacitance[::-1], strict=True):
        port = 1 / (frequency * c + 1 / (r + port))
    modal = np.sum(fit.mass / (1 + frequency[:, None] * fit.tau), axis=1)
    np.testing.assert_allclose(port, modal, atol=1e-10, rtol=0.)


@pytest.mark.parametrize("time, measured, message", [
    (np.arange(1., 16.), np.ones(15), "at least 16"),
    (np.arange(16.), np.ones(16), "positive timestamps"),
    (np.ones(16), np.ones(16), "strictly increasing"),
    (np.arange(1., 17.), np.zeros(16), "positive terminal"),
    (np.arange(1., 17.), np.full(16, np.nan), "finite"),
])
def test_rejects_unsuitable_step_data(time, measured, message):
    with pytest.raises(ValueError, match=message):
        fit_adaptive_foster(time, measured)

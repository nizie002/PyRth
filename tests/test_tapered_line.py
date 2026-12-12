"""Check the continuum solution and the finite network independently."""

import numpy as np
import pytest
from scipy.optimize import brentq

from PyRth import Evaluation
from PyRth.exporter.network_figure import fit_description
from PyRth.identification.tapered_line import cell_totals, step_and_sensitivities
from PyRth.transient_engine import rc_line_response


def _series(time, r, c, g):
    # Multiplying temperature by radius gives the ordinary heat equation.
    # An insulated source after switch-off and a fixed sink give these modes.
    def boundary(x):
        return x * np.cos(x) + (g - 1) * np.sin(x)

    roots = np.array([brentq(boundary, max(i*np.pi, 1e-6), (i+1)*np.pi) for i in range(1200)])
    rates = roots**2 * (g + 1 + 1/g) / (3*r*c)
    # Bound neglected cooling contributions by R exp(-t * last rate).
    assert min(time) * rates[-1] > 35
    mass = 2*r*g / (roots**2 + g*(g-1))
    return r - np.exp(-time[:, None] * rates) @ mass


@pytest.mark.parametrize("ratio", [.2, .6, 1., 2., 5.])
def test_line_and_log_parameter_sensitivities(ratio):
    time = np.geomspace(2e-5, 25., 110)
    x = np.log(time)
    p = np.log([1.4, 2.5, ratio])
    response = step_and_sensitivities(x, p)
    # The series and Talbot inversion use different representations.
    np.testing.assert_allclose(response[:, 0], _series(time, *np.exp(p)), atol=5e-10, rtol=0.)
    if ratio == 1.:
        level, _, jac = rc_line_response(x, [1.4], [2.5], jacobian=True)
        np.testing.assert_allclose(response[:, :3], np.column_stack((level, jac)), atol=1e-11)
    for j, shift in enumerate(1e-5 * np.eye(3)):
        plus = step_and_sensitivities(x, p + shift)[:, 0]
        minus = step_and_sensitivities(x, p - shift)[:, 0]
        np.testing.assert_allclose(response[:, j+1], (plus - minus) / 2e-5, atol=2e-8, rtol=1e-6)


def test_widening_line_places_resistance_near_the_source_and_capacity_near_the_sink():
    # Doubling the radius puts 2/3 of R and 19/56 of C in the first half.
    r, c = cell_totals(np.array([0., .5, 1.]), 3., 56., 2.)
    np.testing.assert_allclose(r, [2., 1.])
    np.testing.assert_allclose(c, [19., 37.])


@pytest.mark.parametrize("ratio", [.6, 2.])
def test_selected_taper_keeps_its_physical_ladder_and_equivalent_spectrum(ratio):
    time = np.geomspace(2e-5, 25., 280)
    step = _series(time, 1.4, 2.5, ratio)
    result = Evaluation().standard_module({
        "data": np.column_stack((time, step)), "input_mode": "impedance",
        "deconv_mode": "poles_or_line", "log_time_size": 81,
    })
    assert result.step_fit_choice == "tapered_diffusion_line"
    assert result.structure_source == "direct"
    assert result.taper_radius_ratio == pytest.approx(ratio, rel=1e-5)
    assert "tapered diffusion line" in fit_description(result)
    assert result.step_offset == 0.
    assert result.total_resistance == pytest.approx(1.4, rel=1e-6)
    assert result.cau_res.shape == result.cau_cap.shape == (500,)
    assert np.all(result.cau_res > 0) and np.all(result.cau_cap > 0)
    # For a linear radius the exact fraction of resistance up to u is g*u/a(u).
    u = (np.arange(1, 501) / 500)**1.85
    expected = 1.4 * ratio * u / (1 + (ratio-1)*u)
    np.testing.assert_allclose(result.int_cau_res, expected, rtol=1e-5)
    # The exported ladder approximates the continuum. Its Foster equivalent
    # should represent this same finite ladder to much higher accuracy.
    np.testing.assert_allclose(result.predict_step(time)[0], step, atol=1e-5, rtol=0.)
    s = 1j * np.r_[0., np.geomspace(1e-3, 1e6, 80)]
    ladder = np.zeros_like(s)
    for r, c in zip(result.cau_res[::-1], result.cau_cap[::-1], strict=True):
        ladder = 1 / (s*c + 1 / (r + ladder))
    foster = np.sum(result.therm_resist_fost / (1 + s[:, None] * np.exp(result.crop_log_time)), axis=1)
    np.testing.assert_allclose(ladder, foster, atol=1e-10, rtol=0.)

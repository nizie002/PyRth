"""Regression tests for comparison metrics and spectrum conditioning."""

import logging

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from PyRth.transient_core import StructureFunction
from PyRth.transient_filter_functions import fermi_filter, gauss_filter, give_current_filter
from PyRth.transient_optimizer import TransientOptimizer
from PyRth.utils.optimizer_utils import l2_norm_time_const, norm_structure
from PyRth.utils.transient_utils import time_const_to_imp, weight_z


def test_time_constant_metric_uses_bin_masses_and_shared_grid_breakpoints():
    x = np.array([0.0, 1.0, 2.0])
    masses = np.array([1.0, 2.0, 3.0])
    # Same masses represented on a different grid must compare exactly.
    fine_x = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    fine_masses = np.array([1.0, 1.0, 1.0, 1.5, 1.5])
    assert l2_norm_time_const(x, masses, fine_x, fine_masses) == pytest.approx(0.0)
    # A constant 1 K/W offset over two log-time units has L2 norm sqrt(2).
    fine_masses[0] += 1.0
    expected = np.sqrt(2.0)
    assert l2_norm_time_const(x, masses, fine_x, fine_masses) == pytest.approx(expected)
    assert l2_norm_time_const(fine_x, fine_masses, x, masses) == pytest.approx(expected)


def test_time_constant_metric_sum_given_and_disjoint_domains():
    x = np.array([0.0, 1.0, 2.0])
    cumulative = np.array([1.0, 3.0, 6.0])
    assert l2_norm_time_const(x, [1.0, 2.0, 3.0], x, cumulative, sum_given=True) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="do not overlap"):
        l2_norm_time_const(x, [1, 2, 3], np.array([4.0, 5.0]), [1, 2])


def test_structure_metric_includes_recovered_tail():
    # On [3, 4] alone the two capacitances differ: 2R - 3 versus R.
    expected = 2.5 * np.log(5) + 1.5 * np.log(3) - 4 * np.log(4)
    reference = ([1, 2, 3], [1, 2, 3])
    recovered = ([1, 2, 3, 4], [1, 2, 3, 5])
    assert norm_structure(*reference, *recovered) == pytest.approx(expected)
    assert norm_structure(*recovered, *reference) == pytest.approx(0)


def test_structure_metric_extends_to_theoretical_start_and_stops_at_cap():
    # C_ref = 1e5 R and C_rec = 2e5 R. The recovered curve crosses
    # 1e6 J/K at R=5 between two samples, so integrate ln(2) from 1 to 5.
    score = norm_structure([1, 3], [1e5, 3e5], [2, 4, 8], [4e5, 8e5, 16e5])
    assert score == pytest.approx(4 * np.log(2))


def test_structure_metric_caps_theoretical_continuation():
    # The theoretical continuation reaches 1e6 at R=2. Beyond that
    # the log deviation is ln(4/R) until the recovered curve ends at R=4.
    expected = 2.0  # 2 ln(2) + integral from 2 to 4 of ln(4/R)
    assert norm_structure([0, 1], [0, 5e5], [0, 4], [0, 1e6]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "window, half_radius_gain",
    [
        ("rectangular", 1),
        ("hann", 0.5),
        ("gauss", np.exp(-0.5 * (0.5 / 0.4) ** 2)),
        # At half radius, the four-term series reduces to a_0 - a_2.
        ("nuttall", 0.355768 - 0.144232),
        ("blackman_nuttall", 0.3635819 - 0.1365995),
        ("blackman_harris", 0.35875 - 0.14128),
    ],
)
def test_finite_fft_windows_have_symmetric_gain_and_preserve_dc(window, half_radius_gain):
    for size in (5, 6):
        freq = np.fft.fftfreq(size, d=1 / size)
        for cutoff in (0.5, 2, 3):
            gain = give_current_filter(window, freq, cutoff, 0.4)
            assert gain[0] == pytest.approx(1)
            np.testing.assert_allclose(gain[1:], gain[:0:-1], atol=1e-14)
            np.testing.assert_array_equal(gain[np.abs(freq) > cutoff], 0)
            if cutoff == 2:
                assert gain[1] == pytest.approx(half_radius_gain)
            if window == "rectangular":
                np.testing.assert_array_equal(gain, np.abs(freq) <= cutoff)


def test_forward_spectrum_rebuilds_contour_after_grid_changes():
    solver = TransientOptimizer()
    grid = np.array([-2.0, -1.0, 0.0])

    def check_spectrum(axis, angle):
        # A single shorted uniform line of unit R and C.
        s = -np.exp(1j * angle - axis)
        impedance = np.tanh(np.sqrt(s)) / np.sqrt(s)
        expected = impedance.imag * (axis[1] - axis[0]) / np.pi
        actual = solver.struc_to_time_const(axis, angle, [1.0], [1.0])
        np.testing.assert_allclose(actual, expected)

    check_spectrum(grid, 0.01)
    grid += 1  # Same array, modified in place.
    check_spectrum(grid, 0.01)
    longer = np.linspace(-1.0, 1.0, 5)
    check_spectrum(longer, 0.01)
    check_spectrum(longer, 0.02)


@pytest.mark.parametrize("nonfinite", [False, True])
def test_long_spectrum_reconvolution_matches_direct_convolution(nonfinite):
    log_time = np.linspace(-12.0, 10.0, 8192)
    spectrum = np.exp(-log_time**2).astype(np.float32)
    if nonfinite:
        spectrum[-1] = np.nan

    step = log_time[1] - log_time[0]
    kernel = weight_z(np.arange(-7, 7 + step, step))
    offset = np.argmax(kernel)
    expected_derivative = np.convolve(spectrum, kernel)[offset:offset + len(log_time)]
    expected_impedance = cumulative_trapezoid(expected_derivative, log_time, initial=0.0)

    derivative, impedance = time_const_to_imp(log_time, spectrum)

    np.testing.assert_allclose(derivative, expected_derivative, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(impedance, expected_impedance, rtol=1e-12, atol=1e-12)


def test_lasso_only_computes_condition_numbers_when_debug_is_enabled(caplog, monkeypatch):
    time = np.geomspace(1e-5, 1, 200)
    module = StructureFunction({
        "data": np.column_stack((time, -np.expm1(-time / 0.1))),
        "log_time_size": 50,
        "deconv_mode": "lasso",
    })
    module.make_z()
    calls = []
    condition_number = np.linalg.cond

    def record_condition_number(matrix):
        calls.append(matrix.shape)
        return condition_number(matrix)

    monkeypatch.setattr(np.linalg, "cond", record_condition_number)
    with caplog.at_level(logging.INFO, logger="PyRthLogger"):
        module.z_fit_lasso()
    assert calls == []
    spectrum = module.time_spec.copy()

    with caplog.at_level(logging.DEBUG, logger="PyRthLogger"):
        module.z_fit_lasso()
    assert calls == [(200, 50)] * 2
    np.testing.assert_array_equal(module.time_spec, spectrum)


def test_foster_refinement_preserves_domain_and_mass():
    module = StructureFunction.__new__(StructureFunction)
    module.timespec_interpolate_factor = 1.5
    module.log_time_pad = np.array([-2.0, -1.0, 0.0, 1.0])
    module.time_spec = np.array([1.0, 2.0, 3.0, 4.0])
    module.foster_network()
    assert module.crop_log_time.min() == pytest.approx(-2.0)
    assert module.crop_log_time.max() == pytest.approx(1.0)
    assert np.sum(module.therm_resist_fost) == pytest.approx(np.sum(module.time_spec))
    assert len(module.therm_resist_fost) == 6


def test_filters_are_finite_for_narrow_fermi_width_and_reject_invalid_scales():
    values = fermi_filter(np.array([-1e12, 0.0, 1e12]), 1.0, 1e-12)
    np.testing.assert_allclose(values, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(fermi_filter(np.array([-1.0, 1.0]), 1.0, 0.2), 0.5)
    with pytest.raises(ValueError, match="positive"):
        fermi_filter(np.array([0.0]), 1.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        gauss_filter(np.array([0.0]), 1.0, -1.0)

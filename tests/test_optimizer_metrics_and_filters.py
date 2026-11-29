"""Regression tests for comparison metrics and spectrum conditioning."""

import numpy as np
import pytest

from PyRth.transient_core import StructureFunction
from PyRth.transient_filter_functions import fermi_filter, gauss_filter
from PyRth.utils.optimizer_utils import l2_norm_time_const, norm_structure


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


def test_structure_metric_is_shared_domain_and_symmetric():
    x1 = np.array([0.0, 1.0, 3.0])
    y1 = np.array([0.0, 2.0, 6.0])
    x2 = np.array([0.0, 2.0, 4.0])
    y2 = np.array([0.0, 4.0, 8.0])
    assert norm_structure(x1, y1, x2, y2) == pytest.approx(0.0)
    # The shared interval has length three. Apply a constant log-capacitance offset.
    y1 = np.full_like(x1, 0.5e6)
    y2 = np.full_like(x2, 2e6)
    expected = 3 * np.log(2)  # both curves use the same 1e6 J/K ceiling
    assert norm_structure(x1, y1, x2, y2) == pytest.approx(expected)
    assert norm_structure(x2, y2, x1, y1) == pytest.approx(expected)
    with pytest.raises(ValueError, match="do not overlap"):
        norm_structure(np.array([0.0, 1.0]), [0.0, 1.0], np.array([2.0, 3.0]), [1.0, 2.0])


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

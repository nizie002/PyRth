"""Bootstrap evaluation module parameterized cases."""

import numpy as np
import pytest
from scipy.interpolate import interp1d

from PyRth.transient_scripts import _bootstrap_structure_intervals

from tests.assertions.bootstrap_assertions import bootstrap_assertions
from tests.data.measurement_data import (
    MOSFET_CALIB_DATA,
    MOSFET_DRY_DATA,
)
from tests.test_transient_base import run_evaluation_test

test_cases_bootstrap = [
    {
        "name": "bootstrap_evaluation_from_theo",
        "params": {
            "output_dir": "tests/output/bootstrap_test",
            "label": "bootstrap_evaluation_from_theo",
            "repetitions": 10,
            "deconv_mode": "bayesian",
            "bay_steps": 100,
            "bootstrap_mode": "from_theo",
            "evaluation_type": "bootstrap_standard",
            "signal_to_noise_ratio": 50,
            "theo_time": [4e-8, 500],
            "theo_time_size": 10000,
            "theo_delta": 2 * (2 * np.pi / 360),
            "theo_resistances": [10, 10, 10, 10, 10],
            "theo_capacitances": [1e-4, 1e-1, 1e-4, 1e-3, 1e0],
        },
    },
    {
        "name": "bootstrap_evaluation_from_data",
        "params": {
            "data": MOSFET_DRY_DATA,
            "output_dir": "tests/output/bootstrap_test",
            "label": "bootstrap_evaluation_from_data",
            "repetitions": 10,
            "deconv_mode": "bayesian",
            "bay_steps": 1000,
            "bootstrap_mode": "from_data",
            "evaluation_type": "bootstrap_standard",
            "input_mode": "volt",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
        },
    },
]

@pytest.mark.parametrize(
    "case",
    test_cases_bootstrap,
    ids=lambda case: case["name"],
)
def test_bootstrap_module(case):
    """Run bootstrap_module for each parameterized case."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="bootstrap_module",
        additional_assertions=bootstrap_assertions,
    )


def test_structure_intervals_keep_scalar_boundaries_and_nan_semantics():
    grid = np.linspace(1.0, 5.0, 1025)
    resistances = [
        np.array([1.0, 2.0, 4.0]),
        np.array([2.0, 2.0, 3.0]),
        np.array([3.0, 3.5, 4.0]),
        np.array([4.0, 4.5, 3.5]),
    ]
    capacitances = [
        np.array([0.1, 0.3, 0.7]),
        np.array([0.2, 0.6, 0.9]),
        np.array([0.4, np.nan, 1.1]),
        np.array([0.9, 1.3, 1.7]),
    ]
    interpolators = [interp1d(r, c) for r, c in zip(resistances, capacitances)]
    expected = np.empty((3, grid.size))
    for index, point in enumerate(grid):
        values = []
        for resistance, capacitance, interpolate in zip(
            resistances, capacitances, interpolators
        ):
            if point > resistance[-1]:
                values.append(capacitance[-1])
            elif resistance[0] <= point <= resistance[-1]:
                values.append(interpolate(point))
        expected[0, index] = np.median(values)
        expected[1:, index] = np.percentile(values, [10, 90])

    actual = _bootstrap_structure_intervals(grid, resistances, capacitances)

    np.testing.assert_array_equal(actual, expected)

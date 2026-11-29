"""Temperature prediction module parameterized cases."""

from types import SimpleNamespace

import numpy as np
import pytest

from PyRth import Evaluation
from tests.data.measurement_data import (
    MOSFET_CALIB_DATA,
    MOSFET_DRY_DATA,
)
from tests.test_transient_base import run_evaluation_test
from tests.assertions.temperature_prediction_assertions import (
    temperature_prediction_assertions,
)

# Create a rectangular power function (alternating between 0 and 2W) repeating every 5 seconds
t_values_rect = np.linspace(0, 20, 4000)  # 0-20 seconds with good resolution
p_values_rect = np.zeros_like(t_values_rect)

# Create rectangular pulses: 2W for 2.5s, then 0W for 2.5s, repeating every 5 seconds
for i in range(4):  # Create 4 complete cycles in 20 seconds
    start_idx = i * 1000  # Each cycle is 1000 points (5 seconds)
    mid_idx = start_idx + 500  # Midpoint of the cycle (2.5 seconds)
    if start_idx < len(p_values_rect):
        p_values_rect[start_idx : min(mid_idx, len(p_values_rect))] = 2.0  # 2W for 2.5s

rect_power_data = np.column_stack((t_values_rect, p_values_rect))

test_cases_prediction = [
    {
        "name": "MOSFET_dry_basic_temperature",
        "params": {
            "data": MOSFET_DRY_DATA,
            "output_dir": "tests/output/temp_pred_test",
            "label": "MOSFET_dry_basic_temperature",
            "input_mode": "volt",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "power_data": rect_power_data,
            "lin_sampling_period": 1e-3,
            "evaluation_type": "standard",
        },
    },
    {
        "name": "MOSFET_opt_temperature",
        "params": {
            "data": MOSFET_DRY_DATA,
            "output_dir": "tests/output/temp_pred_test",
            "label": "MOSFET_opt_temperature",
            "input_mode": "volt",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            # Optimization parameters
            "evaluation_type": "optimization",
            "opt_method": "Powell",
            "theo_time": [1e-6, 5e2],
            "theo_time_size": 8000,
            "theo_delta": 1.5 * (2 * np.pi / 360),
            "opt_model_layers": 8,
            "power_data": rect_power_data,
            "lin_sampling_period": 1e-3,
        },
    },
]

@pytest.mark.parametrize(
    "case",
    test_cases_prediction,
    ids=lambda case: case["name"],
)
def test_temperature_prediction(case):
    """Run temperature_prediction_module for each parameter set."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="temperature_prediction_module",
        additional_assertions=temperature_prediction_assertions,
    )


@pytest.mark.parametrize("evaluation_type", ["standard", "optimization"])
def test_single_rc_temperature_rise(evaluation_type, monkeypatch):
    resistance = 2.0  # K/W
    tau = 0.1  # s
    power = 1.0  # W
    time = np.geomspace(1e-5, 2.0, 1600)
    impedance = -resistance * np.expm1(-time / tau)
    evaluation = Evaluation()

    if evaluation_type == "optimization":
        # Supply an exact fitted single-pole response to isolate prediction
        # accuracy from the optimizer's piecewise-uniform line approximation.
        fitted = SimpleNamespace(
            label="single_rc",
            data_handlers=set(),
            theo_log_time=np.log(time),
            theo_imp_deriv=resistance * (time / tau) * np.exp(-time / tau),
        )
        monkeypatch.setattr(evaluation, "_optimization_module", lambda: fitted)

    module = evaluation.temperature_prediction_module({
        "evaluation_type": evaluation_type,
        "data": np.column_stack((time, impedance)),
        "power_data": np.array([[0.0, power], [2.0, power]]),
        "lin_sampling_period": 2e-4,
        "calc_struc": False,
        "bay_steps": 10,
        "log_time_size": 120,
        "minimum_window_size": 15,
        "minimum_window_length": 0.1,
        "expected_var": 1e-8,
    })

    sample_times = tau * np.array([0.25, 1.0, 3.0, 10.0])
    predicted = np.interp(sample_times, module.lin_time_pos, module.predicted_temperature)
    expected = -power * resistance * np.expm1(-sample_times / tau)
    np.testing.assert_allclose(predicted, expected, rtol=0.01, atol=0.002)

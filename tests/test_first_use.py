"""Check the units and axes users see when loading and saving a step."""

import numpy as np
import pytest

from PyRth import Evaluation


@pytest.mark.parametrize("input_mode", ["temp", "volt"])
def test_baseline_and_power_conversion_preserve_elapsed_time(input_mode):
    # The switch occurs at 4 s on the instrument clock. The two baseline
    # readings average to 50 C. A 6 K change at 3 W gives 2 K/W.
    elapsed = np.geomspace(1e-3, 5.0, 120)
    fraction = -np.expm1(-elapsed / 0.2)
    clock = np.r_[3.9, 4.0, 4.0 + elapsed]
    options = {
        "input_mode": input_mode,
        "extrapolate": False,
        "temp_0_avg_range": (0, 2),
        "data_cut_lower": 2,
        "only_make_z": True,
        "power_step": 4.0,
        "optical_power": 1.0,
    }
    if input_mode == "temp":
        readings = np.r_[49.9, 50.1, 50.0 + 6.0 * fraction]
        options["is_heating"] = True
    else:
        # Cooling raises the sensor voltage by 2 mV per kelvin.
        readings = np.r_[0.5002, 0.4998, 0.5 + 0.012 * fraction]
        options["calib"] = np.array([[25.0, 0.55], [75.0, 0.45]])
        options["kfac_fit_deg"] = 1

    result = Evaluation().standard_module({
        **options, "data": np.column_stack((clock, readings)),
    })
    np.testing.assert_allclose(result.time, elapsed, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.impedance, 2.0 * fraction, rtol=0, atol=1e-12)


def test_extrapolation_replaces_only_the_switching_disturbance():
    time = np.geomspace(1e-5, 0.1, 150)
    # The undisturbed temperature falls by 6 K per square root second.
    # A later deviation lies just outside the fitted interval.
    temperature = 40.0 - 6.0 * np.sqrt(time)
    temperature[:20] += 5.0
    temperature[60:] -= 0.1
    result = Evaluation().standard_module({
        "data": np.column_stack((time, temperature)),
        "input_mode": "temp",
        "power_step": 3.0,
        "lower_fit_limit": time[20],
        "upper_fit_limit": time[60],
        "only_make_z": True,
    })

    retained = result.time >= time[20]
    np.testing.assert_array_equal(result.time[retained], time[20:])
    np.testing.assert_allclose(result.impedance[retained], (40.0 - temperature[20:]) / 3.0,
                               rtol=0, atol=1e-12)
    assert np.any(~retained)
    np.testing.assert_allclose(result.impedance[~retained], 2.0 * np.sqrt(result.time[~retained]),
                               rtol=0, atol=1e-12)


def test_structure_files_pair_cumulative_resistance_with_capacity_and_slope(tmp_path):
    time = np.geomspace(1e-4, 10.0, 160)
    impedance = -0.5 * np.expm1(-time / 0.006) - 1.5 * np.expm1(-time / 0.4)
    evaluation = Evaluation()
    result = evaluation.standard_module({
        "data": np.column_stack((time, impedance)),
        "output_dir": str(tmp_path),
        "label": "step",
    })
    evaluation.save_as_csv()

    directory = tmp_path / "step" / "csv"
    resistance, capacity = np.loadtxt(directory / "300_cumul_struc.csv").T
    np.testing.assert_allclose(resistance, np.cumsum(result.cau_res))
    np.testing.assert_allclose(capacity, np.cumsum(result.cau_cap))
    left, slope = np.loadtxt(directory / "310_diff_struc.csv", ndmin=2).T
    assert left.size > 0
    np.testing.assert_allclose(left, resistance[:-1])
    np.testing.assert_allclose(slope, np.diff(capacity) / np.diff(resistance))

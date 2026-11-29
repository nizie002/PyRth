import numpy as np

from PyRth import Evaluation


def test_only_make_z_exports_measured_impedance(tmp_path):
    time = np.geomspace(1e-5, 1.0, 200)
    impedance = -np.expm1(-time / 0.1)
    evaluation = Evaluation()
    module = evaluation.standard_module({
        "data": np.column_stack((time, impedance)),
        "only_make_z": True,
        "output_dir": str(tmp_path),
        "label": "raw",
    })
    evaluation.save_all()

    np.testing.assert_array_equal(module.impedance, impedance)
    assert module.time_spec is None
    csv_file, = (tmp_path / "raw" / "csv").glob("*.csv")
    np.testing.assert_allclose(np.loadtxt(csv_file), np.column_stack((time, impedance)))
    assert [p.name for p in (tmp_path / "raw" / "png").glob("*.png")] == ["10_impedance.png"]


def test_optimized_step_prediction_uses_measurement_cutoff():
    time = np.geomspace(1e-5, 2.0, 500)
    impedance = -2.0 * np.expm1(-time / 0.1)
    cutoff = 0.005
    module = Evaluation().temperature_prediction_module({
        "evaluation_type": "optimization",
        "power_data": np.array([[0., 1.], [2., 1.]]),
        "lin_sampling_period": 2e-4,
        "data": np.column_stack((time, impedance)),
        "lower_fit_limit": cutoff,
        "opt_use_extrapolate": False,
        "theo_time": [1e-6, 3.0],
        "theo_time_size": 600,
        "theo_delta": 0.08,
        "opt_model_layers": 2,
        "struc_init_method": "x_sampling",
        "bay_steps": 20,
        "log_time_size": 120,
    })

    include = time >= cutoff
    np.testing.assert_allclose(module.opt_log_time, np.log(time[include]))
    np.testing.assert_allclose(module.opt_imp, impedance[include])

    # A unit step must reproduce the optimized model's own step response.
    times = np.array([0.025, 0.1, 0.3, 1.0])
    expected = np.interp(np.log(times), module.theo_log_time, module.theo_impedance)
    predicted = np.interp(times, module.lin_time_pos, module.predicted_temperature)
    np.testing.assert_allclose(predicted, expected, rtol=0.02, atol=0.002)


def test_theoretical_csv_flags_select_requested_quantities(tmp_path):
    evaluation = Evaluation()
    evaluation.theoretical_module({
        "theo_resistances": [2.0],
        "theo_capacitances": [0.05],
        "theo_time_size": 100,
        "output_dir": str(tmp_path),
        "label": "theory",
        "save_theo_time_const": False,
        "save_theo_imp_deriv": False,
        "save_theo_impedance": True,
    })
    evaluation.save_as_csv()
    exported = {path.name for path in (tmp_path / "theory" / "csv").glob("*.csv")}
    assert "450_theo_impedance.csv" in exported
    assert not {"420_theo_time_const.csv", "430_theo_sum_time_const.csv",
                "440_theo_imp_deriv.csv"} & exported

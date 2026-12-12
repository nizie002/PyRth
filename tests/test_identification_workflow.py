"""Public and snapshot workflows must agree on one physical network."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

import PyRth
from PyRth import Evaluation, _evaluation_graph as graph
from PyRth.identification.network import from_cauer
from PyRth.transient_core import StructureFunction


def trace():
    time = np.geomspace(1e-5, 5., 192)
    step = -np.expm1(-time[:, None] / [.006, .25]) @ [.6, 2.]
    return np.column_stack((time, step))


def test_checkout_and_public_version_agree():
    project = Path(__file__).parents[1] / "pyproject.toml"
    assert PyRth.__version__ == tomllib.loads(project.read_text())["project"]["version"]


@pytest.mark.parametrize("method", ["smooth_cauer", "generalized_cauer", "poles_or_line"])
def test_direct_step_workflow_returns_a_single_consistent_model(method):
    data = trace()[15:]  # The first available level is already above zero.
    model = Evaluation().standard_module({
        "data": data, "deconv_mode": method, "log_time_size": 83,
        "save_back_impedance": True, "timespec_interpolate_factor": 3,
    })
    np.testing.assert_array_equal(model.time, data[:, 0])
    np.testing.assert_array_equal(model.impedance, data[:, 1])
    assert model.step_offset == 0.
    assert model.step_fit_choice and model.step_fit_evaluations > 0
    assert isinstance(model.step_fit_converged, (bool, np.bool_))
    assert model.total_resistance == pytest.approx(model.int_cau_res[-1], rel=1e-10)
    fitted, slope = model.predict_step(data[:, 0])
    assert model.reconstruction_rmse == pytest.approx(np.sqrt(np.mean((data[:, 1] - fitted)**2)))
    np.testing.assert_allclose(fitted, model.imp_smooth_full)
    assert np.min(slope) >= 0
    assert model.back_imp.shape == model.back_imp_deriv.shape == (83,)
    np.testing.assert_allclose(model.back_imp[[0, -1]], fitted[[0, -1]])
    np.testing.assert_allclose(model.back_imp_deriv[[0, -1]], slope[[0, -1]])
    np.testing.assert_allclose(model.diff_struc, model.cau_cap[1:] / model.cau_res[1:], rtol=2e-9)
    if method == "poles_or_line":
        assert model.structure_source == "lanczos" and model.step_fit_choice == "movable_foster_poles"
        assert model.reconstruction_rmse < 1e-7
    else:
        assert model.structure_source == "direct" and len(model.cau_res) == 48
    source = graph.Identify(data, deconv_mode=method, grid_size=83)
    snapshot = graph.Execution(graph.Plan((source,))).identify(source)
    np.testing.assert_allclose(snapshot.int_cau_res.array, model.int_cau_res)
    np.testing.assert_allclose(snapshot.int_cau_cap.array, model.int_cau_cap)
    np.testing.assert_allclose(snapshot.time_spec.array, model.time_spec)


def test_native_ladder_skips_conversion_and_respects_output_gate(monkeypatch):
    def unexpected(*args):
        pytest.fail("A fitted Cauer ladder was converted a second time.")

    monkeypatch.setattr(StructureFunction, "lanczos", unexpected)
    options = dict(data=trace(), deconv_mode="smooth_cauer")
    model = Evaluation().standard_module(options)
    spectrum = Evaluation().standard_module(dict(options, calc_struc=False))
    assert "structure" in model.data_handlers
    assert "structure" not in spectrum.data_handlers
    assert spectrum.structure_source is None and spectrum.int_cau_res.size == 0
    np.testing.assert_array_equal(spectrum.time_spec, model.time_spec)


def test_export_preserves_original_ladder_impedance_with_small_fast_residues():
    r = np.array([4e-12, .03, .4, 1.7])
    c = np.array([.0002, .001, .01, 2.])
    net = from_cauer(r, c, choice="test", converged=True, evaluations=1)
    s = 1j * np.r_[0., np.geomspace(1e-5, 1e16, 97)]
    impedance = np.zeros_like(s)
    for resistance, capacity in zip(r[::-1], c[::-1]):
        impedance = 1 / (s * capacity + 1 / (resistance + impedance))
    foster = (net.mass / (1 + s[:, None] * net.tau)).sum(axis=1)
    np.testing.assert_allclose(foster, impedance, rtol=2e-10, atol=1e-17)
    assert np.all(np.diff(net.tau) > 0) and np.all(net.mass > 0)


def test_direct_fit_can_be_reused_for_prediction():
    analysis = Evaluation()
    model = analysis.standard_module(dict(data=trace(), deconv_mode="generalized_cauer"))
    power = np.array([[0., 0.], [.05, 2.], [.19, 2.], [.8, 0.]])
    out = analysis.temperature_prediction_module(dict(
        model=model, power_data=power, lin_sampling_period=.002, label="pulse",
    ))
    assert np.isfinite(out.predicted_temperature).all()
    assert out.predicted_temperature.max() > 0
    assert model.structure_source == "direct"


@pytest.mark.parametrize("method", ["poles_or_line", "smooth_cauer", "generalized_cauer"])
def test_step_option_conflict_points_to_derivative_route(method):
    with pytest.raises(ValueError, match="fits impedance directly"):
        Evaluation().standard_module(dict(data=trace(), deconv_mode=method, derivative_method="lowess_sure"))


@pytest.mark.parametrize("derivative", [False, True])
def test_spectrum_export_is_independent_of_backward_outputs(tmp_path, derivative):
    analysis = Evaluation()
    model = analysis.standard_module(dict(
        data=trace(), deconv_mode="smooth_cauer", output_dir=str(tmp_path),
        save_back_impedance=False, save_back_derivative=derivative,
        look_at_backwards_imp_deriv=False, look_at_backwards_impedance=False,
    ))
    analysis.save_as_csv()
    directory = tmp_path / model.label / "csv"
    assert not list(directory.glob("200_*.csv"))
    spectrum, = directory.glob("202_*.csv")
    np.testing.assert_allclose(np.loadtxt(spectrum)[:, 1], model.time_spec)
    gradients = list(directory.glob("201_*.csv"))
    assert len(gradients) == int(derivative)
    if derivative:
        query, slope = np.loadtxt(gradients[0]).T
        np.testing.assert_allclose(slope, model.predict_step(query)[1])


@pytest.mark.parametrize("method", ["poles_or_line", "smooth_cauer", "generalized_cauer", "bounded_refit", "compact_foster"])
def test_changing_response_grid_preserves_the_physical_comparison(method):
    from PyRth._estimator_strategies import _standard_comparison
    from PyRth.utils.optimizer_utils import l2_norm_time_const

    def spectrum(size):
        model = Evaluation().standard_module(dict(data=trace(), deconv_mode=method, log_time_size=size))
        result = _standard_comparison(model)
        assert np.sum(result.spectrum) == pytest.approx(model.total_resistance)
        for pole in np.unique(model.crop_log_time):
            before = result.log_time_constants < pole
            assert np.sum(result.spectrum[before]) == pytest.approx(
                np.sum(model.therm_resist_fost[model.crop_log_time < pole])
            )
            assert result.log_time_constants[before][-1] == np.nextafter(pole, -np.inf)
        return result.log_time_constants, result.spectrum

    assert l2_norm_time_const(*spectrum(250), *spectrum(2000)) == pytest.approx(0.)

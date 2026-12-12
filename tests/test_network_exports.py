"""Check the plotted quantities against small networks with known answers."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.image import imread

from PyRth import Evaluation
from PyRth.exporter.network_figure import NetworkFigure
from PyRth.exporter.transient_figures import CumulStrucFigure, SumTimeSpecFigure, TimeSpecFigure

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"


def test_first_steps_script_fits_both_branches_and_saves_the_documented_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = runpy.run_path(str(EXAMPLES / "first_steps.py"))
    model = example["model"]
    rates = np.array([1., 1/3])
    assert example["level"][0] == pytest.approx(sum(1-np.exp(-rates)), rel=1e-5)
    assert example["slope"][0] == pytest.approx(sum(rates*np.exp(-rates)), rel=1e-5)
    np.testing.assert_allclose(np.exp(model.crop_log_time), [1., 3.], rtol=1e-4)
    np.testing.assert_allclose(model.therm_resist_fost, [1., 1.], rtol=1e-4)
    evaluation = example["evaluation"]
    evaluation.save_figures()
    evaluation.save_as_csv()
    folder = tmp_path / "results" / "two_times"
    # Both Foster branches in series give these exact Cauer section values.
    np.testing.assert_allclose(np.loadtxt(folder / "csv/300_cumul_struc.csv"),
                               [[1.6, .75], [2., 7.]], rtol=1e-4)
    image = imread(folder / "png/34_network.png")
    h, w = image.shape[:2]
    for i in (0, 1):
        for j in (0, 1):
            panel = image[i*h//2:(i+1)*h//2, j*w//2:(j+1)*w//2, :3]
            assert panel.std() > .01


def test_voltage_tutorial_preserves_the_physical_time_and_sign(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = runpy.run_path(str(EXAMPLES / "voltage.py"))
    t = example["time"][1:]
    np.testing.assert_array_equal(example["model"].time, t)
    np.testing.assert_allclose(example["model"].impedance, -2*np.expm1(-t / 3), atol=1e-11)


def test_overlay_uses_measured_window_and_retained_network_for_both_solvers():
    t = np.geomspace(.005, 4., 180)
    data = np.column_stack((t, -2*np.expm1(-t/.4)))
    evaluation = Evaluation()
    ridge, bayes = [
        evaluation.standard_module(dict(data=data, label=label, deconv_mode=mode, bay_steps=17))
        for mode, label in [("ridge", "direct"), ("bayesian", "inverted")]
    ]
    figure = NetworkFigure(ridge)
    step, slope, spectrum, structure = figure.panels
    for model in (ridge, bayes):
        figure.render(model)
        input_points, fitted = step.lines[-2:]
        np.testing.assert_array_equal(input_points.get_xydata(), data)
        x, y = fitted.get_data()
        np.testing.assert_array_equal(x[[0, -1]], t[[0, -1]])
        # An independent evaluation of the Foster branches at every plotted time.
        ratio = x[:, None] / np.exp(model.crop_log_time)
        np.testing.assert_allclose(y, -np.expm1(-ratio) @ model.therm_resist_fost, atol=1e-12)
        np.testing.assert_allclose(slope.lines[-1].get_ydata(),
                                   (ratio * np.exp(-ratio)) @ model.therm_resist_fost, atol=1e-12)
        stairs = spectrum.lines[-1]
        assert stairs.get_drawstyle() == "steps-post"
        assert stairs.get_ydata()[0] == 0
        assert stairs.get_ydata()[-1] == pytest.approx(model.total_resistance)
        np.testing.assert_allclose(structure.lines[-1].get_xdata(), np.cumsum(model.cau_res))
        np.testing.assert_allclose(structure.lines[-1].get_ydata(), np.cumsum(model.cau_cap))
        assert all(line.get_color() == fitted.get_color()
                   for line in (slope.lines[-1], stairs, structure.lines[-1]))
    assert slope.lines[0].get_color() != slope.lines[1].get_color()
    assert "LOWESS/SURE + 17 Bayesian updates" in fitted.get_label()


def test_structure_segment_is_linear_in_physical_capacity_even_above_10000():
    model = SimpleNamespace(label="ladder", output_dir="", int_cau_res=np.array([1., 3., 4.]),
                            int_cau_cap=np.array([.1, 20000., 30000.]))
    figure = CumulStrucFigure(model)
    figure.render(model)
    r, c = figure.ax.lines[0].get_data()
    assert len(r) > 3 and np.all(np.diff(r) > 0)
    np.testing.assert_allclose(c, np.interp(r, model.int_cau_res, model.int_cau_cap), atol=1e-9)
    assert figure.ax.get_ylim()[1] > c[-1] == 30000.


def test_single_branch_spectrum_shows_both_sides_of_the_jump():
    model = SimpleNamespace(label="one", output_dir="", crop_log_time=np.log([2.]),
                            log_time_pad=np.log([2.]), crop_time_spec=np.array([3.]),
                            sum_time_spec=np.array([3.]))
    raw, cumulative = TimeSpecFigure(model), SumTimeSpecFigure(model)
    raw.render(model)
    cumulative.render(model)
    np.testing.assert_allclose(raw.ax.collections[0].get_segments()[0], [[2., 0.], [2., 3.]])
    line = cumulative.ax.lines[0]
    assert line.get_drawstyle() == "steps-post"
    left, jump, right = line.get_xdata()
    assert left < jump == 2. < right
    np.testing.assert_array_equal(line.get_ydata(), [0., 3., 3.])


def test_fourier_overview_labels_the_smoother_and_filter():
    time = np.geomspace(.0001, 5., 240)
    model = Evaluation().standard_module({
        "data": np.column_stack((time, -np.expm1(-time / .06))),
        "deconv_mode": "fourier", "filter_name": "hann", "derivative_method": "monotone_spline",
    })
    figure = NetworkFigure(model)
    figure.render(model)
    assert "monotone spline + hann filter" in figure.panels[0].lines[-1].get_label()
    np.testing.assert_array_equal(figure.panels[0].lines[-1].get_xdata()[[0, -1]], time[[0, -1]])


def test_one_section_network_has_a_visible_point_and_a_limit_label():
    model = SimpleNamespace(
        output_dir="", label="partial", step_fit_choice="movable_foster_poles", step_fit_converged=False,
        log_time_size=250, time=np.array([.1, 1.]), impedance=np.array([.1, .6]),
        predict_step=lambda t: (-np.expm1(-t), t*np.exp(-t)),
        crop_log_time=np.array([0.]), therm_resist_fost=np.ones(1), total_resistance=1.,
        int_cau_res=np.ones(1), int_cau_cap=np.ones(1),
    )
    figure = NetworkFigure(model)
    figure.render(model)
    assert "evaluation limit" in figure.panels[0].lines[-1].get_label()
    point = figure.panels[3].lines[-1]
    assert point.get_marker() == "o"
    np.testing.assert_array_equal(point.get_xydata(), [[1., 1.]])

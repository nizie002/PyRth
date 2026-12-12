"""Numerical and file contracts for the per-family benchmark pages."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.image import imread

from benchmarks.standard_step.six_case_focus import _summarize, write_focus_review
from benchmarks.standard_step.six_case_review import _score_table


def _row(method, key, value, *, status="ok", noise=3.2, family="split"):
    return dict(
        family=family, method=method, input_id=key, noise_percent=noise, reused=False,
        status=status, m_s=value, m_r=value * 2, absolute_r_error_percent=value * 3,
        clean_step_rms_percent=value * 4, derivative_rms_percent=value * 5, fit_seconds=value / 10,
    )


def test_focus_pairs_errors_counts_shared_controls_once_and_times_failed_attempts():
    methods = ["ridge", "poles_or_line"]
    rows = []
    for method in methods:
        control = _row(method, "control", 1.)
        rows.extend([control, dict(control, reused=True), _row(method, "variant", 11.)])
    rows[2]["status"] = "iteration_limit"
    rows.extend([_row("ridge", "hard", 99.), _row("poles_or_line", "hard", 90., status="failed")])

    levels, medians, tails, paired, count, failures, limits = _summarize(rows, methods)
    assert levels == [3.2] and count == 3 and paired == {3.2: 2}
    assert failures == {"ridge": 0, "poles_or_line": 1}
    assert limits == {"ridge": 1, "poles_or_line": 0}
    for method in methods:
        assert medians[method, "m_s"] == [6.]
        np.testing.assert_allclose(tails[method, "m_s"], [2., 10.])
        assert medians[method, "fit_seconds"] == [1.1]


def test_example_names_the_selected_taper_and_its_fitted_ratio():
    row = _row("poles_or_line", "widening", .01, family="wide")
    row.update(step_fit_choice="tapered_diffusion_line", taper_radius_ratio=1.75, bay_steps=None)
    axis = Figure().subplots()
    _score_table(axis, ["poles_or_line"], {"poles_or_line": row})
    labels = [text.get_text() for text in axis.texts]
    assert "Poles or line" in labels
    assert any("taper" in text and "1.75" in text for text in labels)


def test_focus_exports_each_family_even_with_no_paired_error(tmp_path):
    rows = [_row("ridge", "clean", 0., noise=0.), _row("ridge", "bad", 1., family="weak", status="failed")]
    write_focus_review(tmp_path, "quick", rows, ["ridge"])
    for family in ("split", "weak"):
        image = imread(tmp_path / "focus" / f"{family}-scores.png")
        assert image.shape[1] > image.shape[0] and image.std() > 0
    pdf = (tmp_path / "focus-scores.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.count(b"/Type /Page ") == 2

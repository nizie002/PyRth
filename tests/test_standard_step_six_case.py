"""Protect the matched input design and the meaning of its reported scores."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks.standard_step.six_case import METHODS, fit_one, fit_physical_case, get_tier, method_options
from benchmarks.standard_step.six_case_design import (
    FAMILIES, GENERATION_SEEDS, STRENGTHS_MKW, build_background, observation, observation_labels,
)
from benchmarks.standard_step.six_case_review import method_caption
from benchmarks.standard_step.six_case_scores import (
    cauer_curve, fixed_structure_error, published_structure_error, score_pair,
)
from PyRth.utils.optimizer_utils import norm_structure


@pytest.fixture(scope="module")
def background():
    with threadpool_limits(1):
        return build_background(GENERATION_SEEDS["quick"], 0)


def test_matched_cases_preserve_native_clock_and_noise(background):
    cases, effects = background
    assert {case.family for case in cases} == set(FAMILIES)
    assert len(cases) == 1 + 2 * len(effects) == 31
    for first, second in zip(cases[1::2], cases[2::2], strict=True):
        np.testing.assert_array_equal(first.time, second.time)
        assert len(first.time) == 8000
        rms_mkw = 1000 * np.sqrt(np.mean((second.step - first.step)**2))
        assert rms_mkw == pytest.approx(first.strength_mkw, abs=5e-9)
    assert {row["strength_mkw"] for row in effects} == set(STRENGTHS_MKW)
    assert len(observation_labels(1)) == 8
    split = [case for case in cases if case.family == "split" and case.side == 0]
    standardized = []
    for case in split:
        observed = observation(case, GENERATION_SEEDS["quick"], .5, 0)
        np.testing.assert_array_equal(case.time, observed[:, 0])
        standardized.append((observed[:, 1] - case.step) / (.005 * case.total))
    for draw in standardized[1:]:
        np.testing.assert_allclose(draw, standardized[0], atol=2e-13)
    # The size check has generous sampling tolerance and rejects a percent/fraction mixup.
    assert standardized[0].std() == pytest.approx(1., abs=.05)
    independent = observation(split[0], GENERATION_SEEDS["quick"], .5, 1)
    assert not np.array_equal(independent[:, 1], observation(split[0], GENERATION_SEEDS["quick"], .5, 0)[:, 1])


def test_pair_scores_see_reversed_and_missing_contrasts(background):
    cases, _ = background
    for first, second in zip(cases[1::2], cases[2::2], strict=True):
        truth = (first, second)
        exact = score_pair(first.family, truth, truth)
        assert exact["gain"] == pytest.approx(1.)
        assert exact["relative_change_shape_error"] == pytest.approx(0.)
        swapped = score_pair(first.family, truth, truth[::-1])
        assert swapped["gain"] == pytest.approx(-1.)
        assert swapped["relative_change_shape_error"] == pytest.approx(2.)
        missing = score_pair(first.family, truth, (None, second))
        assert missing["gain"] is None
        assert missing["pair_coverage"] == 0.
        assert missing["side_1_correct"] == 1


@pytest.mark.parametrize("method", METHODS)
def test_common_scoring_uses_public_standard_step(background, method):
    cases, _ = background
    ordinary = cases[0]
    with threadpool_limits(1):
        _, [(row, fit)] = fit_physical_case((ordinary, GENERATION_SEEDS["quick"], 0, method))
    assert row["status"] in {"ok", "iteration_limit"}, row["error"]
    assert row["step_offset"] == 0.
    assert row["fixed_coverage"] == 1.
    assert row["converter_error"] < 1e-10
    assert row["m_s"] == pytest.approx(
        norm_structure(*cauer_curve(ordinary), *cauer_curve(fit)), abs=6e-5, rel=3e-4,
    )
    if method in {"lowess_sure", "covariance_lowess", "monotone_spline"}:
        assert row["selected_derivative_method"] == method
        assert row["selected_deconv_mode"] == "bayesian"
        assert row["bay_steps"] == 1_000
        assert "1,000 Bayesian" in method_caption([row])
    if method == "fourier":
        assert row["selected_deconv_mode"] == "fourier" and row["sure_sigma"] > 0
        assert row["bay_steps"] is None
    if method == "bounded_refit":
        assert fit.tau.max() <= ordinary.time[-1] * (1 + 1e-12)


def test_refit_can_finish_a_previously_limited_fast_pair(background):
    cases, _ = background
    case = next(c for c in cases if c.case_id == "00-03-split-0")
    data = observation(case, GENERATION_SEEDS["quick"], .2, 0)
    # This observation used all 35 evaluations in the development reference.
    # A faster solver can pass by converging to the same physical result sooner.
    with threadpool_limits(1):
        fit = fit_one(data, "bounded_refit")
    assert fit.step_fit_converged
    assert 0 < fit.step_fit_evaluations <= 350
    assert np.sum(fit.therm_resist_fost) == pytest.approx(case.total, rel=.001)


def test_fixed_loss_charges_uncovered_resistance():
    truth_r, truth_c = np.array([0., 1.]), np.array([0., 2.])
    fit_r, fit_c = .475 * truth_r, .475 * truth_c
    loss, coverage, common = fixed_structure_error(truth_r, truth_c, fit_r, fit_c)
    assert published_structure_error(truth_r, truth_c, fit_r, fit_c) == pytest.approx(0.)
    assert loss == pytest.approx(.5 * np.log(100.))
    assert coverage == pytest.approx(.5)
    assert common == pytest.approx(0.)
    # Scaling the capacitance by e gives exactly one log-C unit over the domain.
    assert published_structure_error(truth_r, truth_c, truth_r, np.e * truth_c) == pytest.approx(truth_r[-1])


def test_qualification_requires_fresh_seed():
    with pytest.raises(ValueError, match="fresh"):
        get_tier("qualification", GENERATION_SEEDS["development"], 20)


def test_bayesian_iteration_count_is_locked_and_used(background):
    assert get_tier("quick", None, None).bay_steps == 1_000
    assert get_tier("development", None, None).bay_steps == 100_000
    assert get_tier("qualification", 4173, 10).bay_steps == 100_000
    with pytest.raises(ValueError, match="positive integer"):
        get_tier("quick", None, None, 0)
    tier = get_tier("quick", None, None, 7)
    assert method_options("lowess_sure", tier.bay_steps)["bay_steps"] == 7
    assert "bay_steps" not in method_options("ridge", tier.bay_steps)
    ordinary = background[0][0]
    with threadpool_limits(1):
        _, [(row, fit)] = fit_physical_case((ordinary, tier.seed, 0, "lowess_sure"), bay_steps=7)
        data = observation(ordinary, tier.seed, 0., 0)
        longer = fit_one(data, "lowess_sure", bay_steps=70)
    assert row["status"] == "ok" and row["bay_steps"] == 7
    assert "7 Bayesian" in method_caption([row])
    assert fit.tau.size != longer.therm_resist_fost.size or not np.allclose(fit.mass, longer.therm_resist_fost)


def test_focus_keeps_both_sides_and_full_run_input_hashes(tmp_path):
    import csv
    from benchmarks.standard_step.six_case import run

    tier = get_tier("quick", None, None)
    full, focus = tmp_path / "all", tmp_path / "subset"
    run(full, tier, prepare=True)
    design = run(focus, tier, focus=("weak",), prepare=True)
    assert design["logical_fits_per_method"] == 2 * 3 * 8
    for name in ("cases.csv", "inputs.csv", "strengths.csv"):
        with (full / name).open() as file:
            expected = [r for r in csv.DictReader(file)
                        if r.get("family") == "weak" or "-weak-" in r.get("case_id", "")]
        with (focus / name).open() as file:
            assert list(csv.DictReader(file)) == expected
        assert expected
    for invalid_tier, panel in [(get_tier("qualification", 4173, 10), "six_case"), (tier, "graded")]:
        with pytest.raises(ValueError, match="Family selection"):
            run(tmp_path / "invalid", invalid_tier, panel=panel, focus=("weak",), prepare=True)


def test_review_keeps_truth_and_marks_an_unavailable_fit(background):
    from benchmarks.standard_step.six_case_review import _individual_resistances, select_examples

    case = next(c for c in background[0] if c.case_id == "00-03-weak-1")
    rows = [dict(method=method, family=case.family, background=0, strength_mkw=3, side=1,
                 noise_percent=.5, draw=0, input_id="fixed", status=status)
            for method, status in [("ridge", "ok"), ("bounded_refit", "failed")]]
    failure = [dict(row, noise_percent=3.2, input_id="failure") for row in rows]
    rows[1]["status"] = "ok"
    assert select_examples("quick", rows + failure) == ("fixed", "failure")
    page = _individual_resistances(case, ["ridge", "bounded_refit"], {("failure", "ridge"): case},
                                   "failure", "Weak mode", (.5 * min(case.tau), 2 * max(case.tau)))
    for axis in page.axes[:2]:
        tau, weights = axis.lines[0].get_data()
        np.testing.assert_array_equal(tau, case.tau[case.mass > 0])
        assert sum(weights) == pytest.approx(case.total)
    assert "no output" in page.axes[2].get_title()

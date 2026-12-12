"""Contracts for the additional standard-step methods and synthetic panels."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks.measured_transients.__main__ import load_corpus
from benchmarks.standard_step import six_case
from benchmarks.standard_step.six_case_design import array_digest, observation
from benchmarks.standard_step.six_case_panels import DEVICES, graded_background, supplemental_cases


def test_graded_contrasts_preserve_totals_and_change_the_intended_boundary():
    with threadpool_limits(1):
        cases, effects = supplemental_cases("graded", "quick")
    baseline, *variants = cases
    assert len(variants) == len(effects) == 18
    assert len({c.case_id for c in cases}) == 19
    for case in variants:
        direction, site = case.family.split("_")
        np.testing.assert_array_equal(baseline.resistance, case.resistance)
        assert case.capacitance.sum() == pytest.approx(baseline.capacitance.sum(), rel=1e-13)
        fraction = np.cumsum(case.resistance) / case.total
        boundary, = np.flatnonzero(np.isclose(fraction, int(site) / 100))
        change = np.diff(np.log(case.capacitance / baseline.capacitance))[boundary]
        assert change * (1 if direction == "up" else -1) > 0
        rms = 1000 * np.sqrt(np.mean((case.step - baseline.step)**2))
        assert rms == pytest.approx(case.strength_mkw, abs=2e-7)


def test_device_constants_identify_one_real_input_per_device():
    _, traces = load_corpus()
    records = {(trace["source"], trace["trace"]): trace for trace in traces}
    devices = json.loads(DEVICES.read_text(encoding="ascii"))
    assert len(devices) == len({t["group"] for t in traces}) == 14
    selected = [records[d["source"], d["trace"]] for d in devices]
    assert len({t["group"] for t in selected}) == 14
    for device, trace in zip(devices, selected, strict=True):
        assert (device["t_min"], device["t_max"]) == (trace["t"][0], trace["t"][-1])


@pytest.mark.parametrize(("panel", "count"), [("device", 16), ("spreading", 8)])
def test_device_panels_are_distinct_synthetic_ladders(panel, count):
    with threadpool_limits(1):
        cases, effects = supplemental_cases(panel, "quick")
    assert len(cases) == len({case.case_id for case in cases}) == count
    assert len(effects) == count - 2
    assert {case.time[0] for case in cases} == {1e-6, 120e-6}
    by_id = {c.case_id: c for c in cases}
    for effect in effects:
        control, case = by_id[effect["control"]], by_id[effect["changed"]]
        np.testing.assert_array_equal(case.time, control.time)
        assert len(case.time) == 8000 and len(case.resistance) == 720
        assert case.step[-1] == pytest.approx(case.total, rel=1e-6)
        if case.family == "geometry":
            assert case.total < control.total
        else:
            assert case.total == pytest.approx(control.total, rel=1e-13)
        if case.strength_mkw:
            assert effect["achieved_rms_mkw"] == pytest.approx(case.strength_mkw, abs=.00025)
        if case.family in {"wide", "narrow"}:
            # At equal halfway resistance the widening slab has stored less
            # capacity than a uniform one. Constriction reverses that order.
            halfway = np.interp(.5 * case.total, case.resistance.cumsum(), case.capacitance.cumsum())
            assert (halfway < .5 * case.capacitance.sum()) == (case.family == "wide")


def test_supplementary_truth_is_reserved_for_development():
    with pytest.raises(ValueError, match="quick and development"):
        supplemental_cases("graded", "qualification")


def test_returned_iteration_limit_keeps_scores_and_charges_strict_loss(monkeypatch):
    tier = six_case.get_tier("quick", None, None)
    with threadpool_limits(1):
        case = next(graded_background(0))
        data = observation(case, tier.seed, 0., 0)
        run = six_case.fit_one(data, "generalized_cauer")
    # Keep a complete real public result and simulate exhausting the budget.
    run.step_fit_converged = False
    monkeypatch.setattr(six_case, "fit_one", lambda *_: run)
    _, [(row, model)] = six_case.fit_physical_case((case, tier.seed, 0, "generalized_cauer"))
    assert row["input_id"] == array_digest(data)
    assert row["status"] == "iteration_limit" and model is not None
    assert row["step_fit_converged"] is False
    assert row["step_fit_choice"] in {"smooth_cauer", "generalized_cauer"}
    assert row["structure_source"] == "direct"
    assert row["step_fit_evaluations"] > 0
    assert np.isfinite(row["m_s"])
    assert row["fixed_cauer"] < row["fixed_cauer_strict"] == pytest.approx(np.log(100.))

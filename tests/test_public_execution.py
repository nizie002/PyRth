"""Verify that the normal public entry points execute typed plans."""

import logging

import numpy as np
import pytest

from PyRth import Evaluation, _public_workflows as workflows
from PyRth import transient_defaults as defaults
from PyRth._evaluation_graph import Execution, Plan


@pytest.mark.parametrize(
    "method, overrides, plans",
    [
        ("standard_module", {"only_make_z": True}, ("STANDARD",)),
        ("standard_module", {"save_back_impedance": True}, ("STANDARD", "BACKWARD_IMPEDANCE")),
        ("standard_module", {"save_back_derivative": True}, ("STANDARD", "BACKWARD_IMPEDANCE")),
        ("standard_module", {}, ("STANDARD",)),
        ("optimization_module", {}, ("OPTIMIZATION", "STANDARD")),
        (
            "temperature_prediction_module", {"evaluation_type": "optimization"},
            ("PREDICTION", "OPTIMIZATION", "STANDARD"),
        ),
        ("theoretical_module", {}, ("THEORY",)),
        (
            "standard_module_set", {"evaluation_type": "standard", "deconv_mode": "bayesian", "bay_steps": [8, 12]},
            ("SWEEP", "SWEEP_ROW", "STANDARD", "SWEEP_ROW", "STANDARD"),
        ),
        (
            "bootstrap_module", {"evaluation_type": "bootstrap_optimization", "bootstrap_mode": "from_theo"},
            ("BOOTSTRAP", "THEORY", "BOOTSTRAP_REPLICA", "OPTIMIZATION", "STANDARD",
             "BOOTSTRAP_REPLICA", "OPTIMIZATION", "STANDARD"),
        ),
        (
            "comparison_module", {"evaluation_type": "bootstrap_standard", "deconv_mode": "bayesian", "bay_steps": [8]},
            ("COMPARISON", "SWEEP", "SWEEP_ROW", "BOOTSTRAP", "THEORY",
             "BOOTSTRAP_REPLICA", "STANDARD", "BOOTSTRAP_REPLICA", "STANDARD"),
        ),
    ],
)
def test_public_workflows_execute_parent_and_child_plans(method, overrides, plans, monkeypatch):
    observed = []
    run = Execution.run

    def trace(plan, *args, **kwargs):
        assert isinstance(plan, Plan)
        observed.append(plan)
        return run(plan, *args, **kwargs)

    monkeypatch.setattr(Execution, "run", staticmethod(trace))
    time = np.geomspace(1e-6, 2.0, 800)
    options = dict(
        data=np.column_stack((time, -2.0 * np.expm1(-time / 0.1))), label="execution",
        iterable_keywords=["bay_steps"], bay_steps=12, log_time_size=120,
        theo_time=[1e-6, 2.], theo_time_size=400, theo_delta=0.08,
        theo_resistances=[2.], theo_capacitances=[0.1],
        struc_init_method="x_sampling", opt_model_layers=2,
        power_data=np.array([[0., 1.], [2., 1.]]), repetitions=2, random_seed=193,
        save_back_impedance=False, save_back_derivative=False,
        look_at_backwards_imp_deriv=False, look_at_backwards_impedance=False,
    )
    evaluation = Evaluation()
    result = getattr(evaluation, method)({**options, **overrides})
    expected = [getattr(workflows, name) for name in plans]
    assert len(observed) == len(expected)
    assert all(actual is planned for actual, planned in zip(observed, expected))
    for module in result if isinstance(result, list) else [result]:
        assert evaluation.modules[module.label] is module


@pytest.mark.parametrize("name,value", [("opt_recalc_forward", False), ("total_calls", 1), ("fig_total_calls", 1)])
def test_removed_input_keys_raise_with_the_parameter_name(name, value):
    with pytest.raises(ValueError, match=name):
        Evaluation().standard_module({"only_make_z": True, name: value})


def test_stage_chains_and_snapshot_plans_validate_before_execution():
    def stage(value):
        pytest.fail("validation must precede execution")

    with pytest.raises(ValueError, match="plan must contain"):
        Plan((stage,))
    plan = Plan.start(stage)
    with pytest.raises(ValueError, match="only executable stages"):
        Plan((*plan.nodes, object()))
    with pytest.raises(TypeError, match="snapshot execution"):
        Execution(plan)


def test_parameter_merge_checks_nonreflexive_defaults(monkeypatch, caplog):
    class NonReflexiveInt(int):
        def __eq__(self, other):
            return False

    nonreflexive = {"theo_delta": float("nan"), "precision": NonReflexiveInt(100)}
    for key, value in nonreflexive.items():
        monkeypatch.setitem(defaults._ALL_DEFAULTS, key, value)
    monkeypatch.setattr(defaults, "_last_logged_params", {})
    monkeypatch.setattr(logging.getLogger("PyRthLogger"), "propagate", True)
    with caplog.at_level("DEBUG", logger="PyRthLogger"):
        merged = defaults.validate_and_merge_defaults(nonreflexive, {})
    assert all(merged[key] is value for key, value in nonreflexive.items())
    assert "using non-default theo_delta" in caplog.text
    assert "using non-default precision" in caplog.text

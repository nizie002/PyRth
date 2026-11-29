"""Numerical regression tests for time-constant spectrum recovery."""

import numpy as np
import pytest

from PyRth import Evaluation, transient_engine
from PyRth.transient_core import StructureFunction


@pytest.mark.parametrize(("steps", "expected_mass"), [
    (1, [2 / 3, 4 / 3]),
    (2, [1 / 2, 3 / 2]),
])
def test_bayesian_update_matches_hand_calculation(monkeypatch, steps, expected_mass):
    response = np.array([[1.0, 0.5], [0.0, 0.5]])
    monkeypatch.setattr(transient_engine, "response_matrix", lambda domain, size: response)
    module = StructureFunction({"bay_steps": steps})
    module.log_time_pad = np.array([0.0, 0.5])
    module.pad_time_size = 2
    module.log_time_delta = 0.5
    module.imp_deriv_interp = np.array([2.0, 2.0])

    # Starting at (2, 2), the first prediction is (3, 1). Back-projecting the
    # ratios (2/3, 2) gives gains (2/3, 4/3) and a density of (4/3, 8/3).
    # Next the gains are (3/4, 9/8), giving (1, 3). Bin mass is density * 0.5.
    module.perform_bayesian_deconvolution()
    np.testing.assert_allclose(module.time_spec, expected_mass, rtol=1e-12)


@pytest.mark.parametrize(("mode", "grid_size"), [("lasso", 6), ("adaptive", 4)])
def test_lasso_recovers_resistance_and_impedance(mode, grid_size):
    # With these measurement times both grids include the two physical poles.
    time = np.arange(2, 513) / 32
    tau = np.array([0.25, 4.0])
    resistance = np.array([1.5, 0.8])
    impedance = -np.expm1(-time[:, None] / tau) @ resistance
    module = Evaluation().standard_module({
        "data": np.column_stack((time, impedance)),
        "deconv_mode": mode,
        "log_time_size": grid_size,
        "bay_steps": 10,
        "lasso_alpha": 1e-6,
        "lasso_tol": 1e-9,
        "lasso_max_iter": 100_000,
        "calc_struc": False,
    })

    fitted_r = module.therm_resist_fost
    fitted_tau = fitted_r * module.therm_capa_fost
    peaks = np.sort(np.argsort(fitted_r)[-2:])
    np.testing.assert_allclose(fitted_tau[peaks], tau, rtol=1e-12)
    # The positive L1 penalty allows small shrinkage of the recovered resistances.
    np.testing.assert_allclose(fitted_r[peaks], resistance, rtol=1e-3)
    np.testing.assert_allclose(fitted_r.sum(), resistance.sum(), rtol=1e-3)
    reconstructed = -np.expm1(-time[:, None] / fitted_tau) @ fitted_r
    np.testing.assert_allclose(reconstructed, impedance, rtol=1e-3)

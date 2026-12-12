"""Numerical regression tests for time-constant spectrum recovery."""

from concurrent.futures import ThreadPoolExecutor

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


def test_bayesian_fft_matches_dense_on_large_measurement_grid():
    time = np.geomspace(1e-8, 100.0, 1536)
    tau = np.array([2e-5, 0.08, 6.0])
    impedance = -np.expm1(-time[:, None] / tau) @ np.array([1.5, 0.8, 2.0])
    parameters = {
        "data": np.column_stack((time, impedance)),
        "deconv_mode": "bayesian",
        "log_time_size": 4096,
        "bay_steps": 40,
        "calc_struc": False,
    }

    dense = Evaluation().standard_module(dict(parameters, bay_solver="dense"))
    fft = Evaluation().standard_module(dict(parameters, bay_solver="fft"))

    np.testing.assert_allclose(fft.time_spec, dense.time_spec, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(fft.sum_time_spec, dense.sum_time_spec, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fft.back_imp, dense.back_imp, rtol=1e-10, atol=1e-12)


def test_bayesian_auto_handles_a_32768_bin_grid_without_a_dense_matrix(monkeypatch):
    def forbid_dense(*args):
        pytest.fail("auto built a dense matrix for a large uniform grid")

    monkeypatch.setattr(transient_engine, "response_matrix", forbid_dense)
    grid = np.linspace(-32.0, 8.0, 32768)
    active = np.array([0, 1, 5000, 12000, grid.size - 2, grid.size - 1])
    observed = np.zeros_like(grid)
    observed[active] = [0.3, 0.2, 2.0, 0.5, 1.0, 0.05]

    # Multiplicative updates leave the initial zero bins at zero. Compute an
    # independent dense reference using only the active rows and columns.
    active_grid = grid[active]
    differences = active_grid[:, None] - active_grid[None, :]
    normalization = np.exp(grid - np.exp(grid)).sum()
    matrix = np.exp(differences - np.exp(differences)) / normalization
    expected = observed[active].copy()
    for _ in range(1000):
        expected *= matrix.T @ (observed[active] / (matrix @ expected))

    result = transient_engine.solve_bayesian(grid, observed, 1000)

    assert np.count_nonzero(result) == len(active)
    np.testing.assert_allclose(result[active], expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(result.sum(), observed.sum(), rtol=1e-12)


def test_bayesian_auto_uses_dense_on_nonuniform_grids(monkeypatch):
    monkeypatch.setattr(transient_engine, "_BAYESIAN_FFT_MIN_SIZE", 4)
    grid = np.array([-2.0, -1.0, 0.0, 0.5])
    observed = np.array([0.0, 1.0, 0.2, 0.1])

    actual = transient_engine.solve_bayesian(grid, observed, 3)
    dense = transient_engine.solve_bayesian(grid, observed, 3, "dense")

    np.testing.assert_array_equal(actual, dense)
    with pytest.raises(ValueError, match="uniform log-time grid"):
        transient_engine.solve_bayesian(grid, observed, 3, "fft")


def test_bayesian_fft_recomputes_uncertain_products(monkeypatch):
    grid = np.linspace(-6.0, 2.0, 33)
    observed = np.linspace(0.5, 1.5, grid.size)
    dense = transient_engine.solve_bayesian(grid, observed, 1, "dense")
    irfft = transient_engine.irfft

    def perturb_projection(*args, **kwargs):
        projected = irfft(*args, **kwargs)
        projected[0] = 0.0
        projected[grid.size - 1] = -np.finfo(float).eps
        return projected

    monkeypatch.setattr(transient_engine, "_solve_fftw", None)
    monkeypatch.setattr(transient_engine, "irfft", perturb_projection)
    result = transient_engine.solve_bayesian(grid, observed, 1, "fft")

    np.testing.assert_allclose(result, dense, rtol=1e-12, atol=1e-12)


def test_native_bayesian_fft_matches_scipy_under_concurrent_solves(monkeypatch):
    if transient_engine._solve_fftw is None:
        pytest.skip("Optional FFTW backend is unavailable")

    grid = np.linspace(-30.0, 5.0, 254)
    observations = []
    for center in (-20.0, -13.0, -8.0, 0.0):
        samples = np.zeros(2 * grid.size)
        observed = samples[::2]
        observed[:] = np.exp(-((grid - center) ** 2))
        observed[1::2] = 0.0
        observations.append(observed)

    with monkeypatch.context() as fallback:
        fallback.setattr(transient_engine, "_solve_fftw", None)
        expected = [
            transient_engine.solve_bayesian(grid, observed, 2048, "fft")
            for observed in observations
        ]

    def forbid_scipy(*args, **kwargs):
        pytest.fail("The native FFTW backend unexpectedly fell back to SciPy")

    monkeypatch.setattr(transient_engine, "rfft", forbid_scipy)

    def solve(observed):
        return transient_engine.solve_bayesian(grid, observed, 2048, "fft")

    serial = [solve(observed) for observed in observations]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(solve, observations))

    for result, repeated, reference, observed in zip(results, serial, expected, observations):
        np.testing.assert_array_equal(result, repeated)
        np.testing.assert_allclose(result, reference, rtol=1e-8, atol=1e-12)
        np.testing.assert_array_equal(result[observed == 0.0], 0.0)
        np.testing.assert_allclose(result.sum(), observed.sum(), rtol=1e-12)


@pytest.mark.parametrize("solver", ["dense", "fft"])
def test_bayesian_zero_handling_only_skips_zero_observations(solver):
    grid = np.linspace(-40.0, 40.0, 161)
    observed = np.zeros_like(grid)
    np.testing.assert_array_equal(
        transient_engine.solve_bayesian(grid, observed, 1, solver), observed
    )

    # The cross-kernel contribution at the right endpoint underflows. Its
    # diagonal contribution also rounds to zero for a subnormal observation.
    observed[0] = 1.0
    observed[-1] = np.nextafter(0.0, 1.0)
    with pytest.raises(FloatingPointError, match="positive observation"):
        transient_engine.solve_bayesian(grid, observed, 1, solver)


@pytest.mark.parametrize(("mode", "grid_size", "bay_solver"), [
    ("lasso", 6, "auto"),
    ("adaptive_lasso", 4, "dense"),
    ("adaptive_lasso", 4, "fft"),
])
def test_lasso_recovers_resistance_and_impedance(mode, grid_size, bay_solver):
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
        "bay_solver": bay_solver,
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

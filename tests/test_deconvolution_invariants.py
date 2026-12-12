"""Numerical regression tests for time-constant spectrum recovery."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from PyRth import Evaluation, transient_engine
from PyRth.transient_core import StructureFunction


def test_lowess_right_center_only_corrects_an_isolated_one_ulp_tie():
    grid = np.arange(-8.0, 3.0)
    knot = grid[4]
    after = np.nextafter(knot, np.inf)
    np.testing.assert_equal(transient_engine._lowess_center_index(grid, knot), 4)
    np.testing.assert_equal(transient_engine._lowess_center_index(grid, after), 4)
    np.testing.assert_equal(
        transient_engine._lowess_center_index(grid, np.nextafter(after, np.inf)), 5
    )

    # Keep the right anchor for an exact next knot and a one-ULP midpoint.
    grid[5] = np.nextafter(after, np.inf)
    np.testing.assert_equal(transient_engine._lowess_center_index(grid, after), 5)
    grid[5] = after
    np.testing.assert_equal(transient_engine._lowess_center_index(grid, after), 5)


@pytest.fixture
def clock_scaling_trace():
    time = np.geomspace(1e-6, 8.0, 513)
    impedance = -np.expm1(-time[:, None] / [3e-4, 0.15]) @ [0.8, 1.4]
    return time, impedance, 1e-4


def test_lowess_slope_is_equivariant_at_a_native_knot(clock_scaling_trace):
    time, impedance, scale = clock_scaling_trace
    options = (250, 12, 0.09, 0.01, 0.01)
    baseline = transient_engine.derivative(impedance, np.log(time), *options)
    shifted = transient_engine.derivative(impedance, np.log(time * scale), *options)

    np.testing.assert_allclose(shifted[1], baseline[1], rtol=0, atol=1e-13)


@pytest.mark.parametrize(("noise_sd", "selected_count"), [(0.02, 6), (0.09, 5)])
def test_lowess_noise_scale_selects_the_expected_line_at_the_first_reading(
    noise_sd, selected_count
):
    log_time = 0.6 * np.arange(6)
    levels = np.array([1.00, 1.03, 1.06, 1.09, 1.12, 1.12])
    # At the first query the fourth reading anchors both possible frames.
    # Its influence on the predicted level is 0.115 for five readings and
    # 0.287 for six. The latter fits closer to 1.09, but pays a larger
    # 2 * noise_sd**2 * influence penalty (see the differentiation guide).
    # Solve the winning line independently by weighted least squares.
    positions = log_time[:selected_count]
    weights = (1 - (np.abs(np.arange(selected_count) - 3) / 3) ** 3) ** 3
    design = np.column_stack((np.ones(selected_count), positions))
    expected, *_ = np.linalg.lstsq(
        np.sqrt(weights)[:, None] * design, np.sqrt(weights) * levels[:selected_count],
        rcond=None,
    )

    fitted, slopes, *_ = transient_engine.derivative(levels, log_time, 6, 5, noise_sd, 0., 0.)

    np.testing.assert_allclose([fitted[0], slopes[0]], expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lags", [[0, 1, 2, -2, -1], [0, 1, 2, -3, -2, -1]])
def test_fourier_kernel_samples_signed_circular_lags(lags):
    module = StructureFunction({})
    module.log_time_delta = 0.25
    module.pad_time_size = len(lags)
    module.log_time_pad = -11.0 + np.arange(len(lags)) * module.log_time_delta
    module.imp_deriv_interp = np.ones(len(lags))
    module.fft_signal()

    module.fft_weight()

    offsets = np.asarray(lags) * module.log_time_delta
    expected = np.exp(offsets - np.exp(offsets))
    np.testing.assert_allclose(module.trans_weight, expected, rtol=1e-14)
    np.testing.assert_allclose(module.fft_wgt, np.fft.fft(expected) * module.log_time_delta,
                               rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("bins", [250, 251])
@pytest.mark.parametrize("mode", ["bayesian", "fourier"])
def test_default_derivative_standard_fit_is_equivariant_under_clock_scaling(
    clock_scaling_trace, bins, mode
):
    time, impedance, scale = clock_scaling_trace
    options = dict(deconv_mode=mode, filter_name="hann", filter_range=0.6,
                   log_time_size=bins, struc_method="lanczos")
    baseline = Evaluation().standard_module(dict(options, data=np.column_stack((time, impedance))))

    shifted_time = time * scale
    shifted = Evaluation().standard_module(
        dict(options, data=np.column_stack((shifted_time, impedance)))
    )

    np.testing.assert_allclose(shifted.log_time_pad - np.log(scale), baseline.log_time_pad,
                               rtol=0, atol=1e-13)
    np.testing.assert_allclose(shifted.time_spec, baseline.time_spec, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(shifted.predict_step(shifted_time), baseline.predict_step(time),
                               rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(shifted.int_cau_res[-1], baseline.int_cau_res[-1], rtol=1e-12)


def test_fourier_discarded_frequencies_cannot_poison_retained_bins():
    module = StructureFunction({"filter_name": "rectangular", "filter_range": 0.0})
    module.log_time_delta = 0.5
    module.fft_freq = np.fft.fftfreq(4, module.log_time_delta)
    module.fft_idi = np.array([4, 1, 1, 1], dtype=complex)
    module.fft_wgt = np.array([2, 0, 0, 0], dtype=complex)

    # The window passes only DC. A quotient at any other bin is irrelevant.
    with np.errstate(divide="raise", invalid="raise"):
        module.fft_time_spec()

    np.testing.assert_array_equal(module.time_spec, np.full(4, 0.25))


@pytest.fixture
def centered_branch_slope():
    # A 1 K/W branch at 1 s. The exact slope samples cover only part of its rise.
    log_time = np.arange(-8, 8) / 4
    time = np.exp(log_time)
    return log_time, time * np.exp(-time)


def test_fourier_hann_recovers_the_filtered_single_branch(centered_branch_slope):
    log_time, slope = centered_branch_slope
    module = StructureFunction({"filter_name": "hann", "filter_range": 0.6})
    module.log_time_delta = 0.25
    module.pad_time_size = log_time.size
    module.imp_deriv_interp = slope
    module.fft_signal()
    module.fft_weight()
    module.fft_time_spec()

    # The centered branch is a circular shift by eight samples. The window
    # passes DC, halves the +/- 0.25 pair and removes everything from +/- 0.5
    # outward. Their inverse is a constant plus one cosine about the branch.
    expected = (1 + np.cos(2 * np.pi * log_time / 4)) / 16
    np.testing.assert_allclose(module.time_spec, expected, rtol=0, atol=1e-14)
    assert module.sum_time_spec[-1] == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("solver", ["dense", "fft"])
def test_bayesian_padding_cannot_restore_unobserved_resistance(centered_branch_slope, solver):
    log_time, slope = centered_branch_slope
    module = StructureFunction({"bay_solver": solver, "bay_steps": 20})
    module.log_time_delta = 0.25
    module.log_time_pad = np.r_[log_time[0] - 0.25, log_time, log_time[-1] + 0.25]
    module.pad_time_size = module.log_time_pad.size
    module.imp_deriv_interp = np.pad(slope, 1)

    module.perform_bayesian_deconvolution()

    # Each observation is allocated once. The sampled slope area is about
    # 0.88633 K/W even though the full physical branch contributes 1 K/W.
    np.testing.assert_array_equal(module.time_spec[[0, -1]], 0.0)
    assert module.sum_time_spec[-1] == pytest.approx(slope.sum() / 4, abs=1e-13)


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


@pytest.mark.parametrize(("bins", "span", "steps", "native_available", "tries_native"), [
    (239, 40.0, 1, True, False),
    (240, 40.0, 1, True, True),
    (254, 80.0, 1000, True, True),
    (254, 80.1, 1000, True, False),
    (254, 40.0, 1000, False, False),
    (254, 40.0, 3.5, True, False),
    (254, 40.0, 0, True, False),
])
def test_bayesian_auto_dispatch_and_native_planning_fallback(
    monkeypatch, bins, span, steps, native_available, tries_native
):
    grid = np.linspace(-span / 2, span / 2, bins)
    observed = np.exp(grid + 3.0 - np.exp(grid + 3.0))
    expected = transient_engine.solve_bayesian(grid, observed, steps, "dense")
    attempts = []

    def reject_plan(size, fft_size, iterations, *args):
        attempts.append((size, iterations))
        return False

    monkeypatch.setattr(transient_engine, "_solve_fftw", reject_plan if native_available else None)
    result = transient_engine.solve_bayesian(grid, observed, steps, "auto")

    assert attempts == ([(bins, steps)] if tries_native else [])
    if tries_native:
        # A planning failure restarts with SciPy's guarded transform.
        np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-12)
    else:
        np.testing.assert_array_equal(result, expected)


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

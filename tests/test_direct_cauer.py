"""Numerical checks for fitting a Cauer ladder to the supplied step."""

import numpy as np
import pytest

from PyRth.identification import direct_cauer
from PyRth.identification import Float64Array
from PyRth.identification.network import IdentifiedNetwork, from_cauer


def test_two_coupled_rungs_have_collective_time_constants() -> None:
    # The two heat balances in direct_cauer.rst give the source impedance
    # (3 + 4s) / ((1 + s)(1 + 4s)). Neither time constant equals the local RC.
    fit = from_cauer(
        np.array([2., 1.]), np.array([1., 2.]), choice="example", converged=True, evaluations=0,
    )
    np.testing.assert_allclose(fit.tau, [1., 4.], rtol=1e-13)
    np.testing.assert_allclose(fit.mass, [1 / 3, 8 / 3], rtol=1e-13)


def _reference(site: int = 0, factor: float = 1.) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Solve the heat equation independently with a dense symmetric eigensystem."""
    t = np.geomspace(1e-8, 20., 600)
    r = np.diff(np.linspace(0., 1., 49)**1.65)
    c = r.copy()
    c[site:] *= factor
    conductance = np.diag(1 / r + np.r_[0., 1 / r[:-1]])
    conductance -= np.diag(1 / r[:-1], 1) + np.diag(1 / r[:-1], -1)
    rate, vectors = np.linalg.eigh(conductance / np.sqrt(np.outer(c, c)))
    z = -np.expm1(-t[:, None] * rate) @ (vectors[0]**2 / (c[0] * rate))
    return t, z, c


def _check_port(fit: IdentifiedNetwork) -> None:
    assert fit.resistance is not None and fit.capacitance is not None
    assert fit.resistance.shape == fit.capacitance.shape == (48,)
    assert np.all(fit.resistance > 0) and np.all(fit.capacitance > 0)
    assert np.all(fit.tau > 0) and np.all(fit.mass > 0)
    assert np.all(np.diff(fit.tau) > 0)
    s = 1j * np.r_[0., np.geomspace(.01, 1e10, 65)]
    ladder = np.zeros_like(s)
    for r, c in zip(fit.resistance[::-1], fit.capacitance[::-1], strict=True):
        ladder = 1 / (s * c + 1 / (r + ladder))
    foster = (1 / (1 + s[:, None] * fit.tau)) @ fit.mass
    np.testing.assert_allclose(foster, ladder, rtol=2e-10, atol=1e-13)


def test_smooth_recovers_capacity_and_resistance_in_physical_units() -> None:
    t, z, c = _reference()
    # Scaling the clock by six and resistance by three doubles capacity.
    fit = direct_cauer.fit_smooth_cauer(6 * t, 3 * z)
    assert fit.choice == "smooth_cauer" and fit.converged
    assert 0 < fit.evaluations <= 44
    assert fit.capacitance is not None
    np.testing.assert_allclose(fit.capacitance, 2 * c, rtol=1e-5)
    np.testing.assert_allclose(fit.mass.sum(), 3., rtol=1e-7)
    _check_port(fit)


def test_late_start_preserves_the_full_rise_from_already_settled_modes() -> None:
    # The independent reference sums all 48 modes from switch-on. By 1 s
    # the fast modes contribute about 0.1 K/W despite negligible slopes.
    time, step, capacity = _reference(12, 10.)
    retained = time >= 1.
    result = direct_cauer._response(time[retained], capacity, 1.)
    np.testing.assert_allclose(result.prediction, step[retained], atol=1e-10, rtol=0.)


def test_noisy_uniform_density_retains_the_smooth_solution() -> None:
    t, z, _ = _reference()
    y = z + .005 * np.random.default_rng(42).standard_normal(len(z))
    base = direct_cauer.fit_smooth_cauer(t, y)
    fit = direct_cauer.fit_generalized_cauer(t, y)
    assert fit.choice == "smooth_cauer" and fit.converged
    assert fit.evaluations > base.evaluations  # Include the rejected trial.
    np.testing.assert_array_equal(fit.mass, base.mass)
    np.testing.assert_array_equal(fit.capacitance, base.capacitance)


@pytest.mark.parametrize(("site", "factor"), [(12, 10.), (6, .1)])
def test_resolved_jump_sign_and_location_without_supplying_the_site(site: int, factor: float) -> None:
    t, z, c = _reference(site, factor)
    y = z + .0005 * np.random.default_rng(42).standard_normal(len(z))
    base = direct_cauer.fit_smooth_cauer(t, y)
    fit = direct_cauer.fit_generalized_cauer(t, y)
    assert fit.choice == "generalized_cauer" and fit.converged
    assert base.evaluations < fit.evaluations <= 3 * 44
    assert fit.resistance is not None and fit.capacitance is not None
    assert base.capacitance is not None
    change = np.diff(np.log(fit.capacitance / fit.resistance))
    index = np.argmax(abs(change))
    assert abs(index + 1 - site) <= 1
    assert change[index] * np.sign(np.log(factor)) > .5
    assert np.mean(abs(np.log(fit.capacitance / c))) < np.mean(abs(np.log(base.capacitance / c)))
    _check_port(fit)


def test_analytic_sensitivities_include_smooth_and_jump_controls() -> None:
    t = np.geomspace(1e-7, 1., 80)
    basis = np.column_stack((direct_cauer._SPLINE, direct_cauer._JUMPS[:, 11]))
    params = np.linspace(-4., 1., basis.shape[1])

    def model(x: Float64Array) -> direct_cauer._Response:
        capacity = direct_cauer._LINKS * np.exp(basis @ x)
        return direct_cauer._response(t, capacity, 1.)

    h = 1e-5
    numeric = np.column_stack([
        (model(params + h * d).prediction - model(params - h * d).prediction) / (2 * h)
        for d in np.eye(len(params))
    ])
    np.testing.assert_allclose(model(params).shape_jacobian(basis), numeric, atol=5e-9, rtol=1e-5)


def test_invalid_observations_do_not_create_an_artificial_ladder() -> None:
    t = np.arange(1., 10.)
    for fit in (direct_cauer.fit_generalized_cauer, direct_cauer.fit_smooth_cauer):
        for bad in (t[::-1], t - 1., np.r_[t[:-1], np.nan], t[:-1]):
            with pytest.raises(ValueError, match="increasing positive times"):
                fit(bad, t)
        with pytest.raises(ValueError, match="positive impedance scale"):
            fit(t, np.zeros_like(t))


@pytest.mark.parametrize(("r", "c"), [([1.], [1., 2.]), ([1.], [0.]), ([-1.], [1.]), ([1.], [np.nan])])
def test_invalid_ladder_cannot_be_exported_as_a_passive_spectrum(r, c):
    with pytest.raises(ValueError, match="positive R and C"):
        from_cauer(np.array(r), np.array(c), choice="invalid", converged=True, evaluations=1)

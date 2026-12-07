"""Small physical invariants for Foster-to-Cauer conversion helpers."""

import numpy as np
import pytest

from PyRth import Evaluation, transient_engine, transient_mpfr_utils
from PyRth.transient_core import StructureFunction
from PyRth.transient_mpfr_utils import boor_golub_cauer


def test_boor_golub_preserves_dc_resistance_and_single_branch():
    resist = [1, 2]
    capa = [1, 1]
    cauer_res, cauer_cap = boor_golub_cauer(resist, capa)

    np.testing.assert_allclose(cauer_res, [8 / 3, 1 / 3], rtol=1e-12)
    assert len(cauer_res) == len(cauer_cap) == 2
    assert np.sum(cauer_res) == np.sum(resist)

    one_res, one_cap = boor_golub_cauer([2], [1])
    np.testing.assert_allclose(one_res, [2])
    np.testing.assert_allclose(one_cap, [1])


def test_boor_golub_evaluation_uses_foster_elements_directly(monkeypatch):
    def unexpected_polynomial_build(*args):
        raise AssertionError("Boor-Golub does not need impedance polynomials")

    monkeypatch.setattr(transient_mpfr_utils, "make_z_s", unexpected_polynomial_build)
    time = np.geomspace(1e-5, 1, 200)
    module = Evaluation().standard_module({
        "data": np.column_stack((time, -np.expm1(-time / 0.1))),
        "log_time_size": 70,
        "bay_steps": 20,
        "struc_method": "boor_golub",
    })

    np.testing.assert_allclose(module.int_cau_res[-1], module.therm_resist_fost.sum())


@pytest.mark.parametrize("options, minimum", [({}, 2), ({"deconv_mode": "bayesian"}, 21)])
def test_evaluation_preserves_foster_impedance(options, minimum):
    time = np.geomspace(1e-5, 1, 200)
    impedance = -np.expm1(-time / 0.01) - 2 * np.expm1(-time / 0.1)
    module = Evaluation().standard_module({
        "data": np.column_stack((time, impedance)),
        "log_time_size": 40,
        "bay_steps": 30,
        **options,
    })

    foster_r = module.therm_resist_fost
    tau = foster_r * module.therm_capa_fost
    assert module.struc_method == "lanczos"
    assert len(module.cau_res) == len(module.cau_cap) == len(tau) >= minimum

    s = 1j * np.r_[0, 1 / tau]
    foster_z = (foster_r / (1 + s[:, None] * tau)).sum(axis=1)
    cauer_z = np.zeros_like(s)
    for r, c in zip(module.cau_res[::-1], module.cau_cap[::-1]):
        series = r + cauer_z
        cauer_z = series / (1 + (s * series) * c)
    np.testing.assert_allclose(cauer_z, foster_z, rtol=1e-12, atol=0)


def test_lanczos_stops_at_finite_foster_order():
    resist, capa = transient_engine.lanczos_inner(
        np.array([1.0, 1.0]), np.array([2.0, 3.0])
    )
    assert len(resist) == len(capa) == 2
    assert np.all(np.isfinite(resist))
    assert np.all(np.isfinite(capa))
    assert np.all(np.asarray(resist) > 0)
    assert np.all(np.asarray(capa) > 0)


def test_lanczos_uses_distinct_foster_rates_as_order():
    resist, capa = transient_engine.lanczos_inner(
        np.array([1.0, 0.5, 1.0, 0.5]), np.array([1.0, 2.0, 5.0, 10.0])
    )
    assert len(resist) == len(capa) == 2
    np.testing.assert_allclose(sum(resist), 18.0, rtol=1e-12)
    assert np.all(np.isfinite(capa))


@pytest.mark.parametrize(("method", "convert"), [
    ("sobhy", StructureFunction.j_fraction_methods),
    ("khatwani", StructureFunction.j_fraction_methods),
    ("polylong", StructureFunction.poly_long_div),
    ("boor_golub", StructureFunction.boor_golub),
    ("lanczos", StructureFunction.lanczos),
])
@pytest.mark.parametrize(("resistances", "capacitances", "order"), [
    pytest.param([1, 2, 3], [1, 2, 4], 3, id="distinct"),
    pytest.param([1, 3, 2], [1, 4, 0.5], 2, id="repeated"),
    pytest.param([1, 2, 3], [1, 0.50000001, 4], 3, id="close-but-distinct"),
    pytest.param([1, 2], [1, 0.5], 1, id="single-distinct-pole"),
    pytest.param([1, 2, 3, 4], [1e-6, 0.01, 10, 1000], 4, id="widely-spaced"),
])
def test_converter_matches_foster_impedance_at_frequencies(
    method, convert, resistances, capacitances, order
):
    foster_r = np.array(resistances, dtype=float)
    foster_c = np.array(capacitances, dtype=float)
    # Probe each pole as well as DC, which must equal the sum of the Foster R's.
    s = 1j * np.r_[0, 0.1, 1, 10, 1 / (foster_r * foster_c)]
    foster_z = sum(r / (1 + s * r * c) for r, c in zip(foster_r, foster_c))

    module = StructureFunction({"struc_method": method})
    module.therm_resist_fost = foster_r
    module.therm_capa_fost = foster_c
    if method != "lanczos":
        module.mpfr_foster_impedance()
    convert(module)

    assert len(module.cau_res) == len(module.cau_cap) == order
    assert np.all(module.cau_res > 0)
    assert np.all(module.cau_cap > 0)
    # Work from the shorted end toward the port. Each C shunts the remaining R + Z.
    cauer_z = np.zeros_like(s)
    for r, c in zip(module.cau_res[::-1], module.cau_cap[::-1]):
        cauer_z = 1 / (s * c + 1 / (r + cauer_z))
    np.testing.assert_allclose(cauer_z, foster_z, rtol=1e-12)


def test_lanczos_has_no_absolute_capacitance_cutoff():
    # R / k and C * k preserve every time constant and scale Z(s) by 1 / k.
    foster_r = np.array([1., 2., 3.])
    foster_c = np.array([1., 2., 4.])
    r, c = transient_engine.lanczos_inner(foster_c, foster_r)
    scale = 1e5
    scaled_r, scaled_c = transient_engine.lanczos_inner(foster_c * scale, foster_r / scale)
    np.testing.assert_allclose(np.asarray(scaled_r) * scale, r, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(scaled_c) / scale, c, rtol=1e-12)


def test_lanczos_keeps_a_weakly_coupled_slow_pole_with_significant_resistance():
    # The slow branch contributes 2 K/W at DC despite its tiny coupling.
    foster_r = np.array([1., 2.])
    foster_c = np.array([1., 1e34])
    r, c = transient_engine.lanczos_inner(foster_c, foster_r)
    assert len(r) == len(c) == 2
    np.testing.assert_allclose(sum(r), 3., rtol=1e-12)
    s = 1j / (2e34)
    expected = sum(foster_r / (1 + s * foster_r * foster_c))
    tail = 1 / (s * c[1] + 1 / r[1])
    np.testing.assert_allclose(1 / (s * c[0] + 1 / (r[0] + tail)), expected, rtol=1e-12)


def test_lanczos_checks_dc_when_the_last_capacitance_overflows():
    # Two nearly identical, very slow poles give a second C above float64
    # range. Its resistance is negligible in the first case and measurable
    # in the second. The Foster DC resistance is exactly 2 K/W in both.
    r = np.ones(2)
    c = 1e300 * np.array([1., 1. + 1e-9])
    cauer_r, cauer_c = transient_engine.lanczos_inner(c, r)
    assert len(cauer_r) == len(cauer_c) == 1
    np.testing.assert_allclose(cauer_r, [2.], rtol=1e-15)
    c[1] = 1e300 * (1. + 1e-5)
    with pytest.raises(FloatingPointError, match="DC resistance"):
        transient_engine.lanczos_inner(c, r)


@pytest.mark.parametrize("decades", [5, 20])
def test_lanczos_preserves_impedance_on_long_log_uniform_grids(decades):
    # At this order the cumulative capacitance of the exact ladder can
    # exceed float64 range even though the Foster impedance is well resolved.
    foster_r = np.geomspace(0.02, 20, 8192)
    tau = np.geomspace(10.0 ** (-decades / 2), 10.0 ** (decades / 2), len(foster_r))
    module = StructureFunction({"struc_method": "lanczos"})
    module.therm_resist_fost = foster_r
    module.therm_capa_fost = tau / foster_r
    module.lanczos()

    assert np.all(np.isfinite(module.int_cau_cap))
    s = 1j * np.r_[0, np.geomspace(0.01 / tau[-1], 100 / tau[0], 100)]
    foster_z = (foster_r / (1 + s[:, None] * tau)).sum(axis=1)
    cauer_z = np.zeros_like(s)
    for r, c in zip(module.cau_res[::-1], module.cau_cap[::-1]):
        series = r + cauer_z
        cauer_z = series / (1 + (s * series) * c)
    np.testing.assert_allclose(cauer_z, foster_z, atol=0, rtol=2e-11)

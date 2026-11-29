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
def test_converter_matches_foster_impedance_at_frequencies(method, convert):
    foster_r = np.array([1.0, 2.0, 3.0])
    foster_c = np.array([1.0, 2.0, 4.0])
    s = np.array([0j, 0.1j, 1j, 10j])
    foster_z = sum(r / (1 + s * r * c) for r, c in zip(foster_r, foster_c))

    module = StructureFunction({"struc_method": method, "blockwise_sum_width": 1})
    module.therm_resist_fost = foster_r
    module.therm_capa_fost = foster_c
    if method != "lanczos":
        module.mpfr_foster_impedance()
    convert(module)

    assert len(module.cau_res) == len(module.cau_cap) == len(foster_r)
    # Work from the shorted end toward the port. Each C shunts the remaining R + Z.
    cauer_z = np.zeros_like(s)
    for r, c in zip(module.cau_res[::-1], module.cau_cap[::-1]):
        cauer_z = 1 / (s * c + 1 / (r + cauer_z))
    np.testing.assert_allclose(cauer_z, foster_z, rtol=1e-12)

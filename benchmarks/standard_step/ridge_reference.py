"""Synthetic reference networks and scoring for the passive ridge comparison."""

import csv

import numpy as np

from scipy.linalg import eigh_tridiagonal

from PyRth.utils.optimizer_utils import norm_structure

FAMILIES = ("lumped", "weak_interface", "graded", "distributed")
MISSING = float(np.log(100.0))


def ladder(links, capacities, *, driver="auto"):
    # Thermal energy balance C dT/dt + G T = e0, heat sink at far end.
    g=1/links
    diag=(g+np.r_[0,g[:-1]])/capacities
    off=-g[:-1]/np.sqrt(capacities[:-1]*capacities[1:])
    lam,v=eigh_tridiagonal(diag,off,lapack_driver=driver)
    return 1/lam, v[0]**2/(capacities[0]*lam)


def ladder_error(r, tau, ladder_r, ladder_c):
    """Compare driving-point responses across the populated Foster band."""
    s = 1j*np.r_[0., 1/np.geomspace(tau.min(), tau.max(), 64)]
    foster = (r/(1 + s[:, None]*tau)).sum(axis=1)
    cauer = np.zeros_like(s)
    for resistance, capacity in zip(ladder_r[::-1], ladder_c[::-1], strict=True):
        series = resistance+cauer
        cauer = series/(1+s*series*capacity)
    ratio = float(np.max(np.abs(foster-cauer))/r.sum())
    return ratio if np.isfinite(ratio) else None


def truth(rng, family):
    total = rng.uniform(2, 12)
    if family == "distributed":
        fraction = rng.uniform(.14, .75)
        r = total * np.array([fraction, 1 - fraction])
        rc = rng.uniform(.024, .20)
        c = rc / r
        first = np.arctan(np.sqrt(r[0] / r[1]))
        repeat = np.pi * np.arange(1, 600)
        eigenvalues = np.r_[first, repeat + first, repeat - first] ** 2
        tau, mass = rc / eigenvalues, r[0] / eigenvalues
        # The omitted modes are saturated by the first queried time. Keep
        # their known DC remainder as one even faster atom in spectral truth.
        return r, c, np.r_[tau, tau.min() / 4], np.r_[mass, total - mass.sum()]

    r = np.exp(rng.uniform(-1, 1, 5))
    r *= total / r.sum()
    density = np.geomspace(.00025, .075, len(r)) * rng.uniform(.7, 1.4, len(r))
    if family == "weak_interface":
        density[1] = density[0] * rng.uniform(1.05, 1.22)
    if family == "graded":
        density = np.geomspace(.0003, .11, len(r)) * rng.uniform(.8, 1.2, len(r))
    c = r * density
    tau, mass = ladder(r, c)
    return r, c, tau, mass


def response(t, tau, mass):
    ratio = t[:, None] / tau
    return -np.expm1(-ratio) @ mass, (ratio * np.exp(-ratio)) @ mass


def spectrum_error(tau, mass, fitted_tau, fitted_mass):
    x, y = np.log(tau), np.log(fitted_tau)
    knots = np.union1d(x,y)
    knots = np.r_[-20., knots[(knots > -20) & (knots < 10)], 10.]
    middle = knots[:-1] + .5 * np.diff(knots)

    def accumulated(axis, weights):
        order = np.argsort(axis)
        return np.r_[0., np.cumsum(weights[order])][np.searchsorted(axis[order], middle)]

    delta = accumulated(x, mass) - accumulated(y, fitted_mass)
    return float(np.sqrt(np.diff(knots) @ delta**2))


def structure_metrics(r, c, mod):
    fit_r, fit_c = np.asarray(mod.cau_res), np.asarray(mod.cau_cap)
    if (
        not fit_r.size or not np.isfinite(np.r_[fit_r, fit_c]).all()
        or np.any(fit_r <= 0) or np.any(fit_c <= 0)
    ):
        raise ValueError("Nonpositive, empty or nonfinite Cauer ladder")
    truth_r, truth_c = np.r_[0., r.cumsum()], np.r_[0., c.cumsum()]
    recovered_r, recovered_c = np.r_[0., fit_r.cumsum()], np.r_[0., fit_c.cumsum()]
    total = truth_r[-1]
    check = ladder_error(
        mod.therm_resist_fost, np.exp(mod.crop_log_time), fit_r, fit_c
    )
    if check is None or check > 1e-10:
        raise ValueError(f"Foster to Cauer relative port error {check}")
    resistance = np.linspace(.05, .90, 321) * total
    truth_cap = np.interp(resistance, truth_r, truth_c)
    recovered = np.interp(resistance, recovered_r, recovered_c)
    error = np.minimum(np.abs(np.log(recovered / truth_cap)), MISSING)
    covered = resistance <= recovered_r[-1]
    return dict(
        fixed_cauer=float(np.mean(np.where(covered, error, MISSING))),
        coverage=float(covered.mean()),
        terminal_error_pp=100 * float((recovered_r[-1] - total) / total),
        m_s=norm_structure(truth_r, truth_c, recovered_r, recovered_c),
        converter_error=check,
    )


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="ascii") as file:
        csv_writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        csv_writer.writeheader()
        csv_writer.writerows(rows)

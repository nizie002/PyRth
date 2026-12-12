"""Absolute and paired scores for the matched six-case benchmark."""

import numpy as np

from .ridge_reference import MISSING, spectrum_error

CAP_LIMIT = 1e6  # J/K, first crossing sets the published metric's endpoint.
PORT_TOLERANCE = 1e-10
QUADRATURE = np.polynomial.legendre.leggauss(16)
SPECTRUM_FAMILIES = {"split", "relocate", "weak"}


def cumulative(values):
    return np.r_[0., values.cumsum()]


def cauer_curve(network):
    return cumulative(network.resistance), cumulative(network.capacitance)


def log_spectrum(network):
    order = np.argsort(network.tau)
    return np.log(network.tau[order]), cumulative(network.mass[order])


def quadrature(edges):
    """Apply local Gauss integration separately between all interpolation knots."""
    offsets, weights = QUADRATURE
    half_width = np.diff(edges) / 2
    array = (edges[:-1] + half_width)[:, None] + half_width[:, None] * offsets
    return array.ravel(), (half_width[:, None] * weights).ravel()


def published_structure_error(truth_r, truth_c, fit_r, fit_c):
    """Integrate absolute log-C error (K/W) with the historical cap convention."""
    keep = np.r_[True, np.diff(fit_r) > 0]
    fit_r, fit_c = fit_r[keep], fit_c[keep]
    above = np.flatnonzero(fit_c >= CAP_LIMIT)
    if len(above):
        stop = above[0]
        crossing = np.interp(CAP_LIMIT, fit_c[stop - 1:stop + 1], fit_r[stop - 1:stop + 1])
        fit_r, fit_c = np.r_[fit_r[:stop], crossing], np.r_[fit_c[:stop], CAP_LIMIT]
    knots = np.union1d(truth_r, fit_r)
    end = fit_r[-1]
    query, weights = quadrature(np.r_[0., knots[(knots > 0.) & (knots < end)], end])
    truth = np.interp(query, truth_r, truth_c)
    beyond = query > truth_r[-1]
    truth[beyond] += (query[beyond] - truth_r[-1]) * np.diff(truth_c)[-1] / np.diff(truth_r)[-1]
    fitted = np.interp(query, fit_r, fit_c)
    return float(weights @ np.abs(np.log(np.clip(fitted, 1e-300, CAP_LIMIT)) -
                                  np.log(np.clip(truth, 1e-300, CAP_LIMIT))))


def fixed_structure_error(truth_r, truth_c, fit_r, fit_c):
    """Integrate on 5-90% of true R and charge ln(100) for missing coverage."""
    low, high = truth_r[-1] * np.array([.05, .90])
    end = min(high, fit_r[-1])
    if end <= low:
        return MISSING, 0., None
    knots = np.union1d(truth_r, fit_r)
    query, weights = quadrature(np.r_[low, knots[(knots > low) & (knots < end)], end])
    error = np.abs(np.log(np.interp(query, truth_r, truth_c)) - np.log(np.interp(query, fit_r, fit_c)))
    coverage = (end - low) / (high - low)
    loss = float(weights @ np.minimum(error, MISSING)) / (high - low) + (1 - coverage) * MISSING
    return loss, coverage, float(weights @ error) / (end - low)


def converter_error(fit, time):
    """Compare complex Foster and Cauer port impedances on a shared grid and DC."""
    s = 1j * np.r_[0., np.geomspace(.001 / time[-1], 1000 / time[0], 193)]
    foster = (fit.mass / (1 + s[:, None] * fit.tau)).sum(axis=1)
    cauer = np.zeros_like(s)
    for r, c in zip(fit.resistance[::-1], fit.capacitance[::-1], strict=True):
        series = r + cauer
        cauer = series / (1 + s * series * c)
    return float(np.max(np.abs(foster - cauer)) / fit.mass.sum())


def score_fit(case, measured, fit):
    vectors = (fit.tau, fit.mass, fit.resistance, fit.capacitance)
    if any(v.ndim != 1 or not v.size or not np.all(np.isfinite(v) & (v > 0)) for v in vectors):
        raise ValueError("Empty, nonpositive or nonfinite passive network.")
    if len(fit.tau) != len(fit.mass) or len(fit.resistance) != len(fit.capacitance):
        raise ValueError("Inconsistent passive network dimensions.")
    check = converter_error(fit, case.time)
    if not np.isfinite(check) or check > PORT_TOLERANCE:
        raise ValueError(f"Foster/Cauer port mismatch {check:.3g}.")

    truth_r, truth_c = cauer_curve(case)
    fit_r, fit_c = cauer_curve(fit)
    fixed, coverage, common = fixed_structure_error(truth_r, truth_c, fit_r, fit_c)
    total_error = 100 * (fit.total - case.total) / case.total

    def rms_percent(delta):
        return 100 * float(np.sqrt(np.mean(delta**2))) / case.total

    row = dict(
        m_s=published_structure_error(truth_r, truth_c, fit_r, fit_c),
        m_r=spectrum_error(case.tau, case.mass, fit.tau, fit.mass),
        signed_r_error_percent=total_error, absolute_r_error_percent=abs(total_error),
        fixed_cauer=fixed, fixed_coverage=coverage, fixed_common_cauer=common,
        clean_step_rms_percent=rms_percent(fit.step - case.step),
        derivative_rms_percent=rms_percent(fit.derivative - case.derivative),
        observed_step_rms_percent=rms_percent(fit.step - measured[:, 1]),
        converter_error=check, terminal_resistance=fit.total,
        retained_foster=len(fit.mass), cauer_rungs=len(fit.resistance),
    )
    if not np.all(np.isfinite([value for value in row.values() if value is not None])):
        raise ValueError("Nonfinite benchmark score.")
    return row


def pair_coordinates(family, truth, fits):
    """Return a feature axis, truth and scored fit values on common support."""
    curves = (*truth, *fits)
    if family == "terminal":
        values = [np.array([curve.total]) if curve else None for curve in curves]
        return np.ones(1), values, [float(fit is not None) for fit in fits]
    if family == "line_interface":
        low, high = truth[0].total * np.array([.05, .95])
        points = np.linspace(low, high, 513)
        weights = np.full(len(points), (high - low) / (len(points) - 1))
        weights[[0, -1]] *= .5
        coverage = [
            (1. if np.isclose(fit.total, high, rtol=8 * np.finfo(float).eps, atol=0)
             else float(np.clip((fit.total - low) / (high - low), 0., 1.)))
            if fit else 0. for fit in fits
        ]
        values = [np.log(np.interp(points, *cauer_curve(curve))) if curve and fraction == 1. else None
                  for curve, fraction in zip(curves, (1., 1., *coverage), strict=True)]
        return weights, values, coverage
    if family not in SPECTRUM_FAMILIES:
        raise ValueError(f"Unknown paired family {family!r}.")

    tau = np.sort(truth[0].tau)
    if family == "weak":
        low, high = (np.log(tau[:-1]) + np.log(tau[1:])) / 2
    else:
        all_tau = np.r_[truth[0].tau, truth[1].tau]
        local = all_tau[all_tau < tau[-1]]
        low, high = np.log(local.min() / 1.1), np.log(local.max() * 1.1)
    spectra = [log_spectrum(curve) if curve else None for curve in curves]
    knots = np.unique(np.clip(np.concatenate([
        np.array([low, high]), *(spectrum[0] for spectrum in spectra if spectrum is not None),
    ]), low, high))
    values = [
        spectrum[1][np.searchsorted(spectrum[0], knots[:-1], side="right")] if spectrum else None
        for spectrum in spectra
    ]
    return np.diff(knots), values, [float(fit is not None) for fit in fits]


def score_pair(family, truth, fits):
    """Measure how independently fitted steps retain a controlled physical difference."""
    weights, (a, b, fit_a, fit_b), coverage = pair_coordinates(family, truth, fits)
    contrast = b - a

    def dot(left, right):
        return float((weights * left) @ right)

    norm = dot(contrast, contrast)
    if not np.isfinite(norm) or norm <= 0.:
        raise ValueError(f"Unscorable physical contrast for {family!r}.")
    row = dict(
        pair_status="incomplete_pair", pair_coverage=min(coverage),
        side_0_coverage=coverage[0], side_1_coverage=coverage[1],
        truth_contrast_norm_sq=norm, gain=None, relative_change_shape_error=None,
        relative_orthogonal_error=None, direction_correct=0,
        terminal_true_delta=None, terminal_fit_delta=None, terminal_delta_error=None,
    )
    for side, fit in enumerate((fit_a, fit_b)):
        score = -dot(contrast, (fit - a) + (fit - b)) / norm if fit is not None else None
        row[f"side_{side}_score"] = score
        row[f"side_{side}_correct"] = int(score is not None and score * (1 - 2 * side) > 0)
    row["both_sides_correct"] = row["side_0_correct"] * row["side_1_correct"]
    if family == "terminal":
        row["terminal_true_delta"] = float(contrast[0])
    if fit_a is not None and fit_b is not None:
        change = fit_b - fit_a
        gain = dot(change, contrast) / norm
        error = change - contrast
        orthogonal = change - gain * contrast
        row.update(
            pair_status="ok", gain=gain, direction_correct=int(gain > 0.),
            relative_change_shape_error=np.sqrt(dot(error, error) / norm),
            relative_orthogonal_error=np.sqrt(dot(orthogonal, orthogonal) / norm),
        )
        if family == "terminal":
            row.update(terminal_fit_delta=float(change[0]), terminal_delta_error=float(error[0]))
    return row

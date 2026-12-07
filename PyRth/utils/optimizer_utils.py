"""Utility helpers for optimizer objective calculations."""

import numpy as np


def ext_weighted_diff(x_vals, y_1, y_2, weight):
    """Compute weighted L2 distance using trapezoidal integration."""

    return np.sqrt(np.trapezoid(((y_1 - y_2) * weight) ** 2, x=x_vals))


def weighted_diff_sum(x_vals, y_1, y_2, weight):
    """Compute weighted Euclidean difference without integration."""

    del x_vals  # kept for signature compatibility
    return np.sqrt(np.sum(((y_1 - y_2) * weight) ** 2))


def weighted_diff(x_vals, y_1, y_2):
    """Measure L2 difference between two curves over shared x-axis."""

    return np.sqrt(np.trapezoid((y_1 - y_2) ** 2, x=x_vals))


def log_log_weighted_diff(x_vals, y_1, y_2):
    """Compute L2 difference in log-domain, skipping non-positive values."""

    safe = (y_1 > 0) & (y_2 > 0)
    y1_filt = y_1[safe]
    y2_filt = y_2[safe]
    x_filt = x_vals[safe]
    return np.sqrt(np.trapezoid((np.log(y1_filt) - np.log(y2_filt)) ** 2, x=x_filt))


def weighted_relativ_diff(x_vals, y_1, y_2):
    """Relative difference penalizing proportionate deviations between curves."""

    return np.sqrt(np.trapezoid(((y_1 - y_2) / (y_1 + y_2)) ** 2, x=x_vals))


def l2_norm_time_const(theo_x, theo_y, compare_x, compare_y, sum_given=False):
    """Compare cumulative time-constant *bin masses* on a common domain.

    Accumulate resistance per bin once. With ``sum_given=True``, the comparison
    input already contains cumulative resistance.
    """

    theo_x = np.asarray(theo_x)
    compare_x = np.asarray(compare_x)
    sum_theo_y = np.cumsum(np.asarray(theo_y))
    sum_compare_y = (
        np.asarray(compare_y)
        if sum_given
        else np.cumsum(np.asarray(compare_y))
    )
    lo = max(theo_x[0], compare_x[0])
    hi = min(theo_x[-1], compare_x[-1])
    if hi <= lo:
        raise ValueError("time-constant domains do not overlap")
    common_x = np.union1d(theo_x, compare_x)
    common_x = common_x[(common_x >= lo) & (common_x <= hi)]
    theo_c = np.interp(common_x, theo_x, sum_theo_y)
    compare_c = np.interp(common_x, compare_x, sum_compare_y)
    return np.sqrt(np.trapezoid((compare_c - theo_c) ** 2, x=common_x))


def norm_structure(theo_x, theo_y, compare_x, compare_y):
    """Integrate absolute log-capacitance error from theoretical start to recovered end."""
    theo_x, theo_y = np.asarray(theo_x), np.asarray(theo_y)
    compare_x, compare_y = np.asarray(compare_x), np.asarray(compare_y)
    cap_limit = 1e6
    min_res = theo_x[np.argmin(theo_y)]

    # A cumulative structure begins at (0, 0), even if its first sample is later.
    if compare_x[0] > 0:
        compare_x, compare_y = np.r_[0, compare_x], np.r_[0, compare_y]
    if theo_x[0] > 0:
        theo_x, theo_y = np.r_[0, theo_x], np.r_[0, theo_y]

    peak = np.argmax(np.minimum(compare_y, cap_limit))
    max_res = compare_x[peak]
    if peak > 0 and compare_y[peak] > cap_limit:
        crossing = slice(peak - 1, peak + 1)
        max_res = np.interp(cap_limit, compare_y[crossing], compare_x[crossing])
    if max_res < min_res:
        raise ValueError("recovered structure ends before the theoretical lower bound")
    if max_res == min_res:
        return 0.0

    # Midpoints keep the logarithm well defined at the cumulative origin.
    edges = np.linspace(min_res, max_res, 1_000_001)
    resistance = (edges[:-1] + edges[1:]) / 2
    del edges  # The million-point grid is no longer needed during interpolation.
    recovered = np.interp(resistance, compare_x, compare_y)
    theoretical = np.interp(resistance, theo_x, theo_y)
    if max_res > theo_x[-1]:
        previous = np.searchsorted(theo_x, theo_x[-1]) - 1
        if previous >= 0:
            slope = (theo_y[-1] - theo_y[previous]) / (theo_x[-1] - theo_x[previous])
            beyond = resistance > theo_x[-1]
            theoretical[beyond] += slope * (resistance[beyond] - theo_x[-1])

    del resistance
    log_error = np.log(np.clip(recovered, 1e-300, cap_limit)) - np.log(
        np.clip(theoretical, 1e-300, cap_limit)
    )
    return (max_res - min_res) * np.mean(np.abs(log_error))

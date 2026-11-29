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
    """Integrate absolute log differences over the shared resistance range."""

    theo_x = np.asarray(theo_x)
    theo_y = np.asarray(theo_y)
    compare_x = np.asarray(compare_x)
    compare_y = np.asarray(compare_y)
    min_res = max(theo_x[0], compare_x[0])
    max_res = min(theo_x[-1], compare_x[-1])
    if max_res <= min_res:
        raise ValueError("structure-function resistance domains do not overlap")
    compare_y_capped = np.clip(compare_y, 1e-300, 1e6)
    theo_y_capped = np.clip(theo_y, 1e-300, 1e6)
    res_fine = np.linspace(min_res, max_res, 1_000_000)
    theo_y_fine = np.interp(res_fine, theo_x, theo_y_capped)
    compare_y_fine = np.interp(res_fine, compare_x, compare_y_capped)
    theo_y_fine = np.log(theo_y_fine)
    compare_y_fine = np.log(compare_y_fine)
    return np.trapezoid(np.abs(compare_y_fine - theo_y_fine), x=res_fine)

"""Core numerical routines for transient analysis."""

import logging

import numpy as np
from numba import njit
from scipy.fft import irfft, next_fast_len, rfft

logger = logging.getLogger("PyRthLogger")

# At smaller grids the dense BLAS products can be faster than guarded FFTs.
_BAYESIAN_FFT_MIN_SIZE = 1536


@njit(cache=True)
def polyfit(x, y, weights):
    """Return weighted linear fit coefficients (slope, intercept)."""

    total_weight = 0.0
    weighted_sum_x = 0.0
    weighted_sum_y = 0.0
    for weight, value_x, value_y in zip(weights, x, y):
        total_weight += weight
        weighted_sum_x += weight * value_x
        weighted_sum_y += weight * value_y

    weighted_mean_x = weighted_sum_x / total_weight
    weighted_mean_y = weighted_sum_y / total_weight

    numerator = 0.0
    denominator = 0.0
    for weight, value_x, value_y in zip(weights, x, y):
        centered_x = value_x - weighted_mean_x
        numerator += weight * centered_x * (value_y - weighted_mean_y)
        denominator += weight * centered_x ** 2
    if denominator == 0:
        raise ValueError("Denominator in slope calculation is zero")

    slope = numerator / denominator
    intercept = weighted_mean_y - slope * weighted_mean_x

    return (slope, intercept)


@njit(cache=True)
def derivative(
    impedance,
    log_time,
    log_time_size,
    window_increment,
    minimum_window_length,
    maximum_window_length,
    minimum_window_size,
    min_index,
    expected_var,
    pad_factor_pre,
    pad_factor_after,
):
    """Compute smoothed impedance and derivative on a log-time grid."""

    best_window_length = None

    full_window = [-window_increment, 0.0, window_increment]
    lower_window = [0.0, window_increment]
    upper_window = [-window_increment, 0.0]

    log_time_interp = np.linspace(
        log_time[0],
        log_time[-1],
        log_time_size + 1,
    )[:-1]

    log_time_delta = (log_time[-1] - log_time[0]) / log_time_size

    lent = len(log_time)
    leni = len(log_time_interp)
    pad_number_pre = int(log_time_size * pad_factor_pre)
    pad_number_after = int(log_time_size * pad_factor_after)
    leng = leni + pad_number_pre + pad_number_after

    global_weight = np.append(
        (log_time[1:] - log_time[:-1]),
        (log_time[-1] - log_time[-2]),
    )

    imp_smooth = np.zeros(leni)
    imp_deriv_interp = np.zeros(leng)

    n = 0
    n_data = pad_number_pre

    for t_val in log_time_interp:

        best_poly_val = 1e200
        best_diff_val = 1e200
        best_estimator = 1e200
        last_window_length = best_window_length

        if last_window_length is not None:
            if minimum_window_length < last_window_length < maximum_window_length:
                bw_steps = full_window
            elif last_window_length >= maximum_window_length:
                bw_steps = upper_window
            elif last_window_length <= minimum_window_length:
                bw_steps = lower_window
            else:
                bw_steps = full_window
        else:
            bw_steps = [
                minimum_window_length + i * window_increment
                for i in range(
                    int(
                        (maximum_window_length - minimum_window_length)
                        / window_increment
                    )
                    + 1
                )
            ]
            last_window_length = 0.0

        for bw in bw_steps:
            window_length = last_window_length + bw
            window_length = max(
                min(window_length, maximum_window_length), minimum_window_length
            )

            index = max(np.searchsorted(log_time, t_val), min_index)
            center_time = log_time[index]

            up_bound = np.searchsorted(log_time, t_val + window_length) + 1
            low_bound = np.searchsorted(log_time, t_val - window_length)

            while up_bound - low_bound < minimum_window_size:
                up_bound += 1
                low_bound -= 1

            while low_bound < 0:
                up_bound += 1
                low_bound += 1

            while up_bound > lent:
                up_bound -= 1
                low_bound -= 1

            t_frame = log_time[low_bound:up_bound]
            z_frame = impedance[low_bound:up_bound]

            center_index = np.searchsorted(t_frame, center_time)

            max_dist_cd1 = center_time - t_frame[0]
            max_dist_cd2 = t_frame[-1] - center_time
            max_dist = max_dist_cd1 if max_dist_cd1 > max_dist_cd2 else max_dist_cd2
            frame_weight = (1 - np.abs((t_frame - center_time) / max_dist) ** 3) ** 3

            spacing_weight = global_weight[low_bound:up_bound]
            weight = frame_weight * spacing_weight

            coefs = polyfit(t_frame, z_frame, weight)
            poly_value = coefs[0] * t_val + coefs[1]

            var = expected_var**2
            dif_spread = 0.1

            z_frame_copy = z_frame.copy()
            z_frame_copy[center_index] = impedance[index] - dif_spread * poly_value
            coefs_lower = polyfit(t_frame, z_frame_copy, weight)
            polval_lower = coefs_lower[0] * t_val + coefs_lower[1]

            z_frame_copy[center_index] = impedance[index] + dif_spread * poly_value
            coefs_upper = polyfit(t_frame, z_frame_copy, weight)
            polval_upper = coefs_upper[0] * t_val + coefs_upper[1]

            diff_term = abs(
                (polval_upper - polval_lower) / (2 * dif_spread * poly_value)
            )

            estimator = (
                poly_value**2
                - 2.0 * z_frame[center_index] * poly_value
                + 2.0 * var * diff_term
            )

            if estimator < best_estimator:
                best_estimator = estimator
                best_poly_val = poly_value
                best_diff_val = coefs[0]
                best_window_length = window_length

        imp_smooth[n] = best_poly_val
        imp_deriv_interp[n_data] = best_diff_val if best_diff_val > 0 else 0.0

        n += 1
        n_data += 1

    time_start = log_time_interp[0] - (pad_number_pre) * log_time_delta
    time_stop = log_time_interp[-1] + (pad_number_after) * log_time_delta

    prologue = np.linspace(
        time_start,
        log_time_interp[0],
        pad_number_pre + 1,
    )[:-1]

    epilogue = np.linspace(
        log_time_interp[-1] + log_time_delta,
        time_stop,
        pad_number_after,
    )

    log_time_pad = np.concatenate((prologue, log_time_interp, epilogue))

    imp_smooth_full = np.interp(log_time, log_time_interp, imp_smooth)

    return (
        imp_smooth,
        imp_deriv_interp,
        log_time_interp,
        imp_smooth_full,
        log_time_pad,
        log_time_delta,
    )


@njit(cache=True)
def _bayesian_ratio(observed, prediction, ratio):
    for i in range(len(observed)):
        if observed[i] == 0.0:
            ratio[i] = 0.0
            continue
        predicted = prediction[i]
        if not np.isfinite(predicted) or predicted <= 0.0:
            raise FloatingPointError(
                "Bayesian deconvolution requires a finite positive prediction "
                "for a positive observation."
            )
        ratio[i] = observed[i] / predicted
        if not np.isfinite(ratio[i]):
            raise FloatingPointError("Bayesian deconvolution ratio overflowed.")


@njit(cache=True)
def _bayesian_update(estimate, correction):
    for i in range(len(estimate)):
        if estimate[i] > 0.0:
            updated = estimate[i] * correction[i]
            if not np.isfinite(updated) or updated < 0.0:
                raise FloatingPointError("Bayesian deconvolution produced an invalid spectrum.")
            estimate[i] = updated


@njit(cache=True)
def bayesian_deconvolution(
    re_mat=np.array([[]]), imp_deriv_interp=np.array([]), n=float(1.0)
):
    """Run the Bayesian update using a dense response matrix."""
    estimate = imp_deriv_interp.copy()
    ratio = np.empty_like(estimate)
    for _ in range(n):
        prediction = np.dot(re_mat, estimate.reshape(-1, 1)).reshape(-1)
        _bayesian_ratio(imp_deriv_interp, prediction, ratio)
        correction = np.dot(ratio.reshape(1, -1), re_mat).reshape(-1)
        _bayesian_update(estimate, correction)
    return estimate


@njit(cache=True)
def _bayesian_weights(offsets):
    return np.exp(offsets - np.exp(offsets))


@njit(cache=True)
def _bayesian_normalization(domain):
    normalization = np.sum(_bayesian_weights(domain))
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise FloatingPointError("Bayesian response normalization must be finite and positive.")
    return normalization


@njit(cache=True)
def response_matrix(domain=np.array([]), x_len=float(1.0)):
    """Build the normalized response matrix for the given log-time domain."""

    response = np.zeros((x_len, x_len))

    norm = _bayesian_normalization(domain)

    for it_line in range(x_len):
        for it_row in range(x_len):
            response[it_line, it_row] = domain[it_line] - domain[it_row]
    response = _bayesian_weights(response)

    response /= norm

    return response


def _uniform_log_step(domain):
    """Return spacing for a log grid uniform to floating-point roundoff."""
    if domain.size == 1:
        return 0.0
    start, stop = domain[0], domain[-1]
    tolerance = 16 * np.finfo(domain.dtype).eps * max(abs(start), abs(stop))
    if np.all(np.diff(domain) > 0) and np.all(
        np.abs(domain - np.linspace(start, stop, domain.size)) <= tolerance
    ):
        return (stop - start) / (domain.size - 1)
    return None


@njit(cache=True)
def _repair_bayesian_projection(projected, active, vector, row_weights, cutoff, support):
    """Recompute uncertain entries as direct sums of nonnegative terms."""
    offset = len(vector) - 1
    first_lag, last_lag = support
    for i in range(len(vector)):
        if active[i] and (not np.isfinite(projected[i]) or projected[i] <= cutoff):
            start = max(0, i + first_lag)
            stop = min(len(vector), i + last_lag + 1)
            first_weight = offset + start - i
            projected[i] = np.dot(
                row_weights[first_weight:first_weight + stop - start], vector[start:stop]
            )


def _bayesian_fft(domain, observed, steps, spacing):
    """Apply the response and its transpose using one Toeplitz embedding."""
    size = domain.size
    offset = size - 1
    lags = np.arange(-offset, size) * spacing
    kernel = _bayesian_weights(lags) / _bayesian_normalization(domain)
    if not np.all(np.isfinite(kernel)):
        raise FloatingPointError("Bayesian response kernel must be finite.")

    # The first column starts the embedding and the reversed first row ends
    # it. Cropping the first size outputs gives the finite Toeplitz product.
    fft_size = next_fast_len(2 * size - 1, real=True)
    embedding = np.zeros(fft_size)
    embedding[:size] = kernel[offset:]
    embedding[fft_size - offset:] = kernel[:offset]
    kernel_fft = rfft(embedding)
    adjoint_fft = kernel_fft.conj()

    nonzero = np.flatnonzero(kernel)
    adjoint_support = (nonzero[0] - offset, nonzero[-1] - offset)
    forward_support = (-adjoint_support[1], -adjoint_support[0])
    forward_rows = kernel[::-1].copy()

    # Scale the roundoff check by the kernel's absolute sum and the largest
    # input value. It selects direct recomputations and never floors a ratio.
    roundoff_scale = 16 * np.finfo(float).eps * np.log2(fft_size) * kernel.sum()
    estimate = observed.copy()
    observed_positive = observed > 0.0
    ratio = np.empty_like(observed)
    for _ in range(steps):
        prediction = irfft(kernel_fft * rfft(estimate, fft_size), fft_size)[:size]
        _repair_bayesian_projection(
            prediction, observed_positive, estimate, forward_rows,
            roundoff_scale * estimate.max(), forward_support,
        )
        _bayesian_ratio(observed, prediction, ratio)
        correction = irfft(adjoint_fft * rfft(ratio, fft_size), fft_size)[:size]
        _repair_bayesian_projection(
            correction, estimate > 0.0, ratio, kernel,
            roundoff_scale * ratio.max(), adjoint_support,
        )
        _bayesian_update(estimate, correction)
    return estimate


def solve_bayesian(domain, observed, steps, solver="auto"):
    """Select the dense or FFT backend for the Bayesian update."""
    if solver not in ("auto", "dense", "fft"):
        raise ValueError("bay_solver must be 'auto', 'dense', or 'fft'.")
    domain = np.asarray(domain, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if domain.ndim != 1 or domain.size == 0 or observed.shape != domain.shape:
        raise ValueError("Bayesian deconvolution needs equal-length log-time and derivative vectors.")
    if not np.all(np.isfinite(domain)) or not np.all(np.isfinite(observed)):
        raise ValueError("Bayesian deconvolution needs finite log-time and derivative values.")
    if np.any(observed < 0.0):
        raise ValueError("Bayesian deconvolution needs a nonnegative derivative.")

    if solver == "fft" or (solver == "auto" and domain.size >= _BAYESIAN_FFT_MIN_SIZE):
        spacing = _uniform_log_step(domain)
        if spacing is not None:
            logger.debug("Using the FFT Bayesian solver for %d bins", domain.size)
            return _bayesian_fft(domain, observed, steps, spacing)
        if solver == "fft":
            raise ValueError("The FFT Bayesian solver requires an increasing uniform log-time grid.")

    logger.debug("Using the dense Bayesian solver for %d bins", domain.size)
    return bayesian_deconvolution(response_matrix(domain, domain.size), observed, steps)


@njit(cache=True)
def lanczos_inner(cap_fost=np.array([]), res_fost=np.array([])):
    """Extract Cauer elements from the diagonal Foster system with Lanczos."""
    c_diag = cap_fost
    k_diag = 1.0 / res_fost
    # Repeated poles share a Krylov dimension.
    order = len(np.unique(cap_fost * res_fost))

    g = np.ones_like(c_diag)
    r = g / c_diag

    beta = np.sqrt(np.dot(r.T, g))
    v = np.zeros_like(r)

    res = []
    cap = []

    u = r / beta
    alpha = -np.dot(u.T, k_diag * u)
    r = (-(k_diag + alpha * c_diag) * u - beta * c_diag * v) / c_diag
    beta_next = np.sqrt(np.dot(r.T, c_diag * r))
    v = u

    cap.append(1 / (beta**2))
    res.append(-1 / (alpha * cap[0]))

    cap_prev = cap[0]
    res_prev = res[0]

    cap_sum = 0.0

    while len(res) < order and cap_sum < 1e4:
        # Both the residual norm and the diagonal coefficient are rates.
        if beta_next <= np.finfo(np.float64).eps * abs(alpha):
            break
        u = r / beta_next
        alpha = -np.dot(u.T, k_diag * u)
        r = (-(k_diag + alpha * c_diag) * u - beta_next * c_diag * v) / c_diag
        beta_prev = beta_next
        beta_next = np.sqrt(np.dot(r.T, c_diag * r))

        v = u

        cap_next = 1.0 / (beta_prev**2.0 * res_prev**2.0 * cap_prev)
        res_next = -1.0 / (alpha * cap_next + 1.0 / res_prev)

        if res_next <= 0.0 or cap_next <= 0.0:
            break

        cap.append(cap_next)
        res.append(res_next)

        cap_sum += cap_next

        cap_prev = cap_next
        res_prev = res_next

    return res, cap

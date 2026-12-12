"""Core numerical routines for transient analysis."""

import logging
import os

import numpy as np
from numba import njit
from scipy.fft import irfft, next_fast_len, rfft

_solve_fftw = None
if os.environ.get("PYRTH_FFTW") != "0":
    try:
        from ._bayesian_fftw import solve as _solve_fftw
    except ImportError:
        pass

logger = logging.getLogger("PyRthLogger")

# Dense BLAS can beat SciPy FFT on small grids. The compiled loop crosses over earlier.
_BAYESIAN_FFT_MIN_SIZE = 1536
_BAYESIAN_FFTW_MIN_SIZE = 240
_BAYESIAN_FFTW_MAX_SPAN = 80.0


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
def _lowess_center_index(log_time, query):
    """Choose the right native center, allowing for an isolated one-ULP knot tie."""
    right = np.searchsorted(log_time, query)
    if 0 < right < log_time.size:
        left_knot = log_time[right - 1]
        right_knot = log_time[right]
        if (
            query == np.nextafter(left_knot, np.inf)
            and query < np.nextafter(right_knot, -np.inf)
        ):
            right -= 1
    # Anchor the earliest fits at the fourth sample, within the available trace.
    return min(log_time.size - 1, max(right, 3))


@njit(cache=True)
def derivative(
    impedance,
    log_time,
    log_time_size,
    minimum_support,
    expected_var,
    pad_factor_pre,
    pad_factor_after,
):
    """Fit local lines and their log-time slopes on a validated increasing trace."""
    sample_count = len(log_time)
    if sample_count < 4 or len(impedance) != sample_count:
        raise ValueError("LOWESS requires at least four matched observations.")
    if log_time_size < 1:
        raise ValueError("log_time_size must be positive for LOWESS.")
    if (
        not np.isfinite(pad_factor_pre) or pad_factor_pre < 0
        or not np.isfinite(pad_factor_after) or pad_factor_after < 0
    ):
        raise ValueError("LOWESS padding factors must be finite and nonnegative.")
    if not np.isfinite(expected_var):
        raise ValueError("expected_var must be finite for LOWESS.")

    # Use the tuned half-width search in natural-log time units.
    window_increment = 0.1
    minimum_window_length = 0.35
    maximum_window_length = 3.0
    minimum_support = min(sample_count, max(4, minimum_support))
    noise_variance = expected_var**2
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

    pad_number_pre = int(log_time_size * pad_factor_pre)
    pad_number_after = int(log_time_size * pad_factor_after)
    padded_size = log_time_size + pad_number_pre + pad_number_after
    if (
        pad_number_pre < 0 or pad_number_after < 0
        or padded_size < max(log_time_size, pad_number_pre, pad_number_after)
    ):
        raise ValueError("The padded LOWESS grid exceeds the supported size.")

    global_weight = np.append(
        (log_time[1:] - log_time[:-1]),
        (log_time[-1] - log_time[-2]),
    )

    imp_smooth = np.zeros(log_time_size)
    imp_deriv_interp = np.zeros(padded_size)

    for grid_index, t_val in enumerate(log_time_interp):
        index = _lowess_center_index(log_time, t_val)
        center_time = log_time[index]
        best_poly_val = 1e200
        best_diff_val = 1e200
        best_estimator = 1e200
        last_window_length = best_window_length

        if last_window_length is None:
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
        elif last_window_length >= maximum_window_length:
            bw_steps = upper_window
        elif last_window_length <= minimum_window_length:
            bw_steps = lower_window
        else:
            bw_steps = full_window

        for bw in bw_steps:
            window_length = last_window_length + bw
            window_length = max(
                min(window_length, maximum_window_length), minimum_window_length
            )

            up_bound = np.searchsorted(log_time, t_val + window_length) + 1
            low_bound = np.searchsorted(log_time, t_val - window_length)

            while up_bound - low_bound < minimum_support:
                up_bound += 1
                low_bound -= 1
            while low_bound < 0:
                up_bound += 1
                low_bound += 1
            while up_bound > sample_count:
                up_bound -= 1
                low_bound -= 1
            # Keep the center inside the frame even when its index is
            # beyond the search interval or a short trace caps support.
            low_bound = max(0, min(low_bound, index))
            up_bound = min(sample_count, max(up_bound, index + 1))

            t_frame = log_time[low_bound:up_bound]
            z_frame = impedance[low_bound:up_bound]

            center_index = index - low_bound
            max_dist_cd1 = center_time - t_frame[0]
            max_dist_cd2 = t_frame[-1] - center_time
            max_dist = max_dist_cd1 if max_dist_cd1 > max_dist_cd2 else max_dist_cd2
            frame_weight = (1 - np.abs((t_frame - center_time) / max_dist) ** 3) ** 3
            spacing_weight = global_weight[low_bound:up_bound]
            weight = frame_weight * spacing_weight

            slope, intercept = polyfit(t_frame, z_frame, weight)
            poly_value = slope * t_val + intercept

            # The local line is linear in y. Its prediction sensitivity
            # is the appropriate Stein correction even at a zero level.
            total = np.sum(weight)
            mean_time = np.dot(weight, t_frame) / total
            centered_time = t_frame - mean_time
            moment = np.sum(weight * centered_time**2)
            diff_term = abs(weight[center_index] * (
                1 / total + (t_val - mean_time) * centered_time[center_index] / moment
            ))

            estimator = (
                poly_value**2
                - 2.0 * z_frame[center_index] * poly_value
                + 2.0 * noise_variance * diff_term
            )
            if estimator < best_estimator:
                best_estimator = estimator
                best_poly_val = poly_value
                best_diff_val = slope
                best_window_length = window_length

        imp_smooth[grid_index] = best_poly_val
        imp_deriv_interp[pad_number_pre + grid_index] = best_diff_val if best_diff_val > 0 else 0.0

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

    fft_size = next_fast_len(2 * size - 1, real=True)
    nonzero = np.flatnonzero(kernel)
    adjoint_support = (nonzero[0] - offset, nonzero[-1] - offset)
    forward_rows = kernel[::-1].copy()

    # Scale the roundoff check by the kernel's absolute sum and the largest
    # input value. It selects direct recomputations and never floors a ratio.
    roundoff_scale = 16 * np.finfo(float).eps * np.log2(fft_size) * kernel.sum()
    iterations = range(steps)
    estimate = observed.copy()
    if (
        _solve_fftw is not None
        and 0 < iterations.stop <= np.iinfo(np.int64).max
        and fft_size <= np.iinfo(np.intc).max
        and _solve_fftw(
            size, fft_size, iterations.stop, kernel, forward_rows, roundoff_scale,
            *adjoint_support, np.require(observed, requirements=["A", "C"]), estimate,
        )
    ):
        return estimate

    # The first column starts the embedding and the reversed first row ends
    # it. Cropping the first size outputs gives the finite Toeplitz product.
    embedding = np.zeros(fft_size)
    embedding[:size] = kernel[offset:]
    embedding[fft_size - offset:] = kernel[:offset]
    kernel_fft = rfft(embedding)
    adjoint_fft = kernel_fft.conj()

    forward_support = (-adjoint_support[1], -adjoint_support[0])
    observed_positive = observed > 0.0
    ratio = np.empty_like(observed)
    for _ in iterations:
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

    use_fft = solver == "fft"
    if solver == "auto":
        # On very wide grids direct roundoff repairs can dominate FFTW runtime.
        use_fft = domain.size >= _BAYESIAN_FFT_MIN_SIZE or (
            _solve_fftw is not None
            and domain.size >= _BAYESIAN_FFTW_MIN_SIZE
            and domain[-1] <= domain[0] + _BAYESIAN_FFTW_MAX_SPAN
            and isinstance(steps, (int, np.integer))
            and steps > 0
        )
    if use_fft:
        spacing = _uniform_log_step(domain)
        if spacing is not None:
            logger.debug("Using the FFT Bayesian solver for %d bins", domain.size)
            return _bayesian_fft(domain, observed, steps, spacing)
        if solver == "fft":
            raise ValueError("The FFT Bayesian solver requires an increasing uniform log-time grid.")

    logger.debug("Using the dense Bayesian solver for %d bins", domain.size)
    return bayesian_deconvolution(response_matrix(domain, domain.size), observed, steps)


@njit(cache=True)
def _append_lanczos_pole(edges, order, root_rate, cosine, sine):
    """Reduce the current chain plus one Foster pole by plane rotations."""
    # The old chain and the new pole start uncoupled. The source excites
    # their first nodes in the proportions (cosine, sine). At each node
    # the outgoing couplings form the block [[old_edge, old_to_spare],
    # [0, pole_to_spare]]. Rotate its rows to the source direction and its
    # orthogonal complement. The first row's norm is the new chain edge,
    # and the second row supplies the spare couplings for the next node.
    old_to_spare = 0.0
    pole_to_spare = root_rate
    for k in range(2 * order):
        old_edge = edges[k] if k < 2 * order - 1 else 0.0
        along_chain = cosine * old_edge
        toward_spare = cosine * old_to_spare + sine * pole_to_spare
        edge = np.hypot(along_chain, toward_spare)
        if edge == 0.0:
            # The remaining subspace is disconnected from the source. A
            # passive finite RC ladder must end on a resistance (odd node).
            if k % 2 == 0:
                raise FloatingPointError("Lanczos encountered a zero conductance factor")
            return (k + 1) // 2

        edges[k] = edge
        old_to_spare, pole_to_spare = (
            -sine * old_edge, cosine * pole_to_spare - sine * old_to_spare
        )
        cosine, sine = along_chain / edge, toward_spare / edge

    edges[2 * order] = abs(pole_to_spare)
    return order + 1


@njit(cache=True)
def lanczos_inner(cap_fost=np.array([]), res_fost=np.array([])):
    """Build the square-root Lanczos chain for a positive Foster network."""
    if len(cap_fost) == 0 or len(cap_fost) != len(res_fost):
        raise ValueError("Supply matching nonempty Foster resistance and capacitance arrays")
    resistances = np.asarray(res_fost, dtype=np.float64)
    tau = resistances * np.asarray(cap_fost, dtype=np.float64)
    if np.any(resistances <= 0) or np.any(tau <= 0) or not np.all(np.isfinite(tau)):
        raise ValueError("Foster branches must have finite positive resistances and time constants")

    # The symmetric square-root pencil has two nodes per Foster pole,
    # coupled by 1/sqrt(R*C), and source amplitude 1/sqrt(C) at its port.
    # Orthogonal rotations keep it bidiagonal as each distinct pole is added.
    # Add slow poles first so progressively stronger source amplitudes
    # do not accumulate as tiny updates to a large source norm.
    indices = np.argsort(tau)[::-1]
    edges = np.empty(2 * len(tau) - 1)
    source_norm = 0.0
    order = 0
    distinct_poles = 0
    i = 0
    while i < len(indices):
        pole = tau[indices[i]]
        resistance = resistances[indices[i]]
        i += 1
        while i < len(indices) and tau[indices[i]] == pole:
            resistance += resistances[indices[i]]
            i += 1
        distinct_poles += 1
        root_rate = 1.0 / np.sqrt(pole)
        amplitude = np.sqrt(resistance) * root_rate
        norm = np.hypot(source_norm, amplitude)
        if order == 0:
            edges[0] = root_rate
            order = 1
        else:
            order = _append_lanczos_pole(
                edges, order, root_rate, source_norm / norm, amplitude / norm
            )
        source_norm = norm

    # The bidiagonal entries are 1/sqrt(C_i*R_i) on the diagonal
    # and 1/sqrt(R_i*C_{i+1}) immediately below it.
    root_cap = 1.0 / source_norm
    total_capacitance = 0.0
    res = []
    cap = []
    for i in range(order):
        if root_cap == 0.0 or edges[2 * i] == 0.0:
            break
        root_res = (1.0 / root_cap) / edges[2 * i]
        resistance, capacitance = root_res * root_res, root_cap * root_cap
        if not (0.0 < resistance < np.inf and 0.0 < capacitance < np.inf):
            break
        total_capacitance += capacitance
        if not np.isfinite(total_capacitance):
            break
        res.append(resistance)
        cap.append(capacitance)
        if i + 1 < order:
            root_cap = (1.0 / root_res) / edges[2 * i + 1]

    if len(res) < distinct_poles:
        # Include accumulated rotation and reconstruction roundoff in the
        # DC check, which also covers summation of the ladder resistances.
        dc = np.sum(resistances)
        dc_rtol = 8 * len(tau) * np.finfo(np.float64).eps
        if not np.isfinite(dc) or abs(sum(res) - dc) > dc_rtol * dc:
            raise FloatingPointError("Lanczos ladder lost representable DC resistance")
    return res, cap


def _talbot_contour(order=16):
    """Fixed Talbot nodes and step-response weights (Abate & Whitt, eq. 42)."""
    theta = np.arange(1, order) * (np.pi / order)
    cot = 1.0 / np.tan(theta)
    nodes = (0.4 * order) * np.r_[1, theta * (cot + 1j)]
    slope = np.r_[0.5, 1 + 1j * (theta * (1 + cot**2) - cot)]
    return nodes, 0.4 * np.exp(nodes) * slope / nodes


_STEP_CONTOUR = _talbot_contour()


@njit(cache=True)
def _invert_rc_line(log_time, resistance, capacity, nodes, weights, with_jacobian):
    """Invert Z(s)/s and Z(s) for a unit step into cascaded uniform lines."""
    layers = len(resistance)
    response = np.zeros(len(log_time))
    log_derivative = np.zeros(len(log_time))
    jacobian = np.zeros((len(log_time), 2 * layers if with_jacobian else 0))
    d_load = np.empty(layers, np.complex128)
    d_log_r = np.empty(layers, np.complex128)
    d_log_c = np.empty(layers, np.complex128)
    for i in range(len(log_time)):
        inv_time = np.exp(-log_time[i])
        for node, weight in zip(nodes, weights):
            load = 0j  # isothermal termination
            for j in range(layers - 1, -1, -1):
                gamma = np.sqrt(node * inv_time * resistance[j] * capacity[j])
                z0 = resistance[j] / gamma
                u = load / z0
                h = 1.0 + 0j if gamma.real > 20 else np.tanh(gamma)
                den = 1 + h * u
                z = z0 * ((u + h) / den)
                if with_jacobian:
                    # Chain rule through z0 and gamma, then through the load.
                    d_load[j] = (1 - h * h) / (den * den)
                    by_z0 = z - load * d_load[j]
                    by_gamma = z0 * gamma * (1 - u * u) * d_load[j]
                    d_log_r[j] = 0.5 * (by_z0 + by_gamma)
                    d_log_c[j] = 0.5 * (by_gamma - by_z0)
                load = z
            response[i] += (weight * load).real
            log_derivative[i] += (weight * node * load).real
            if with_jacobian:
                upstream = weight
                for j in range(layers):
                    jacobian[i, j] += (upstream * d_log_r[j]).real
                    jacobian[i, layers + j] += (upstream * d_log_c[j]).real
                    upstream *= d_load[j]
    return response, log_derivative, jacobian


def rc_line_response(log_time, resistance, capacity, *, jacobian=False):
    """Return step impedance, dZ/d(ln t), and optional log-section sensitivities."""
    resistance = np.asarray(resistance, dtype=float)
    capacity = np.asarray(capacity, dtype=float)
    log_time = np.asarray(log_time, dtype=float)
    if (
        resistance.ndim != 1
        or resistance.size == 0
        or resistance.shape != capacity.shape
        or np.any(resistance <= 0)
        or np.any(capacity <= 0)
        or not np.all(np.isfinite(resistance))
        or not np.all(np.isfinite(capacity))
    ):
        raise ValueError(
            "Expected one positive, finite resistance and capacity per section."
        )
    if log_time.ndim != 1 or not np.all(np.isfinite(log_time)):
        raise ValueError("Expected a finite log-time vector.")
    nodes, weights = _STEP_CONTOUR
    return _invert_rc_line(log_time, resistance, capacity, nodes, weights, jacobian)

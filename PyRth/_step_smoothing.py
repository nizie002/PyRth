"""Coherent log-time smoothers for use before spectral inversion."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator, PPoly, make_smoothing_spline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import lfilter
from scipy.special import softmax

from ._derivative import Array, Float64Array
from ._step_fit import check_trace

type Smoother = Callable[[Array], tuple[Float64Array, Float64Array]]



@dataclass(frozen=True)
class _IntegratedStep:
    x_min: float
    x_max: float
    integral: PPoly | BSpline
    slope: PPoly | BSpline
    offset: float
    weights: Array | None = None
    reconcile: BSpline | None = None

    def __call__(self, query: Array) -> tuple[Float64Array, Float64Array]:
        native = np.clip(query, self.x_min, self.x_max)
        integrated, derivative = self.integral(native), self.slope(native)
        if self.weights is not None:
            integrated, derivative = integrated @ self.weights, derivative @ self.weights
        if self.reconcile is not None:
            integrated = integrated + self.reconcile(native)
            derivative = derivative + self.reconcile.derivative()(native)
        return integrated + self.offset + (query - native) * derivative, derivative


@dataclass(frozen=True)
class _EndpointStep:
    predictor: Smoother
    pieces: tuple[PPoly, PPoly]
    joins: tuple[float, float]
    ends: tuple[float, float]

    def __call__(self, query: Array) -> tuple[Float64Array, Float64Array]:
        value, slope = self.predictor(query)
        low, high = self.joins
        for pulse, join, mask, left, right in zip(
            self.pieces, self.joins, (query < low, query > high),
            (self.ends[0], high), (low, self.ends[1]), strict=True,
        ):
            if mask.any():
                at = np.clip(query[mask], left, right)
                increment = pulse(at)
                primitive = pulse.antiderivative()
                value[mask] += primitive(at) - primitive(join) + (query[mask] - at) * increment
                slope[mask] += increment
        return value, slope


RADII = np.geomspace(.20, 4.0, 9)


def noise_scale(x, y):
    """MAD of standardized leave-center-out cubic prediction errors."""
    five = np.lib.stride_tricks.sliding_window_view(x, 5)
    neighbors = five[:, [0, 1, 3, 4]]
    delta = neighbors - five[:, 2, None]
    # The geometry is exact and the normalization is the IID residual gain.
    weights = np.ones_like(delta)
    for j in range(4):
        for k in range(4):
            if k != j:
                weights[:, j] *= -delta[:, k] / (delta[:, j] - delta[:, k])
    observation = np.lib.stride_tricks.sliding_window_view(y, 5)
    residual = (observation[:, 2] -
                np.sum(weights * observation[:, [0, 1, 3, 4]], axis=1))
    gain = np.sqrt(1 + np.sum(weights ** 2, axis=1))
    stable = gain < 4
    normalized = residual[stable] / gain[stable]
    if len(normalized) < 6:
        normalized = residual / gain
    mad = np.median(np.abs(normalized - np.median(normalized))) / .67448975
    return max(float(mad), 1e-8 * np.ptp(y), 1e-12)


def geometry(x):
    spacing = np.diff(x)
    neighbors = np.maximum(np.r_[spacing[1], spacing[:-1]],
                           np.r_[spacing[1:], spacing[-2]])
    edges = np.flatnonzero(spacing > np.maximum(.60, 4.5 * neighbors))
    q = np.unique(np.r_[np.linspace(x[0], x[-1], 101), x[edges], x[edges + 1]])
    for index in edges:
        q = q[(q <= x[index]) | (q >= x[index + 1])]
    return q, edges


def local_rows(distance, radius, degree, heads=2):
    """Return coefficient rows in standardized coordinates and a validity mask."""
    u = distance / radius[:, None]
    s = np.clip(u, -1, 1)
    weights = (1 - abs(s) ** 3) ** 3
    basis = np.stack([s ** order for order in range(degree + 1)], axis=2)
    weighted = basis * weights[:, :, None]
    gram = basis.transpose(0, 2, 1) @ weighted
    eigenvalue = np.linalg.eigvalsh(gram)
    reliable = eigenvalue[:, 0] > np.maximum(1e-12, 1e-9 * eigenvalue[:, -1])
    safe = np.where(reliable[:, None, None], gram, np.eye(degree + 1))
    directions = np.linalg.solve(safe, np.broadcast_to(np.eye(degree + 1)[:, :heads],
                                                      (len(radius), degree + 1, heads)))
    rows = (weighted @ directions).transpose(0, 2, 1)
    kish = weights.sum(axis=1) ** 2 / np.maximum((weights ** 2).sum(axis=1), 1e-30)
    reliable &= kish >= degree + .75
    reliable &= np.linalg.norm(rows[:, 0, :], axis=1) < 2.5
    reliable &= np.linalg.norm(rows[:, 1, :], axis=1) < 12
    return rows, reliable


def bank_of_rows(distance):
    nearest = np.partition(abs(distance), (4, 6), axis=1)
    bank, masks = [], []
    for degree, index in ((2, 4), (3, 6)):
        floor = np.maximum(.025, 1.65 * nearest[:, index])
        for h in RADII:
            radius = np.maximum(h, floor)
            rows, valid = local_rows(distance, radius, degree)
            rows[:, 1, :] /= radius[:, None]
            bank.append(rows)
            masks.append(valid)
    possible = np.stack(masks, axis=1)
    rows = np.stack(bank, axis=1)
    unsupported = ~possible.any(axis=1)
    if np.any(unsupported):
        dist = distance[unsupported]
        radius = np.maximum(1.0, 2 * abs(dist).max(axis=1))
        fallback, ok = local_rows(dist, radius, 1)
        if not ok.all():
            raise ValueError("insufficient support for a local line")
        fallback[:, 1, :] /= radius[:, None]
        rows[unsupported, 0] = fallback
        possible[unsupported, 0] = True
    return rows, possible


def target_rows(x, q):
    left = np.searchsorted(x, q, side="right").clip(1, len(x) - 1) - 1
    fraction = (q - x[left]) / (x[left + 1] - x[left])
    rows = np.zeros((len(q), len(x)))
    i = np.arange(len(q))
    rows[i, left] = 1 - fraction
    rows[i, left + 1] = fraction
    return rows


def contrast_blocks(x, y, block_size=9):
    """Cubic-annihilating orthonormal contrasts on short disjoint chunks."""
    full = len(x) // block_size * block_size
    times = x[:full].reshape(-1, block_size)
    values = y[:full].reshape(-1, block_size)
    valid = times[:, -1] - times[:, 0] <= 1.72
    times, values = times[valid], values[valid]
    if not len(times):
        contrasts = np.empty((0, block_size - 4, block_size))
        return times, contrasts, contrasts[..., 0]
    unit = (times - times[:, :1]) / (times[:, -1:] - times[:, :1])
    polynomial = np.stack([unit ** k for k in range(4)], axis=-1)
    orthogonal, _ = np.linalg.qr(polynomial, mode="complete")
    contrasts = orthogonal[:, :, 4:].transpose(0, 2, 1)
    values -= values[:, :1]
    return times, contrasts, np.einsum("bdi,bi->bd", contrasts, values)


def relative_time(x, first, last):
    return 2 * (x - first) / (last - first) - 1


def covariance_shapes(x, times):
    """Candidate OU kernels in readout order or native log-time distance."""
    size = times.shape[1]
    rank_distance = abs(np.subtract.outer(np.arange(size), np.arange(size)))
    shape = [(0.0, False, np.eye(size))]
    log_distance = abs(times[:, :, None] - times[:, None, :])
    cadence = np.median(np.diff(x))
    irregular = np.std(np.diff(times, axis=1)) > .2 * cadence
    for correlation in (.35, .60, .76, .86, .92):
        shape.append((correlation, False, correlation ** rank_distance))
        if irregular:
            shape.append((correlation, True, correlation ** (log_distance / cadence)))
    return shape


def fit_noise(x, y):
    """Select a shrunk OU/heteroskedastic model by robust projected likelihood."""
    sigma_iid = noise_scale(x, y)
    cadence = np.median(np.diff(x))
    size = int(np.clip(1.43 / cadence, 9, 44))
    times, projection, contrasts = contrast_blocks(x, y, size)
    if len(times) < 4 and size != 9:
        times, projection, contrasts = contrast_blocks(x, y)
    if len(times) < 4:
        return np.full_like(x, sigma_iid), 0.0, False
    df = projection.shape[1]
    position = relative_time(times, x[0], x[-1])
    best_score = np.inf
    best = None
    for rho, use_time, kernel in covariance_shapes(x, times):
        for log_sd_slope in (0.0, -.45, .45, -.90, .90, -1.35, 1.35):
            local = projection * np.exp(log_sd_slope * position[:, None, :])
            covariance = (local @ kernel) @ local.transpose(0, 2, 1)
            lower = np.linalg.cholesky(covariance)
            whitened = np.linalg.solve(lower, contrasts[..., None])[..., 0]
            radii = np.sum(whitened ** 2, axis=1)
            # Profile scale robustly using the median of Chi-squared(df).
            median_chi = df * (1 - 2 / (9 * df)) ** 3
            scale2 = max(np.median(radii) / median_chi, (sigma_iid / 5) ** 2)
            # The logarithmic tail limits thermal curvature and outlier leverage.
            score = (
                df * np.log(scale2)
                + np.mean(2 * np.log(np.diagonal(lower, axis1=-2, axis2=-1)).sum(axis=1))
                + (df + 7.0) * np.mean(np.log1p(radii / (7.0 * scale2)))
                + ((1.05 + rho ** 2) * (rho > 0) + 1.45 * (log_sd_slope != 0)
                   + .35 * use_time) * np.log(len(times)) / len(times)
            )
            if score < best_score:
                best_score = score
                best = (np.sqrt(scale2), log_sd_slope, rho, use_time)
    scale, slope, rho, use_time = best
    # Retain exactly the historical scale when the projected model selects IID.
    if rho == 0.0 and slope == 0.0:
        scale = sigma_iid
    amplitude = scale * np.exp(slope * relative_time(x, x[0], x[-1]))
    return amplitude, rho, use_time


def apply_ou(rows, amplitude, rho, steps):
    """Apply D K D to row vectors using the two-sided OU recursion."""
    weighted = rows * amplitude
    if rho == 0.0:
        return weighted * amplitude
    if steps is None:
        forward = lfilter([1.0], [1.0, -rho], weighted, axis=-1)
        backward = lfilter([1.0], [1.0, -rho], weighted[..., ::-1], axis=-1)
        return (forward + backward[..., ::-1] - weighted) * amplitude
    left, right = weighted.copy(), weighted.copy()
    for i, step in enumerate(steps, 1):
        left[..., i] += step * left[..., i - 1]
    for i in range(len(steps) - 1, -1, -1):
        right[..., i] += steps[i] * right[..., i + 1]
    return (left + right - weighted) * amplitude


def projected_risk(y, x, q, distance, rows, apply_covariance):
    """Risk of a local level/slope row against a fixed observation contrast."""
    level = target_rows(x, q)
    nearest = np.partition(abs(distance), 8, axis=1)[:, 8]
    radius = np.maximum(1.10, 1.85 * nearest)
    pilot, valid = local_rows(distance, radius, 4)
    derivative = pilot[:, 1] / radius[:, None]
    target = np.stack([level, derivative], axis=1)
    target_cov = apply_covariance(target)
    target_var = np.sum(target * target_cov, axis=-1)
    row_var = np.sum(rows * apply_covariance(rows), axis=-1)
    cross_cov = np.einsum("qbln,qln->qbl", rows, target_cov)
    difference_var = row_var + target_var[:, None] - 2 * cross_cov
    bias = ((rows @ y) - (target @ y)[:, None]) ** 2 - difference_var
    bias[:, :, 1] *= valid[:, None]
    return bias, row_var

def weak_boundary_slopes(q, g, z, x, edges):
    """Use a weak, continuous bridge where a native gap prevents localization."""
    g = g.copy()
    for index in edges:
        i = np.searchsorted(q, x[index])
        width = q[i + 1] - q[i]
        diff = z[i + 1] - z[i]
        secant = diff / width
        g[i:i + 2] = np.sign(secant) * np.clip(
            np.sign(secant) * g[i:i + 2], 0, 2.5 * abs(secant)
        )
        if index == 0:
            # One reading on the early side. Default to its slope under
            # constant rate in native time, then bridge in log time.
            g[i] = diff / np.expm1(width)
    return g


def integrated_curve(q, g, z, x, y, edges):
    g = weak_boundary_slopes(q, g, z, x, edges)
    slope = PchipInterpolator(q, g)
    if len(edges):
        slope_coefs = slope.c.copy()
        for index in edges:
            i = np.searchsorted(q, x[index])
            interval = q[i + 1] - q[i]
            secant = (z[i + 1] - z[i]) / interval
            # A quadratic pulse can match both edges and give the same integral
            # as the local step chord. This preserves first-order continuity.
            slope_sum = g[i] + g[i + 1]
            slope_coefs[:, i] = (
                0.0,
                3 * (slope_sum - 2 * secant) / interval ** 2,
                (6 * secant - 4 * g[i] - 2 * g[i + 1]) / interval,
                g[i],
            )
        slope = PPoly(slope_coefs, q)
    step = slope.antiderivative()
    residual = y - step(x)
    offset = np.mean(residual)
    strength = .85 ** 4 / np.median(np.diff(x))
    reconcile = make_smoothing_spline(x, residual - offset, lam=strength)
    return _IntegratedStep(q[0], q[-1], step, slope, float(offset), reconcile=reconcile)



def correct_edges(predictor, log_grid, correction, width):
    lo, hi = log_grid[0], log_grid[-1]
    width = min(width, (hi-lo)*.49)
    joins = lo+width, hi-width
    pieces = []
    for side, join in enumerate(joins):
        local_grid = (np.r_[log_grid[log_grid < join], join] if side == 0
                      else np.r_[join, log_grid[log_grid > join]])
        dist = local_grid-lo if side == 0 else hi-local_grid
        values = np.interp(local_grid, log_grid, correction) * (.5 * (1 + np.cos(np.pi * np.clip(dist / width, 0, 1))))
        pieces.append(PchipInterpolator(local_grid, values, extrapolate=False))
    return _EndpointStep(predictor, (pieces[0], pieces[1]), joins, (lo, hi))



def covariance_lowess(x: Array, y: Array, smooth_endpoints: bool = False) -> Smoother:
    """Select a coherent step and slope using locally estimated noise covariance."""
    check_trace(x, y, 9)
    median = np.median(y)
    centered = y - median
    amplitude, rho, use_time = fit_noise(x, centered)
    steps = rho ** (np.diff(x) / np.median(np.diff(x))) if use_time else None
    covariance = partial(apply_ou, amplitude=amplitude, rho=rho, steps=steps)
    q, edges = geometry(x)
    shape = (len(q), 2 * len(RADII), 2)
    bias, variance, fits = (np.empty(shape) for _ in range(3))
    possible = np.empty(shape[:2], dtype=bool)
    # Pool risk across the entire query grid. Construct the much larger
    # local coefficient banks in blocks so trace length does not multiply memory.
    block = max(1, 200_000 // len(x))
    for first in range(0, len(q), block):
        last = first + block
        query = q[first:last]
        distance = x[None, :] - query[:, None]
        rows, possible[first:last] = bank_of_rows(distance)
        bias[first:last], variance[first:last] = projected_risk(
            centered, x, query, distance, rows, covariance
        )
        fits[first:last] = rows @ centered
    score = np.maximum(gaussian_filter1d(bias, 1.8, axis=0, mode="nearest"), 0.0) + variance
    cost = score[:, :, 0] + .85 ** 2 * score[:, :, 1]
    cost[~possible] = np.inf
    minimum = np.min(cost, axis=1, keepdims=True)
    temperature = .42 * (minimum + .12 * np.interp(q, x, amplitude)[:, None] ** 2)
    weights = softmax((minimum - cost) / temperature, axis=1)
    z, g = np.sum(weights[:, :, None] * fits, axis=1).T
    z += median
    if len(edges) and edges[0] == 0:
        z[0] = y[0]
    if len(edges) and edges[-1] == len(x) - 2:
        z[-1] = y[-1]
    predictor = integrated_curve(q, g, z, x, y, edges)
    if smooth_endpoints:
        grid = np.linspace(x[0], x[-1], 401)
        _, slope = predictor(grid)
        bandwidth = min(.26, grid[-1] - grid[0])
        blurred = gaussian_filter1d(slope, bandwidth / (grid[1] - grid[0]), mode="reflect", truncate=3.0)
        return correct_edges(predictor, grid, blurred - slope, 1.15)
    return predictor


def monotone_spline(x: Array, y: Array) -> Smoother:
    """Integrate a nonnegative cubic B-spline fitted on the observed window."""
    check_trace(x, y, 3)
    degree = 3
    cells = int(np.clip(np.ceil((x[-1] - x[0]) / .45), 4, 56))
    edges = np.linspace(x[0], x[-1], cells + 1)
    knots = np.r_[np.repeat(edges[0], degree), edges, np.repeat(edges[-1], degree)]
    eye = np.eye(len(knots) - degree - 1)
    slope = BSpline(knots, eye, degree, extrapolate=False)
    integral = slope.antiderivative()
    origin = integral(x[0])
    step = integral(x) - origin
    center = step.mean(axis=0)
    penalty = .064 * np.diff(eye, 2, axis=0)
    level = y.mean()
    normalization = np.sqrt(len(x))
    amplitude, _ = nnls(np.vstack(((step - center) / normalization, penalty)),
                        np.r_[(y - level) / normalization, np.zeros(len(penalty))])
    intercept = float(level - (center + origin) @ amplitude)
    return _IntegratedStep(x[0], x[-1], integral, slope, intercept, weights=amplitude)

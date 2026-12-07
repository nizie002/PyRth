"""Optimisation utilities for refining PyRth structure functions.

The routines in this module take the Foster/Cauer ladders produced by the
standard NID pipeline and perform the piecewise-uniform fitting stage described
in the theory docs.  ``TransientOptimizer`` exposes helpers for both structure
simplification and impedance-domain optimisation so CLI workflows can drive the
process end-to-end.
"""

import cmath as cm
import functools
import logging
import math

import numpy as np
import scipy.optimize as opt

from scipy.interpolate import CubicSpline

from . import transient_engine as eng
from .transient_defaults import DEFAULT_EVAL
from .utils import transient_utils as utl
from .utils import optimizer_utils as optu

logger = logging.getLogger("PyRthLogger")


class _LineResidual:
    """Weighted step-response residual and analytic Jacobian on measurement times."""

    def __init__(self, log_time, impedance):
        self.log_time = np.asarray(log_time, dtype=float)
        self.impedance = np.asarray(impedance, dtype=float)
        if (
            self.log_time.ndim != 1
            or self.log_time.size < 2
            or self.log_time.shape != self.impedance.shape
            or not np.all(np.isfinite(self.log_time))
            or not np.all(np.isfinite(self.impedance))
        ):
            raise ValueError("Expected matching finite log-time and impedance vectors.")
        spacing = np.diff(self.log_time)
        span = self.log_time[-1] - self.log_time[0]
        if np.any(spacing < 0) or span <= 0 or self.impedance[-1] <= 0:
            raise ValueError(
                "Fit requires increasing times and positive terminal impedance."
            )
        self.scale = self.impedance[-1]
        self.weights = np.sqrt((np.r_[spacing, 0] + np.r_[0, spacing]) / (2 * span))
        # Interpolate the smooth prediction only. Every measurement retains
        # its trapezoidal weight, including on irregularly sampled traces.
        count = max(4, int(np.ceil(span / 0.08)) + 1)
        self.grid = (
            np.linspace(self.log_time[0], self.log_time[-1], count)
            if count < len(self.log_time)
            else self.log_time
        )
        self._previous = None
        self._residual = None
        self._jacobian = None

    def sections(self, x):
        n = len(x) // 2
        relative = np.exp(np.r_[x[1:n], 0.0])
        fractions = relative / relative.sum()
        return self.scale * np.exp(x[0]) * fractions, np.exp(x[n:]), fractions

    def evaluate(self, x):
        if self._previous is None or not np.array_equal(x, self._previous):
            resistance, capacity, fractions = self.sections(x)
            n = len(capacity)
            response, _, jac = eng.rc_line_response(
                self.grid, resistance, capacity, jacobian=True
            )
            # Chain rule from log(R_i) to log(total R) and log(R_i/R_last).
            by_total = jac[:, :n].sum(axis=1)
            jac[:, 1:n] = jac[:, : n - 1] - by_total[:, None] * fractions[:-1]
            jac[:, 0] = by_total
            if self.grid is not self.log_time:
                response = CubicSpline(self.grid, response)(self.log_time)
                jac = CubicSpline(self.grid, jac)(self.log_time)
            weight = self.weights / self.scale
            self._residual = (response - self.impedance) * weight
            self._jacobian = jac * weight[:, None]
            self._previous = x.copy()
        return self._residual, self._jacobian

    def solve(self, resistance, capacity, budget):
        n = len(resistance)
        log_c = np.log(capacity)
        start = np.r_[
            np.log(resistance.sum() / self.scale),
            np.log(resistance[:-1] / resistance[-1]),
            log_c,
        ]
        # Give even a one-section seed room to change its time constant.
        log_scale = np.log(self.scale)
        lower = np.r_[
            np.log(1e-8),
            np.full(n - 1, -32),
            np.minimum(log_c - 4, self.log_time[0] - log_scale - 12),
        ]
        upper = np.r_[
            np.log(1.3),
            np.full(n - 1, 32),
            np.maximum(log_c + 4, self.log_time[-1] - log_scale + 12),
        ]
        result = opt.least_squares(
            lambda x: self.evaluate(x)[0],
            np.clip(start, lower, upper),
            jac=lambda x: self.evaluate(x)[1],
            bounds=(lower, upper),
            method="trf",
            max_nfev=budget,
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-12,
        )
        result.resistance, result.capacity, _ = self.sections(result.x)
        return result

class TransientOptimizer:
    """Encapsulates the structure/impedance optimisation workflow.

    The instance caches intermediate quantities (e.g. complex time axis) so that
    repeated objective evaluations remain fast.  Callers typically construct one
    optimiser per evaluation run and invoke the helper methods in the sequence:
    structure simplification → impedance fit → reconvolution.
    """

    def __init__(self, parameters=None):
        """Store optional evaluation parameters and initialise caches."""
        self.parameters = parameters or {}
        self.complex_time = None
        self.delta_in_global_complex_time = None
        self._cached_log_time = None
        self.eval_count = 0
        self.results_obj = []
        self.results_res = []
        self.results_cap = []

    # ---------------------------
    # Structure Functions
    # ---------------------------

    def cm_tanh(self, arr):
        """Return the element-wise complex hyperbolic tangent of ``arr``."""
        return np.array([cm.tanh(val) for val in arr])

    @functools.lru_cache(maxsize=80)
    def give_rung_imp(self, res, cap):
        """Compute impedance terms for a uniform RC-line section using the cached complex time."""
        gamma_l = np.sqrt(res * cap * self.complex_time)
        z_null = np.sqrt(res / (cap * self.complex_time))
        tanh_gamma_l = self.cm_tanh(gamma_l)
        return (z_null, tanh_gamma_l)

    def struc_to_time_const(self, theo_log_time, delta, resistances, capacitances):
        """Transform a piecewise-uniform RC line into its logarithmic time-constant spectrum.

        The method accepts the theoretical log-time axis, the Laplace contour
        rotation ``delta``, and arrays of total section resistances/capacitances ordered
        from the heat source.  It evaluates the impedance along the contour and
        returns the resistance per logarithmic time-constant bin."""
        if (
            delta != self.delta_in_global_complex_time
            or not np.array_equal(theo_log_time, self._cached_log_time)
        ):
            if self._cached_log_time is not None:
                self.give_rung_imp.cache_clear()
            self._cached_log_time = np.array(theo_log_time, copy=True)
            self.complex_time = -complex(math.cos(delta), math.sin(delta)) * np.exp(
                -self._cached_log_time
            )
            self.delta_in_global_complex_time = delta

        n = len(capacitances)
        last_z = 0.0
        for i in np.arange(n - 1, -1, -1):
            z_null, tanh_gamma_l = self.give_rung_imp(resistances[i], capacitances[i])
            z_result = (
                z_null
                * (last_z + tanh_gamma_l * z_null)
                / (last_z * tanh_gamma_l + z_null)
            )
            last_z = z_result
        self.eval_count += 1

        unscaled_time_const = np.imag(z_result) / np.pi

        time_const = unscaled_time_const * (theo_log_time[1] - theo_log_time[0])

        return time_const

    def struc_params_to_func(self, number, resistances, capacities):
        """Return interpolated cumulative resistance/capacitance curves.

        Given a requested sample count and the raw rung values, the helper
        accumulates the RC-line section totals, inserts intermediate points to preserve
        break locations, and interpolates the cumulative capacitance onto the
        refined grid."""
        n = len(resistances)
        sum_res = np.zeros(n + 1)
        sum_cap = np.zeros(n + 1)
        for i in range(n):
            sum_res[i + 1] = sum_res[i] + resistances[i]
            sum_cap[i + 1] = sum_cap[i] + capacities[i]
        sum_res_int = np.linspace(sum_res[0], sum_res[-1], number)
        for mid_v in sum_res[1:-1]:
            sum_res_int = np.insert(
                sum_res_int, np.searchsorted(sum_res_int, mid_v), mid_v
            )
        sum_cap_int = np.interp(sum_res_int, sum_res, sum_cap)
        return sum_res_int, sum_cap_int

    def opt_struc_params_to_func(self, args, r_org):
        """Recreate logarithmic capacitance samples from an optimizer vector.

        The optimiser packs resistance breakpoints followed by log-capacitance
        values inside ``args``; sorting those halves and interpolating onto the
        original resistance axis yields the smoothed capacitance estimate."""
        args1 = np.sort(args[: len(args) // 2], kind="stable")
        args2 = np.sort(args[len(args) // 2 :], kind="stable")
        c_vals = np.interp(r_org, args1, np.exp(args2))
        return c_vals

    # ---------------------------
    # Structural Optimization Helpers
    # ---------------------------

    def to_minimize_struc(self, arguments, r_org, c_org):
        """Objective measuring log-capacitance mismatch for simplification.

        ``arguments`` carries packed resistance and log-capacitance guesses;
        the routine rebuilds the curve, samples it at ``r_org``, and compares it
        against the reference ``c_org`` using the weighted metric."""
        c_2 = self.opt_struc_params_to_func(arguments, r_org)
        return optu.weighted_diff(r_org, c_org, np.log(c_2))

    def struc_x_sample(self, x, y, n):
        """Resample cumulative curves to a fixed-size grid.

        The original cumulative axes ``x``/``y`` are interpolated onto ``N``
        biased linspace samples so the hot-side receives slightly more detail."""
        if n == 1:
            return x[-1:], y[-1:]
        new_x = np.linspace(x[0], 0.03 * x[0] + 0.97 * x[-1], n, endpoint=True)
        new_y = np.interp(new_x, x, y)
        return new_x, new_y

    def generate_init_vals(self, n, x, y):
        """Generate arc-length-spaced initial guesses for optimisation.

        Using the cumulative curves ``x`` and ``y``, the method walks their
        arc length and drops ``n`` evenly spaced samples, which become the
        initial resistance/capacitance ladders."""
        npts = len(x)
        arc = 0.0
        for k in range(npts - 1):
            arc += np.sqrt((x[k] - x[k + 1]) ** 2 + (y[k] - y[k + 1]) ** 2)
        parts = (arc / (n - 1)) * 0.99
        next_stage = parts
        counter = 0
        init_stages_r = np.zeros(n)
        init_stages_c = np.zeros(n)
        init_stages_r[0] = x[0]
        init_stages_c[0] = y[0]
        segm = 0
        for k in range(npts - 1):
            increm = np.sqrt((x[k] - x[k + 1]) ** 2 + (y[k] - y[k + 1]) ** 2)
            segm += increm
            if segm > next_stage:
                delta = segm - next_stage
                next_stage += parts
                while delta > 0 and counter < n - 1:
                    fraction = delta / increm
                    counter += 1
                    init_stages_r[counter] = x[k] + fraction * abs(x[k + 1] - x[k])
                    init_stages_c[counter] = y[k] + fraction * abs(y[k + 1] - y[k])
                    delta -= parts
        return init_stages_r, init_stages_c

    def optimize_theo_struc(self, res_l, cap_l, n):
        """Fit a reduced-order theoretical structure with ``N`` segments.

        The full-resolution cumulative curves ``res_l``/``cap_l`` are trimmed,
        heavily sampled, and then approximated with ``N`` breakpoints via the
        Powell optimiser; the returned tuple contains both the optimised ladder
        and the SciPy result object for diagnostics."""
        cut_frac = 0.05
        maxidx = np.searchsorted(
            res_l, cut_frac * res_l[0] + (1.0 - cut_frac) * res_l[-1]
        )
        res = res_l[:maxidx]
        cap = cap_l[:maxidx]
        cap_log = np.log(cap)
        n_fine = int(1e4)
        res_fine = np.linspace(res[0], res[-1], n_fine)
        cap_log_fine = np.interp(res_fine, res, cap_log)
        if n == 1:
            # C(R) = slope * R. The L2 optimum in log C is its mean log slope.
            positive = res_fine > 0
            slope = np.exp(np.mean(cap_log_fine[positive] - np.log(res_fine[positive])))
            r = np.asarray(res_l[-1:])
            c = r * slope
            result = opt.OptimizeResult(success=True, message="Single uniform line")
            return (r, c, r.copy(), c.copy()), result
        r_init, c_init_log = self.generate_init_vals(n, res, cap_log)
        c_init = np.exp(c_init_log)
        init_vect = np.concatenate([r_init, c_init_log])
        bounds_res = [(res[0], res_l[-1])] * n
        bounds_cap = [(cap_log[0], cap_log[-1])] * n
        opt_result = opt.minimize(
            self.to_minimize_struc,
            init_vect,
            args=(res_fine, cap_log_fine),
            method="Powell",
            bounds=bounds_res + bounds_cap,
            options={"ftol": 0.0001},
        )
        opt_res = np.sort(opt_result.x[:n], kind="stable")
        opt_cap = np.exp(np.sort(opt_result.x[n:], kind="stable"))
        opt_res[-1] = res_l[-1]
        struc_marker = (opt_res, opt_cap, r_init, c_init)
        return struc_marker, opt_result

    def sort_and_lim_diff(self, arr):
        """Return monotonically increasing positive increments.

        This helper prevents SciPy from proposing degenerate ladder elements by
        turning sorted samples into their successive differences and clamping
        the minimum delta.
        """
        arr = np.sort(np.asarray(arr, dtype=float), kind="stable")
        arr[1:] = arr[1:] - arr[:-1]
        arr[arr < 1e-10] = 1e-10
        # avoid small differences that break the nummerics
        return arr

    # ---------------------------
    # Impedance Optimization Functions
    # ---------------------------

    def to_minimize_imp(
        self,
        arguments,
        theo_log_time,
        impedance,
        log_time,
        n,
        theo_delta,
    ):
        """Objective comparing measured impedance to a candidate structure.

        The candidate ladder is unpacked from ``arguments``, converted into a
        time-constant spectrum, reconvolved to impedance, and compared against
        the measured data sampled at ``log_time``; the scalar error is returned
        to SciPy."""
        opt_res = self.sort_and_lim_diff(arguments[:n])
        opt_cap = self.sort_and_lim_diff(np.exp(arguments[n:]))
        theo_time_const = self.struc_to_time_const(
            theo_log_time, theo_delta, opt_res, opt_cap
        )
        _, theo_impedance = self.time_const_to_imp(
            theo_log_time, theo_time_const
        )
        theo_impedance_int = np.interp(log_time, theo_log_time, theo_impedance)
        diff_val = optu.weighted_diff(log_time, theo_impedance_int, impedance)
        return diff_val

    def optimize_to_imp(
        self,
        res_init,
        cap_init,
        theo_log_time,
        impedance,
        log_time,
        theo_delta,
        opt_method="COBYLA",
        *,
        opt_max_nfev=DEFAULT_EVAL.opt_max_nfev,
    ):
        """Run SciPy optimisation to match the impedance trace.

        Starting from ``res_init``/``cap_init`` and the theoretical axis
        ``theo_log_time``, the routine configures bounds, runs Powell or COBYLA
        against :meth:`to_minimize_imp`, or fits the direct step response with
        bounded trust-region least squares. The method returns
        the best ladder alongside the SciPy metadata."""
        if opt_method == "trf":
            if (
                isinstance(opt_max_nfev, bool)
                or not isinstance(opt_max_nfev, (int, np.integer))
                or opt_max_nfev < 1
            ):
                raise ValueError("opt_max_nfev must be a positive integer.")
            residual = _LineResidual(log_time, impedance)
            result = residual.solve(
                self.sort_and_lim_diff(res_init),
                self.sort_and_lim_diff(cap_init),
                opt_max_nfev,
            )
            label = (
                self.parameters.get("label", "unnamed")
                if isinstance(self.parameters, dict)
                else getattr(self.parameters, "label", "unnamed")
            )
            if result.status == 0:
                logger.warning(
                    "%s impedance fit for '%s' reached its limit of %d residual evaluations "
                    "before convergence. Inspect the returned fit and its interfaces. "
                    "To allow more evaluations, increase opt_max_nfev.",
                    opt_method,
                    label,
                    result.nfev,
                )
            elif result.active_mask[0] == 1:
                logger.warning(
                    "TRF impedance fit for '%s' reached its total-resistance bound "
                    "of %.4g K/W. Check the observation window before interpreting "
                    "the fitted resistance.",
                    label,
                    1.3 * residual.scale,
                )
            self.eval_count += result.nfev
            res = np.cumsum(result.resistance)
            cap = np.cumsum(result.capacity)
            self.results_res = res[None, :]
            self.results_cap = cap[None, :]
            self.results_obj = [
                np.linalg.norm(result.fun)
                * residual.scale
                * np.sqrt(np.ptp(residual.log_time))
            ]
            return res, cap, result

        N = len(res_init)
        cap_init_log = np.log(cap_init)
        cap_min = np.amin(cap_init_log)
        cap_max = np.amax(cap_init_log)
        bounds_r = [(1e-4, 1.3 * impedance[-1])]
        bounds_c = [
            (cap_min - 0.35 * (cap_max - cap_min), cap_max + 2.0 * (cap_max - cap_min))
        ]
        exceed_counter = 0
        res_init_copy = res_init.copy()
        for i in range(N - 1, -1, -1):
            if res_init_copy[i] > bounds_r[0][1]:
                # Pull violating resistances back into the allowed interval to
                # keep the solver from starting in an infeasible region.
                res_init_copy[i] = bounds_r[0][1] - exceed_counter * (
                    bounds_r[0][1] - bounds_r[0][0]
                ) / (N - 1)
                exceed_counter += 1
        init_vect = np.concatenate([np.sort(res_init_copy), np.sort(cap_init_log)])
        self.results_obj = []
        self.results_res = []
        self.results_cap = []

        def callbackf(arguments):
            opt_res = np.sort(arguments[:N], kind="stable")
            opt_cap = np.sort(np.exp(arguments[N:]), kind="stable")
            self.results_obj.append(
                self.to_minimize_imp(
                    arguments,
                    theo_log_time,
                    impedance,
                    log_time,
                    N,
                    theo_delta,
                )
            )
            self.results_res.append(opt_res)
            self.results_cap.append(opt_cap)
            logger.debug(
                "#function eval: %d objective: %.4f",
                self.eval_count,
                self.results_obj[-1],
            )
            self.eval_count += 1

        if opt_method == "Powell":
            logger.info("Employing optimization method: Powell")
            opt_result = opt.minimize(
                self.to_minimize_imp,
                init_vect,
                args=(theo_log_time, impedance, log_time, N, theo_delta),
                callback=callbackf,
                method="Powell",
                bounds=bounds_r * N + bounds_c * N,
                options={"ftol": 0.001, "maxiter": N * 1000},
            )
        elif opt_method == "COBYLA":
            logger.info("Employing optimization method: COBYLA")
            rl = bounds_r[0][0]
            ru = bounds_r[0][1]
            cl = bounds_c[0][0]
            cu = bounds_c[0][1]
            cons = []
            cons.append({"type": "ineq", "fun": lambda x, lb=rl: x[0] - lb})
            cons.append({"type": "ineq", "fun": lambda x, ub=ru, num=N: ub - x[N - 1]})
            cons.append({"type": "ineq", "fun": lambda x, lb=cl, num=N: x[N] - lb})
            cons.append({"type": "ineq", "fun": lambda x, ub=cu: ub - x[-1]})
            for factor in range(N - 1):
                cons.append(
                    {"type": "ineq", "fun": lambda x, i=factor: x[i + 1] - x[i]}
                )
                cons.append(
                    {
                        "type": "ineq",
                        "fun": lambda x, i=factor, num=N: x[i + 1 + num] - x[i + num],
                    }
                )
            opt_result = opt.minimize(
                self.to_minimize_imp,
                init_vect,
                args=(theo_log_time, impedance, log_time, N, theo_delta),
                method="COBYLA",
                constraints=cons,
                tol=0.0001,
                options={"maxiter": 10000, "disp": True, "catol": 1},
            )
        else:
            logger.error(f"Unknown optimization method: {opt_method}")
            return None
        # Process final results
        opt_res = np.sort(opt_result.x[:N], kind="stable")
        opt_cap = np.sort(np.exp(opt_result.x[N:]), kind="stable")
        self.results_obj.append(
            self.to_minimize_imp(
                opt_result.x,
                theo_log_time,
                impedance,
                log_time,
                N,
                theo_delta,
            )
        )
        self.results_res.append(opt_res)
        self.results_cap.append(opt_cap)
        self.results_res = np.reshape(np.array(self.results_res), (-1, N))
        self.results_cap = np.reshape(np.array(self.results_cap), (-1, N))
        min_idx = np.argmin(self.results_obj)
        return self.results_res[min_idx], self.results_cap[min_idx], opt_result

    def time_const_to_imp(self, theo_log_time, time_const):
        """Convert a time-constant spectrum back into impedance space."""
        return utl.time_const_to_imp(theo_log_time, time_const)

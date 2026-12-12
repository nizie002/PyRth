"""Parameter sweeps, bootstrap, and comparison over live evaluation results."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import zip_longest

import numpy as np
import scipy.optimize as spo

from ._execution import Execution
from .identification.dispatch import DIRECT_METHODS

if TYPE_CHECKING:
    from ._estimator_strategies import ProjectComparison, ReplicaResult
    from ._execution import Plan
    from ._kernel_types import RealArray, utl, optu

    from ._workflow_fields import TheoryOutput
    from .transient_core import StructureFunction

    StructureIntervals = Callable[
        [RealArray, list[RealArray], list[RealArray]], tuple[RealArray, RealArray, RealArray]
    ]
else:
    from .utils import optimizer_utils as optu
    from .utils import transient_utils as utl

logger = logging.getLogger("PyRthLogger")


def prepare_sweep(
    iterable_keywords: Sequence[str], read_parameters: Callable[[], Mapping[str, object]],
) -> tuple[list[Iterator[object]], int]:
    """Validate the zipped axis lengths, then obtain the execution iterators."""
    iterators = [
        utl.get_iterator(read_parameters().get(keyword, []))
        for keyword in iterable_keywords
    ]

    fill_value = object()
    temp_iter = list(zip_longest(*iterators, fillvalue=fill_value))
    has_holes = any(
        fill_value is value
        for values in temp_iter
        for value in values
    )
    if has_holes:
        raise ValueError("Iterables do not have the same length")

    iterators = [
        utl.get_iterator(read_parameters().get(keyword, []))
        for keyword in iterable_keywords
    ]

    return iterators, len(temp_iter)


def run_sweep[C](
    iterators: Sequence[Iterator[object]], variation_count: int,
    iterable_keywords: Sequence[str], base_label: object, evaluation_type: object,
    original_parameters: dict[str, object],
    row_plan: Plan[[C, dict[str, object], int], StructureFunction], context: C,
) -> list[StructureFunction]:
    """Execute the prepared variants in order using their explicit row options."""
    modules_list = []
    logger.info(
        "Starting module set '%s' (%s) with %d variations over %s",
        base_label,
        evaluation_type,
        variation_count,
        ", ".join(map(str, iterable_keywords)),
    )

    for counter, values in enumerate(zip(*iterators)):
        modified_parameters = original_parameters.copy()

        if iterable_keywords:
            first_keyword = iterable_keywords[0]
            label_suffix = f"{first_keyword}_{counter}"
        else:
            label_suffix = f"set_{counter}"

        modified_parameters["label"] = f"{base_label}_{label_suffix}"

        for keyword, value in zip(iterable_keywords, values):
            modified_parameters[keyword] = value

        modules_list.append(Execution.run(row_plan, context, modified_parameters, counter))
    return modules_list


def fit_bootstrap_residual(
    module: StructureFunction, measured: RealArray, smoothed: RealArray,
) -> float | np.floating:
    """Fit the measured-minus-smoothed residual before sampling replicas."""
    residual = measured - smoothed
    mode = getattr(module, "selected_deconv_mode", None)
    front = getattr(module, "selected_derivative_method", None)
    empirical = mode in DIRECT_METHODS or front in ("covariance_lowess", "monotone_spline")
    histogram_range = None
    if empirical:
        low, high = float(residual.min()), float(residual.max())
        padding = 30 * np.finfo(float).eps * max(abs(low), abs(high), 1.0)
        if high - low < padding:
            histogram_range = low - padding, high + padding
    module.hist, bin_edge = np.histogram(residual, bins=30, range=histogram_range)
    module.bins = (bin_edge[1:] + bin_edge[:-1]) / 2.0
    if empirical:
        # A histogram with nearly all residuals at zero can yield an
        # arbitrarily large fitted width. Fit the Gaussian to the samples.
        center = float(residual.mean())
        width = float((residual - low).std())
        if width:
            amplitude = residual.size * (bin_edge[1] - bin_edge[0]) / (np.sqrt(2 * np.pi) * width)
            module.gauss_curve = utl.generalized_gaussian(module.bins, amplitude, width, center)
        else:
            module.gauss_curve = np.asarray(module.hist, dtype=float)
        module.data_handlers.add("residual")
        return width
    fit_result = spo.curve_fit(
        utl.generalized_gaussian,
        module.bins,
        module.hist,
        p0=(500, 0.1, 0.01),
        full_output=False,
    )
    popt = fit_result[0]
    module.gauss_curve = utl.generalized_gaussian(module.bins, *popt)
    module.data_handlers.add("residual")
    return cast(np.floating, popt[1])


def draw_bootstrap_trace(
    time: RealArray, impedance: RealArray, width: float | np.floating,
    rng: np.random.Generator,
) -> RealArray:
    """Draw one sampled impedance trace on the supplied reference grid."""
    sampled = impedance + rng.normal(0.0, width, len(impedance))
    return np.column_stack((time, sampled))


def run_bootstrap(
    module: StructureFunction, repetitions: int, replicas: Iterable[ReplicaResult],
    summarize_structure: StructureIntervals,
) -> StructureFunction:
    """Aggregate the ordered replica models into the reference workspace."""
    if repetitions < 1:
        raise ValueError("repetitions must be a positive integer.")
    min_res = np.inf
    max_res = -np.inf

    n = -1
    checked_spectrum_grid = False
    for n, boot_module in enumerate(replicas):
        if n >= repetitions:
            raise ValueError("Received more bootstrap replicas than requested.")
        impedance = boot_module.impedance
        derivative = boot_module.derivative
        spectrum = boot_module.spectrum
        impedance_grid = boot_module.impedance_log_time
        response_grid = boot_module.response_log_time
        explicit_spectrum_grid = boot_module.spectrum_log_time
        spectrum_on_response = explicit_spectrum_grid is None
        spectrum_grid = response_grid if explicit_spectrum_grid is None else explicit_spectrum_grid

        if (
            impedance_grid.ndim != 1 or impedance_grid.shape != impedance.shape
            or response_grid.ndim != 1 or response_grid.shape != derivative.shape
            or spectrum_grid.ndim != 1 or spectrum_grid.shape != spectrum.shape
        ):
            # Legacy hooks could return column vectors that the reducer flattened.
            if (
                not all(values.ndim and values.size == len(values) for values in (impedance, derivative, spectrum))
                or impedance_grid.size != impedance.size
                or response_grid.size != derivative.size or spectrum_grid.size != spectrum.size
            ):
                raise ValueError(f"Bootstrap replica {n + 1} has values that do not match its grids.")
            impedance, derivative, spectrum = impedance.ravel(), derivative.ravel(), spectrum.ravel()
            impedance_grid, response_grid = impedance_grid.ravel(), response_grid.ravel()
            spectrum_grid = response_grid if spectrum_on_response else spectrum_grid.ravel()

        if not spectrum_on_response and not checked_spectrum_grid:
            if (
                not spectrum_grid.size or not np.isfinite(spectrum_grid).all()
                or not (spectrum_grid[1:] > spectrum_grid[:-1]).all()
            ):
                raise ValueError(f"Bootstrap replica {n + 1} requires a finite, increasing spectrum grid.")
            checked_spectrum_grid = True

        if n == 0:
            # Retain the coordinates of the first row even if an estimator
            # reuses its array storage for subsequent replicas.
            first_impedance_grid = impedance_grid.copy()
            first_response_grid = response_grid.copy()
            first_spectrum_grid = first_response_grid if spectrum_on_response else spectrum_grid.copy()
            shared_grid = impedance_grid is response_grid
            module.boot_results_imp = np.zeros(
                (repetitions, len(impedance))
            )
            module.boot_results_deriv = np.zeros(
                (repetitions, len(derivative))
            )
            module.boot_results_timeconst = np.zeros(
                (repetitions, len(spectrum))
            )
            module.boot_results_sum_timeconst = np.zeros(
                (repetitions, len(spectrum))
            )
            module.boot_results_struc_res = [0] * repetitions
            module.boot_results_struc_cap = [0] * repetitions
        else:
            if (
                impedance_grid.size != first_impedance_grid.size
                or (impedance_grid != first_impedance_grid).any()
            ):
                raise ValueError(f"Bootstrap replica {n + 1} has a different impedance grid.")
            if not (shared_grid and impedance_grid is response_grid) and (
                response_grid.size != first_response_grid.size
                or (response_grid != first_response_grid).any()
            ):
                raise ValueError(f"Bootstrap replica {n + 1} has a different response grid.")
            if (not spectrum_on_response or first_spectrum_grid is not first_response_grid) and (
                spectrum_grid.size != first_spectrum_grid.size
                or (spectrum_grid != first_spectrum_grid).any()
            ):
                raise ValueError(f"Bootstrap replica {n + 1} has a different spectrum grid.")

        # The validated vectors already align with these owned result rows.
        module.boot_results_imp[n, :] = impedance
        module.boot_results_deriv[n, :] = derivative
        module.boot_results_timeconst[n, :] = spectrum
        module.boot_results_sum_timeconst[n, :] = np.cumsum(module.boot_results_timeconst[n])
        resistance = boot_module.resistance.flatten()
        module.boot_results_struc_res[n] = resistance
        module.boot_results_struc_cap[n] = boot_module.capacitance.flatten()

        current_min = resistance[0]
        current_max = resistance[-1]
        min_res = min(min_res, current_min)
        max_res = max(max_res, current_max)

    if n + 1 != repetitions:
        raise ValueError(f"Expected {repetitions} bootstrap replicas, received {n + 1}.")
    logger.info("Calculating bootstrap confidence intervals for '%s'", module.label)

    module.boot_imp_time = first_impedance_grid.astype(impedance_grid.dtype, copy=False)
    module.boot_deriv_time = first_response_grid.astype(response_grid.dtype, copy=False)
    if not spectrum_on_response or first_spectrum_grid is not first_response_grid:
        module.boot_spectrum_time = first_spectrum_grid.astype(spectrum_grid.dtype, copy=False)
    elif hasattr(module, "boot_spectrum_time"):
        del module.boot_spectrum_time

    module.boot_imp_av = np.median(module.boot_results_imp, axis=0)
    module.boot_imp_perc_l, module.boot_imp_perc_u = np.percentile(
        module.boot_results_imp, [10, 90], axis=0
    )

    module.boot_deriv_av = np.median(module.boot_results_deriv, axis=0)
    module.boot_deriv_perc_l, module.boot_deriv_perc_u = np.percentile(
        module.boot_results_deriv, [10, 90], axis=0
    )

    module.boot_time_spec_av = np.median(module.boot_results_timeconst, axis=0)
    module.boot_time_spec_perc_l, module.boot_time_spec_perc_u = np.percentile(
        module.boot_results_timeconst, [10, 90], axis=0
    )

    module.boot_sum_time_spec_av = np.median(
        module.boot_results_sum_timeconst, axis=0
    )
    module.boot_sum_time_spec_perc_l, module.boot_sum_time_spec_perc_u = (
        np.percentile(module.boot_results_sum_timeconst, [10, 90], axis=0)
    )

    base_num_fine = int(1e4)

    module.boot_struc_res_fine = np.linspace(
        min_res, max_res, base_num_fine, endpoint=True
    )

    resistances = module.boot_results_struc_res
    capacitances = module.boot_results_struc_cap
    if TYPE_CHECKING:
        # A completed run has replaced every legacy placeholder.
        completed_resistances = cast(list[RealArray], resistances)
        completed_capacitances = cast(list[RealArray], capacitances)
    else:
        completed_resistances = resistances
        completed_capacitances = capacitances
    (
        module.boot_struc_cap_av,
        module.boot_struc_cap_perc_l,
        module.boot_struc_cap_perc_u,
    ) = summarize_structure(
        module.boot_struc_res_fine,
        completed_resistances,
        completed_capacitances,
    )

    module.data_handlers.add("boot")

    logger.info("Bootstrap evaluation complete for '%s'", module.label)
    return module


def run_comparison(
    output: StructureFunction,
    comparisons: Iterable[tuple[TheoryOutput, StructureFunction]],
    count: int,
    project: ProjectComparison,
) -> None:
    """Compare each explicitly paired theory result and evaluated variant."""
    output.time_const_comparison = np.empty(count)
    output.structure_comparison = np.empty(count)
    output.total_resist_diff = np.empty(count)
    for index, (reference, variant) in enumerate(comparisons):
        result = project(variant)
        norm_time = optu.l2_norm_time_const(
            reference.theo_log_time, reference.theo_time_const,
            result.log_time_constants, result.spectrum, sum_given=result.cumulative,
        )
        norm_structure = optu.norm_structure(
            reference.theo_int_cau_res, reference.theo_int_cau_cap, result.resistance, result.capacitance,
        )
        resistance_difference = np.abs(result.resistance[-1] - reference.theo_int_cau_res[-1])
        output.time_const_comparison[index] = norm_time
        output.structure_comparison[index] = norm_structure
        output.total_resist_diff[index] = resistance_difference

        logger.info(
            "Comparison for '%s': l2_norm_time_const=%.4e, norm_structure=%.4e, total_resist_diff=%.4e",
            variant.label, norm_time, norm_structure, resistance_difference,
        )

"""Theoretical modeling, optimization and prediction workflows."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import numpy as np
from collections.abc import Callable, Mapping

from .identification.response import foster_response

if TYPE_CHECKING:
    from ._kernel_types import DirectOptimizeResult, RealArray, eng, optu, trop
    from ._workflow_fields import (
        FitOptions, OptimizationOutput, OptimizationSource, PredictionOutput, PredictionSource,
        TheoryGrid, TheoryOutput, TheorySource,
    )
    Convolve = Callable[[RealArray, RealArray, str], RealArray]
else:
    from . import transient_engine as eng
    from . import transient_optimizer as trop
    from .utils import optimizer_utils as optu

logger = logging.getLogger("PyRthLogger")


def refine_identification(
    source: OptimizationSource,
    output: OptimizationOutput,
    read_parameters: Callable[[], Mapping[str, object]],
    publish: Callable[[], None] | None = None,
) -> None:
    """Run the fit stage from a supplied trace, Cauer ladder and spectrum."""
    if TYPE_CHECKING:
        # Both plans supply these keys. Legacy callers keep their live mapping,
        # and a missing or invalid value still fails at its original use site.
        read_parameters = cast(Callable[[], FitOptions], read_parameters)
    logger.info("Starting optimization refinement for '%s'", source.label)
    output.theo_log_time = np.linspace(
        np.log(read_parameters()["theo_time"][0]),
        np.log(read_parameters()["theo_time"][1]),
        read_parameters()["theo_time_size"],
    )

    opt_module = trop.TransientOptimizer(read_parameters())

    if not source.opt_use_extrapolate and source.lower_fit_limit is not None:
        logger.debug(
            "Restricting optimization window for '%s' starting at %.3e s",
            source.label,
            source.lower_fit_limit,
        )

        lower_fit_index = np.searchsorted(cast("RealArray", source.time), source.lower_fit_limit)
        if lower_fit_index == len(cast("RealArray", source.time)):
            raise ValueError("lower_fit_limit exceeds the measured time range.")

        output.opt_log_time = cast("RealArray", source.log_time)[lower_fit_index:]
        output.opt_imp = cast("RealArray", source.impedance)[lower_fit_index:]

    else:
        output.opt_log_time = cast("RealArray", source.log_time)
        output.opt_imp = cast("RealArray", source.impedance)
        logger.debug(
            "Using full impedance curve for '%s' during optimization", source.label
        )

    step_offset = float(getattr(source, "step_offset", 0.0))
    if step_offset:
        output.opt_imp = output.opt_imp - step_offset

    output.cau_res_opt = source.int_cau_res
    output.cau_cap_opt = source.int_cau_cap

    num_layers = read_parameters()["opt_model_layers"]
    if read_parameters()["struc_init_method"] == "optimal_fit":
        logger.info(
            "Initializing structure function via optimal_fit for '%s' with %d layers",
            source.label,
            num_layers,
        )

        struc_marker, init_opt_result = opt_module.optimize_theo_struc(
            output.cau_res_opt, output.cau_cap_opt, num_layers
        )
        (
            output.init_opt_imp_res,
            output.init_opt_imp_cap,
            output.init_opt_struc_res,
            output.init_opt_struc_cap,
        ) = struc_marker

        logger.info(
            "Initial optimization finished for '%s' (success=%s, message=%s)",
            source.label,
            init_opt_result.success,
            init_opt_result.message,
        )

    if read_parameters()["struc_init_method"] == "x_sampling":

        logger.debug(
            "Initializing structure function via x_sampling for '%s'", source.label
        )
        output.init_opt_imp_res, output.init_opt_imp_cap = (
            opt_module.struc_x_sample(output.cau_res_opt, output.cau_cap_opt, num_layers)
        )

    output.init_opt_imp_res_diff = opt_module.sort_and_lim_diff(
        output.init_opt_imp_res
    )
    output.init_opt_imp_cap_diff = opt_module.sort_and_lim_diff(
        output.init_opt_imp_cap
    )

    logger.info(
        "Running impedance fit for '%s' using method '%s'",
        source.label,
        read_parameters()["opt_method"],
    )

    opt_method = read_parameters()["opt_method"]
    direct_fit = opt_method == "trf"
    budget = {"opt_max_nfev": read_parameters()["opt_max_nfev"]} if direct_fit else {}
    output.fin_res, output.fin_cap, opt_result = opt_module.optimize_to_imp(
        output.init_opt_imp_res,
        output.init_opt_imp_cap,
        output.theo_log_time,
        output.opt_imp,
        output.opt_log_time,
        read_parameters()["theo_delta"],
        opt_method,
        **budget,
    )

    logger.info(
        "Optimization completed for '%s' (success=%s, message=%s)",
        source.label,
        opt_result.success,
        opt_result.message,
    )

    output.optimization_result = opt_result
    if direct_fit:
        fitted = cast("DirectOptimizeResult", opt_result)
        output.fin_res_diff = fitted.resistance
        output.fin_cap_diff = fitted.capacity
    else:
        output.fin_res_diff = opt_module.sort_and_lim_diff(output.fin_res)
        output.fin_cap_diff = opt_module.sort_and_lim_diff(output.fin_cap)

    output.theo_int_cau_res, output.theo_int_cau_cap = (
        opt_module.struc_params_to_func(
            1000, output.fin_res_diff, output.fin_cap_diff
        )
    )

    output.theo_diff_struc = np.zeros(len(output.theo_int_cau_res) - 1)
    for i in range(len(output.theo_int_cau_res) - 1):
        if not (output.theo_int_cau_res[i] - output.theo_int_cau_res[i + 1]) == 0.0:
            output.theo_diff_struc[i] = (
                output.theo_int_cau_cap[i] - output.theo_int_cau_cap[i + 1]
            ) / (output.theo_int_cau_res[i] - output.theo_int_cau_res[i + 1])

    output.theo_time_const = opt_module.struc_to_time_const(
        output.theo_log_time,
        read_parameters()["theo_delta"],
        output.fin_res_diff,
        output.fin_cap_diff,
    )

    if direct_fit:
        output.theo_impedance, output.theo_imp_deriv, _ = eng.rc_line_response(
            output.theo_log_time, output.fin_res_diff, output.fin_cap_diff
        )
    else:
        output.theo_imp_deriv, output.theo_impedance = opt_module.time_const_to_imp(
            output.theo_log_time, output.theo_time_const
        )

    output.init_theo_time_const = opt_module.struc_to_time_const(
        output.theo_log_time,
        read_parameters()["theo_delta"],
        output.init_opt_imp_res_diff,
        output.init_opt_imp_cap_diff,
    )

    if direct_fit:
        output.init_theo_impedance, output.init_theo_imp_deriv, _ = eng.rc_line_response(
            output.theo_log_time, output.init_opt_imp_res_diff, output.init_opt_imp_cap_diff
        )
    else:
        output.init_theo_imp_deriv, output.init_theo_impedance = opt_module.time_const_to_imp(
            output.theo_log_time, output.init_theo_time_const
        )

    spectrum_grid = cast("RealArray", source.log_time_pad)
    spectrum = cast("RealArray", source.time_spec)
    response_grid: RealArray | None = getattr(source, "native_response_axis", None)
    if response_grid is None:
        response_grid = spectrum_grid
        output.back_imp_deriv, output.back_imp = opt_module.time_const_to_imp(spectrum_grid, spectrum)
    else:
        output.back_imp, output.back_imp_deriv = foster_response(response_grid, spectrum_grid, spectrum)

    if direct_fit:
        init_theo_impedance_int, _, _ = eng.rc_line_response(
            output.opt_log_time, output.init_opt_imp_res_diff, output.init_opt_imp_cap_diff
        )
    else:
        init_theo_impedance_int = np.interp(
            output.opt_log_time, output.theo_log_time, output.init_theo_impedance
        )
        theo_impedance_int = np.interp(
            output.opt_log_time, output.theo_log_time, output.theo_impedance
        )
    back_imp_int = np.interp(
        output.opt_log_time, response_grid, output.back_imp
    )

    if publish is not None:
        publish()

    initial_diff = optu.weighted_diff(
        output.opt_log_time, output.opt_imp, init_theo_impedance_int
    )
    forward_diff = optu.weighted_diff(
        output.opt_log_time, output.opt_imp, back_imp_int
    )
    if direct_fit:
        optimized_diff = opt_module.results_obj[-1]
    else:
        optimized_diff = optu.weighted_diff(
            output.opt_log_time, output.opt_imp, theo_impedance_int
        )

    logger.info(
        "Optimization metrics for '%s': initial=%.4e, forward=%.4e, optimized=%.4e",
        source.label,
        initial_diff,
        forward_diff,
        optimized_diff,
    )

    logger.info("Finished optimization refinement for '%s'", source.label)

def build_theoretical_response(
    source: TheorySource,
    output: TheoryOutput,
    read_parameters: Callable[[], Mapping[str, object]],
) -> None:
    """Evaluate the supplied RC network on the requested log-time grid."""
    if TYPE_CHECKING:
        read_parameters = cast(Callable[[], TheoryGrid], read_parameters)
    logger.info("Calculating theoretical impedance for '%s'", source.label)
    inv_module = trop.TransientOptimizer(read_parameters())

    output.theo_log_time = np.linspace(
        np.log(read_parameters()["theo_time"][0]),
        np.log(read_parameters()["theo_time"][1]),
        read_parameters()["theo_time_size"],
    )

    logger.debug("Compiling theoretical structure function")

    output.theo_int_cau_res, output.theo_int_cau_cap = (
        inv_module.struc_params_to_func(
            1000, source.theo_resistances, source.theo_capacitances
        )
    )

    output.theo_int_cau_res = output.theo_int_cau_res[1:]
    output.theo_int_cau_cap = output.theo_int_cau_cap[1:]

    output.theo_diff_struc = np.zeros(len(output.theo_int_cau_res) - 1)
    for i in range(len(output.theo_int_cau_res) - 1):
        if not (output.theo_int_cau_res[i] - output.theo_int_cau_res[i + 1]) == 0.0:
            output.theo_diff_struc[i] = (
                output.theo_int_cau_cap[i] - output.theo_int_cau_cap[i + 1]
            ) / (output.theo_int_cau_res[i] - output.theo_int_cau_res[i + 1])

    logger.debug("Calculating theoretical time constant spectrum")

    output.theo_time_const = inv_module.struc_to_time_const(
        output.theo_log_time,
        source.theo_delta,
        source.theo_resistances,
        source.theo_capacitances,
    )

    logger.debug("Calculating theoretical impedance")

    output.theo_imp_deriv, output.theo_impedance = inv_module.time_const_to_imp(
        output.theo_log_time, output.theo_time_const
    )


def linear_impulse_response(reference_time: RealArray, log_time_derivative: RealArray) -> RealArray:
    """Convert dZ/dln(t) to dZ/dt on the supplied model's time axis."""
    return cast("RealArray", log_time_derivative / reference_time)


def convolve_response(
    source: PredictionSource,
    output: PredictionOutput,
    read_period: Callable[[], float],
    convolve: Convolve,
) -> None:
    """Convolve the supplied response and excitation on the legacy linear grid."""
    t_min = -(
        source.power_t[-1] + source.reference_time[-1]
    )  # Since impulse response is 0 for t < 0
    t_max = source.power_t[-1] + source.reference_time[-1]

    lin_t_number = int((t_max - t_min) / read_period())

    output.lin_time, dt = np.linspace(t_min, t_max, lin_t_number, retstep=True)

    logger.info("Interpolating power function and impulse response")

    output.power_function_int = np.interp(
        output.lin_time, source.power_t, source.power_function, left=0.0
    )
    output.impulse_response_int = np.interp(
        output.lin_time,
        source.reference_time,
        source.reference_impulse_response,
        left=0.0,
        right=0.0,
    )

    area_interp = np.trapezoid(output.impulse_response_int, x=output.lin_time)
    area_org = np.trapezoid(source.reference_impulse_response, x=source.reference_time)

    logger.debug("Original impulse area: %s", area_org)
    logger.debug("Interpolated impulse area: %s", area_interp)

    logger.info(
        "Starting convolution (power len=%d, impulse len=%d, lin len=%d)",
        output.power_function_int.size,
        output.impulse_response_int.size,
        output.lin_time.size,
    )

    conv = convolve(
        output.power_function_int, output.impulse_response_int, "same"
    )

    output.predicted_temperature = conv * dt
    output.predicted_temperature = output.predicted_temperature[
        lin_t_number // 2 - 1 :
    ]
    output.lin_time_pos = output.lin_time[lin_t_number // 2 - 1 :]
    output.power_function_int = output.power_function_int[lin_t_number // 2 - 1 :]

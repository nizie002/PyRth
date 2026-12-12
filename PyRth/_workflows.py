"""Typed standard subgraph shared by the public and run-local graph paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import logging
from typing import TYPE_CHECKING, cast

from ._derivative import Array
from ._step_auto import select_step_method

if TYPE_CHECKING:
    from ._kernel_types import RealArray
    from .transient_core import StructureFunction
    from .utils.perf_monitor import PerformanceMonitor

    # Edges carry the same working module through monotonically advancing
    # stages. The public path can expose its partial writes on failure, and
    # the private graph can project its own result without copying them here.
    class ImpedanceStage(StructureFunction):
        time: RealArray
        log_time: RealArray
        impedance: RealArray

    class SpectrumStage(ImpedanceStage):
        log_time_pad: RealArray
        imp_deriv_interp: RealArray
        time_spec: RealArray

logger = logging.getLogger("PyRthLogger")


def run_deconvolution(module: StructureFunction) -> None:
    if TYPE_CHECKING:
        module.perf_monitor = cast(PerformanceMonitor, module.perf_monitor)
    mode = module.deconv_mode
    method = module.derivative_method
    penalty = module.ridge_penalty
    weighted = module.ridge_observability_weighted
    if mode == "auto" and method == "auto":
        with module.perf_monitor.section("step_auto_select"):
            decision = select_step_method(cast(Array, module.log_time), cast(Array, module.impedance))
        module.step_selection = decision
        mode, method = decision.deconvolution, decision.derivative
        penalty = decision.penalty if penalty is None else penalty
        weighted = decision.weighted if weighted is None else weighted
    elif mode == "auto":
        mode = "bayesian"
    elif mode == "bounded_refit" and penalty is None:
        with module.perf_monitor.section("step_auto_select"):
            decision = select_step_method(cast(Array, module.log_time), cast(Array, module.impedance))
        module.step_selection = replace(decision, deconvolution=mode)
        penalty = decision.penalty
    module.selected_deconv_mode = mode
    direct = mode in ("ridge", "bounded_refit", "compact_foster")
    module.selected_derivative_method = (
        "analytic_foster" if direct
        else ("legacy" if method == "auto" else method)
    )
    logger.info("Running deconvolution for '%s' using mode '%s'", module.label, mode)

    if direct:
        if penalty is None:
            penalty = .006 if weighted else .002
        with module.perf_monitor.section("z_fit_direct"):
            module.z_fit_direct(mode, penalty, bool(weighted))
        module.data_handlers.add("time_spec")
    elif mode == "lasso":
        with module.perf_monitor.section("z_fit_lasso"):
            module.z_fit_lasso()
        logger.debug("Lasso deconvolution complete for '%s'", module.label)
        module.data_handlers.add("time_spec")

    else:
        with module.perf_monitor.section("z_fit_deriv"):
            module.z_fit_deriv()
        logger.debug("Z fit derivative completed for '%s'", module.label)

        if mode == "fourier":
            logger.debug("Performing Fourier transform for '%s'", module.label)
            with module.perf_monitor.section("fft_signal"):
                module.fft_signal()
            with module.perf_monitor.section("fft_weight"):
                module.fft_weight()
            with module.perf_monitor.section("fft_time_spec"):
                module.fft_time_spec()
            # Add FFT and time_spec handlers
            module.data_handlers.update(["fft", "time_spec"])
        elif mode == "bayesian":
            logger.debug("Performing Bayesian deconvolution for '%s'", module.label)
            with module.perf_monitor.section("bayesian_deconvolution"):
                module.perform_bayesian_deconvolution()
            # Add time_spec handler for Bayesian
            module.data_handlers.add("time_spec")
        elif mode == "adaptive":
            logger.debug("Performing adaptive deconvolution for '%s'", module.label)
            with module.perf_monitor.section("bayesian_deconvolution"):
                module.perform_bayesian_deconvolution()
            with module.perf_monitor.section("z_fit_lasso"):
                module.z_fit_lasso()
            # Add time_spec handler for adaptive
            module.data_handlers.add("time_spec")

        else:
            raise ValueError("Invalid deconvolution mode specified.")


def run_cauer_conversion(module: StructureFunction) -> None:
    if TYPE_CHECKING:
        module.perf_monitor = cast(PerformanceMonitor, module.perf_monitor)
    logger.info(
        "Calculating structure function for '%s' using %s",
        module.label,
        module.struc_method,
    )

    with module.perf_monitor.section(f"structure_{module.struc_method}"):
        if module.struc_method == "polylong":
            logger.debug("Using poly long division for '%s'", module.label)
            module.mpfr_foster_impedance()
            module.poly_long_div()
        elif module.struc_method in ["khatwani", "sobhy"]:
            logger.debug("Using continued fraction methods for '%s'", module.label)
            module.mpfr_foster_impedance()
            module.j_fraction_methods()
        elif module.struc_method == "boor_golub":
            logger.debug("Using Boor-Golub method for '%s'", module.label)
            module.boor_golub()
        elif module.struc_method == "lanczos":
            logger.debug("Using Lanczos method for '%s'", module.label)
            module.lanczos()

    module.data_handlers.add("structure")

    logger.info(
        "Structure function complete for '%s'; total resistance: %.2f K/W",
        module.label,
        module.int_cau_res[-1],
    )


def run_standard_graph(
    module: StructureFunction,
    deconvolve: Callable[[ImpedanceStage], None] = run_deconvolution,
    convert: Callable[[SpectrumStage], None] = run_cauer_conversion,
) -> ImpedanceStage:
    """Run ingest, followed by the spectrum and structure stages as requested."""
    if TYPE_CHECKING:
        module.perf_monitor = cast(PerformanceMonitor, module.perf_monitor)
    logger.debug("Computing impedance for '%s'", module.label)
    with module.perf_monitor.section("make_z"):
        module.make_z()
    module.data_handlers.add("impedance")

    if TYPE_CHECKING:
        module = cast(ImpedanceStage, module)
    if module.only_make_z:
        return module

    spectrum = identify_spectrum(module, deconvolve)
    if spectrum.calc_struc:
        convert(spectrum)
    return spectrum


def identify_spectrum(
    trace: ImpedanceStage, deconvolve: Callable[[ImpedanceStage], None],
) -> SpectrumStage:
    """Identify the spectrum and Foster ladder from the ingested trace."""
    if TYPE_CHECKING:
        trace.perf_monitor = cast(PerformanceMonitor, trace.perf_monitor)
    deconvolve(trace)

    logger.debug("Synthesizing Foster network for '%s'", trace.label)
    with trace.perf_monitor.section("foster_network"):
        trace.foster_network()

    if TYPE_CHECKING:
        trace = cast(SpectrumStage, trace)
    return trace

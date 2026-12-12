"""Core implementation of PyRth's structure-function pipeline.

This module hosts the glue that turns raw temperature/voltage/impedance
measurements into structure functions and equivalent Foster/Cauer ladders.
It orchestrates ingest, deconvolution, spectrum conditioning, and the
conversion algorithms described throughout the theory docs.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, TYPE_CHECKING, cast
import gmpy2 as gp
import numpy as np
import numpy.fft as fftpack
import numpy.polynomial.polynomial as poly

from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import r2_score

from . import transient_defaults as dbase
from .identification.dispatch import fit_direct
from .identification.network import IdentifiedNetwork
from .identification.derivative import DerivativeResult, differentiate
from .identification.ridge import StepSelection
from .identification.response import check_trace, foster_response
from .identification.smoothing import Smoother, covariance_lowess, monotone_spline

if TYPE_CHECKING:
    from typing import Literal

    from .utils.perf_monitor import PerformanceMonitor
    from gmpy2 import mpfr
    from numpy.typing import NDArray
    from ._estimator_strategies import LogResponse
    from ._kernel_types import RealArray as Array, ComplexArray, OptimizeResult, eng, flt, mpu, utl
else:
    from . import transient_filter_functions as flt
    from .utils import transient_utils as utl
    from . import transient_mpfr_utils as mpu
    from . import transient_engine as eng

logger = logging.getLogger("PyRthLogger")


class StructureFunction(dbase.StructureParameters):
    """Orchestrates the end-to-end structure-function identification flow.

    The instance holds the merged evaluation parameters, ingests measurements,
    runs the selected deconvolution method, and emits the Foster/Cauer ladders
    that power PyRth's exporters.  Each method advances the pipeline by one
    conceptual stage.
    """

    if TYPE_CHECKING:
        _identification_workspace: StructureFunction
        _identified_response: LogResponse
        _preserve_registration: bool
        back_imp: Array
        back_imp_deriv: Array
        bins: Array
        boot_deriv_av: Array
        boot_deriv_perc_l: Array
        boot_deriv_perc_u: Array
        boot_deriv_time: Array
        boot_spectrum_time: Array
        boot_imp_av: Array
        boot_imp_perc_l: Array
        boot_imp_perc_u: Array
        boot_imp_time: Array
        boot_results_deriv: Array
        boot_results_imp: Array
        boot_results_struc_cap: list[Array | Literal[0]]
        boot_results_struc_res: list[Array | Literal[0]]
        boot_results_sum_timeconst: Array
        boot_results_timeconst: Array
        boot_struc_cap_av: Array
        boot_struc_cap_perc_l: Array
        boot_struc_cap_perc_u: Array
        boot_struc_res_fine: Array
        boot_sum_time_spec_av: Array
        boot_sum_time_spec_perc_l: Array
        boot_sum_time_spec_perc_u: Array
        boot_time_spec_av: Array
        boot_time_spec_perc_l: Array
        boot_time_spec_perc_u: Array
        cau_cap_opt: Array
        cau_res_opt: Array
        fin_cap: Array
        fin_cap_diff: Array
        fin_res: Array
        fin_res_diff: Array
        optimization_result: OptimizeResult
        gauss_curve: Array
        hist: Array
        impulse_response_int: Array
        init_opt_imp_cap: Array
        init_opt_imp_cap_diff: Array
        init_opt_imp_res: Array
        init_opt_imp_res_diff: Array
        init_opt_struc_cap: Array
        init_opt_struc_res: Array
        init_theo_imp_deriv: Array
        init_theo_impedance: Array
        init_theo_time_const: Array
        lin_time: Array
        lin_time_pos: Array
        mod_key_display_name: str
        mod_value_list: list[object]
        opt_imp: Array
        opt_log_time: Array
        power_function: Array
        power_function_int: Array
        power_t: Array
        predicted_temperature: Array
        reference_impulse_response: Array
        reference_time: Array
        stored_early_zth: float
        structure_comparison: Array
        theo_diff_struc: Array
        theo_imp_deriv: Array
        theo_impedance: Array
        theo_int_cau_cap: Array
        theo_int_cau_res: Array
        theo_log_time: Array
        theo_time_const: Array
        time_const_comparison: Array
        total_resist_diff: Array

    _profile_bootstrap_ridge_level: bool = False

    def __init__(self, params: dbase.StructureParameters | Mapping[str, Any]):
        # type: (...) -> None
        """Copy/validate parameters and program the MPFR precision context.

        Parameters can be provided as a ``StructureParameters`` dataclass (copied
        to keep the caller immutable) or as a plain mapping that is merged with
        defaults via ``validate_and_merge_defaults``.  After the configuration is
        frozen, the constructor validates ``precision`` and sets gmpy2's MPFR
        context so that all downstream arbitrary-precision algorithms share the
        same numerical budget.
        """

        if isinstance(params, dbase.StructureParameters):
            param_instance = dbase.copy_parameters(params)
        else:
            param_instance = dbase.validate_and_merge_defaults(params, None)

        super().__init__(**dbase.parameters_to_dict(param_instance))

        self.io_manager: object | None = None
        self.step_offset = 0.0
        self._native_network: IdentifiedNetwork | None = None
        self.step_fit_choice: str | None = None
        self.taper_radius_ratio: float | None = None
        self.step_fit_converged: bool | None = None
        self.step_fit_evaluations: int | None = None
        self.structure_source: str | None = None
        self.step_selection: StepSelection | None = None
        self.selected_deconv_mode = self.deconv_mode
        self.selected_derivative_method = self.derivative_method
        self._step_smoother: Smoother | None = None
        self._response_log_time: Array | None = None

        self.data_handlers: set[str] = set()

        self.data_header: list[NDArray[np.str_]] | None = None
        self.data_pwr: list[list[str]] | None = None
        self.data_tco: Array | None = None
        self.t3_lsb: float | None = None
        self.t3_uref: float | None = None
        self.t3_kfac: Array | None = None

        # placeholders for attributes populated during pipeline steps
        self.time: Array | None = None
        self.time_raw: Array | None = None
        self.impedance: Array | None = None
        self.temperature: Array | None = None
        self.temp_raw: Array | None = None
        self.voltage: Array | None = None
        self.log_time: Array | None = None
        self.log_time_pad: Array | None = None
        self.log_time_interp: Array | None = None
        self.log_time_delta: float | None = None
        self.imp_deriv_interp: Array | None = None
        self.bz_curve = np.array([])
        self.imp_smooth: Array | None = None
        self.imp_smooth_full: Array | None = None
        self.time_spec: Array | None = None
        self.sum_time_spec: Array | None = None
        self.deconv_t: ComplexArray | None = None
        self.fft_idi: ComplexArray | None = None
        self.fft_idi_pegrm: Array | None = None
        self.fft_wgt: ComplexArray | None = None
        self.fft_freq: Array | None = None
        self.fft_wgt_freq: Array | None = None
        self.pad_time_size = 0
        self.lower_fit_index: np.intp | None = None
        self.upper_fit_index: np.intp | None = None
        self.expl_ft_prm: Array | None = None
        self.trans_weight: Array | None = None
        self.current_filter: Array | None = None
        self.therm_resist_fost: Array | None = None
        self.therm_capa_fost: Array | None = None
        self.perf_monitor: PerformanceMonitor | None = None
        self.save_perf = False
        self.look_at_perf = False
        self.crop_time_spec = np.array([])
        self.crop_log_time = np.array([])
        self.cau_res = np.array([])
        self.cau_cap = np.array([])
        self.int_cau_res = np.array([])
        self.int_cau_cap = np.array([])
        self.diff_struc = np.array([])
        self.mpfr_resist_fost: list[mpfr] | None = None
        self.mpfr_capa_fost: list[mpfr] | None = None
        self.mpfr_z_num: list[mpfr] | None = None
        self.mpfr_z_denom: list[mpfr] | None = None

        if not isinstance(self.precision, int) or self.precision <= 0:
            raise ValueError(
                f"Parameter 'precision' must be a positive integer, got {self.precision}"
            )

        gp.get_context().precision = self.precision  # pylint: disable=no-member

    def read_t3ster(self, f):
        # type: (Iterable[str]) -> None
        """Read the three T3Ster companion files and derive instrument meta-data.

        The raw files contain digitized temperatures, power calibration, and
        thermo-coefficient (TCO) tables.  This helper parses all of them,
        computes the LSB/UREF conversion constants, and prepares the polynomial
        TCO fit so that ``make_z_t3ster`` can immediately convert samples to
        absolute temperatures.
        The newer T3Ster SI series uses a proprietary file format and is
        no longer ingestible by PyRth, so this path only works with older
        instruments that still export the legacy companion files.
        """
        if TYPE_CHECKING:
            self.infile = cast(str, self.infile)
            self.infile_pwr = cast(str, self.infile_pwr)
            self.infile_tco = cast(str, self.infile_tco)
        self.data_header = [np.array(line.strip().split(" ")) for line in f]
        self.data = np.loadtxt(self.infile, delimiter=" ", skiprows=7)
        self.data_pwr = [
            [block.strip() for block in line.split("=")]
            for line in open(self.infile_pwr, encoding="utf-8")
        ]
        self.data_tco = np.loadtxt(self.infile_tco, delimiter="\t", skiprows=7)
        # Some files omit the power entry. The ingest path owns the resulting value.
        self.power_step = next(  # type: ignore[assignment]
            (
                float(arr[1])
                for arr in self.data_pwr
                if arr[0] in ["Power", "POWERSTEP"]
            ),
            None,
        )
        self.t3_lsb = float(self.data_header[6][1])
        self.t3_uref = float(self.data_header[8][1])
        self.t3_kfac = poly.polyfit(
            self.data_tco[:, 0], self.data_tco[:, 1], self.kfac_fit_deg
        )

    def make_z(self):
        # type: () -> None
        """Front-end dispatcher that converts the chosen input into Zth.

        Depending on ``input_mode`` this method routes to the appropriate
        ingestion helper (T3Ster, raw temperature, voltage+calibration, or
        direct impedance).  It enforces basic shape/length checks, flags which
        exporters should run, and ends by populating ``self.time``,
        ``self.impedance``, and the logarithmic time axis shared by every
        downstream deconvolution algorithm.
        """
        valid_input_modes = ["t3ster", "temp", "volt", "impedance"]

        if self.input_mode not in valid_input_modes:
            raise ValueError(
                f"Conversion mode '{self.input_mode}' not recognised. Valid options are: {valid_input_modes}"
            )

        if self.input_mode != "t3ster":
            if self.data is None:
                raise ValueError("Data has not been given.")

            self.data = np.array(self.data)

            if self.data.shape[1] != 2:
                raise ValueError("Data has to have two columns. Maybe transpose?")

            min_data_length = 100
            if self.data.shape[0] < min_data_length:
                logger.warning(
                    f"Data length ({self.data.shape[0]}) is shorter than "
                    f"recommended minimum ({min_data_length} points). "
                    "Results may be unreliable."
                )

        if self.input_mode in ["volt", "t3ster"]:
            self.data_handlers.add("volt")
        if self.input_mode != "impedance":
            self.data_handlers.add("temp")

        if self.input_mode == "t3ster":
            self.make_z_t3ster()
        elif self.input_mode in ["temp", "volt"]:
            self._process_temp_volt_data()
        elif self.input_mode == "impedance":
            if TYPE_CHECKING:
                self.data = cast(Array, self.data)
            self.time = self.data[:, 0]
            self.impedance = self.data[:, 1]
            logger.info("taking impedance data directly from data array")

        if TYPE_CHECKING:
            # Successful ingest normally publishes both axes. Out-of-order
            # direct calls keep their existing NumPy/Python error paths.
            self.time = cast(Array, self.time)
            self.impedance = cast(Array, self.impedance)
        self.log_time = np.log(self.time)
        if hasattr(self, "stored_early_zth"):
            current_early_zth = utl.get_early_zth(self)
            # Integer impedance data reaches NumPy's in-place cast rules.
            self.impedance *= self.stored_early_zth / current_early_zth  # type: ignore[arg-type]

    def _process_temp_volt_data(self):
        # type: () -> None
        """Convert raw temperature/voltage traces into an impedance step.

        This path is used for lab data that already comes as temperature or
        voltage samples.  It optionally extrapolates the pre-heating tail,
        applies user-requested data cuts, estimates the reference temperature
        ``t_null``, and calls ``tmp_to_z`` so later stages see the same Zth
        representation produced by the T3Ster flow.
        """
        if self.input_mode == "volt" and self.calib is None:
            raise ValueError("Calibration data is required for voltage conversion")

        if TYPE_CHECKING:
            self.data = cast(Array, self.data)
        if self.input_mode == "volt":
            self.voltage = self.data[:, 1]
            self.temp_raw = utl.volt_to_temp(
                self.voltage, self.calib, self.kfac_fit_deg
            )
        else:
            self.temp_raw = self.data[:, 1]

        self.time_raw = self.data[:, 0]

        if self.extrapolate:
            self.data_handlers.add("extrpl")

            if self.lower_fit_limit is None or self.upper_fit_limit is None:
                raise ValueError(
                    "Extrapolation requires 'lower_fit_limit' and 'upper_fit_limit' to be set"
                )

            self.lower_fit_index = np.searchsorted(self.time_raw, self.lower_fit_limit)
            self.upper_fit_index = np.searchsorted(self.time_raw, self.upper_fit_limit)

            self.time, self.temperature, self.expl_ft_prm, t_null = (
                utl.extrapolate_temperature(
                    self.time_raw,
                    self.temp_raw,
                    self.lower_fit_index,
                    self.upper_fit_index,
                )
            )

        else:
            start_idx = max(0, self.data_cut_lower)
            end_idx = min(len(self.time_raw), self.data_cut_upper)

            if start_idx > 0:
                time_zero = self.time_raw[start_idx - 1]
            else:
                time_zero = 0.0

            self.time = self.time_raw[start_idx:end_idx] - time_zero

            self.temperature = self.temp_raw[start_idx:end_idx]

            t0_start = max(0, self.temp_0_avg_range[0])
            t0_end = min(len(self.temp_raw), self.temp_0_avg_range[1])
            t_null = np.mean(self.temp_raw[t0_start:t0_end])

        self.impedance = utl.tmp_to_z(
            self.temperature,
            t_null,
            self.power_step,
            self.optical_power,
            self.power_scale_factor,
            is_heating=self.is_heating,
        )

    def make_z_t3ster(self):
        # type: () -> None
        """Convert a T3Ster recording to temperature, then to Zth.

        Uses ``read_t3ster`` outputs plus the calibrated k-factor polynomial to
        reconstruct temperature from digitized voltages, determines the fit
        window for extrapolation, and produces the impedance step response that
        drives deconvolution.
        """

        if TYPE_CHECKING:
            self.infile = cast(str, self.infile)
        with open(self.infile, encoding="utf-8") as f:
            self.read_t3ster(f)

        if TYPE_CHECKING:
            self.data = cast(Array, self.data)
            self.t3_lsb = cast(float, self.t3_lsb)
            self.t3_uref = cast(float, self.t3_uref)
            self.t3_kfac = cast(Array, self.t3_kfac)
            self.data_tco = cast(Array, self.data_tco)
        fnzi = utl.first_nonzero_index(self.data[:, 0])
        dig = self.data[fnzi:, 1]
        if self.kfac_fit_deg == 1:
            self.temp_raw, self.voltage = utl.volt_to_temp_t3ster(
                dig, self.t3_lsb, self.t3_uref, self.t3_kfac
            )
        elif self.kfac_fit_deg == 2:
            extrapol_limit = 20  # only allow extrapolation for 20 K beyond the range of the calibration
            span = (
                np.min(self.data_tco[:, 0]) - extrapol_limit,
                np.max(self.data_tco[:, 0]) + extrapol_limit,
            )
            self.temp_raw, self.voltage = utl.volt_to_temp_t3ster(
                dig, self.t3_lsb, self.t3_uref, self.t3_kfac, span=span
            )
        else:
            raise ValueError("kfac_fit_deg has to be 1 or 2")

        self.time_raw = self.data[fnzi:, 0] * 1e-6

        if TYPE_CHECKING:
            self.lower_fit_limit = cast(float, self.lower_fit_limit)
            self.upper_fit_limit = cast(float, self.upper_fit_limit)
        self.lower_fit_index = np.searchsorted(self.time_raw, self.lower_fit_limit)
        self.upper_fit_index = np.searchsorted(self.time_raw, self.upper_fit_limit)

        if self.extrapolate:
            self.data_handlers.add("extrpl")
            self.time, self.temperature, self.expl_ft_prm, t_null = (
                utl.extrapolate_temperature(
                    self.time_raw,
                    self.temp_raw,
                    self.lower_fit_index,
                    self.upper_fit_index,
                )
            )
            self.impedance = utl.tmp_to_z(
                self.temperature,
                t_null,
                self.power_step,
                self.optical_power,
                self.power_scale_factor,
                is_heating=self.is_heating,
            )

        else:
            self.lower_fit_index = np.searchsorted(self.time_raw, self.lower_fit_limit)
            self.upper_fit_index = np.searchsorted(self.time_raw, self.upper_fit_limit)
            t_null = np.average(self.temp_raw[self.lower_fit_index : self.upper_fit_index])
            self.impedance = utl.tmp_to_z(
                self.temp_raw,
                t_null,
                self.power_step,
                self.optical_power,
                self.power_scale_factor,
                is_heating=self.is_heating,
            )

    def make_z_volt(self):
        # type: () -> None
        """Convert voltage-only datasets into Zth using the stored calibration.

        This predates the modern ``make_z`` dispatcher but remains useful for
        quick experiments where voltages are already loaded into ``self.data``.
        """

        if self.calib is None:
            raise ValueError(
                "Calibration data is missing. Calibration data is needed for the conversion from voltage to temperature."
            )

        if TYPE_CHECKING:
            self.data = cast(Array, self.data)
        self.temperature = utl.volt_to_temp(
            self.data[:, 1], self.calib, self.kfac_fit_deg
        )
        self.impedance = utl.tmp_to_z(
            self.temperature,
            self.temperature[0],
            self.power_step,
            self.optical_power,
            self.power_scale_factor,
            is_heating=self.is_heating,
        )
        self.time = self.data[1:, 0] - self.data[0, 0]

    def z_fit_deriv(self):
        # type: () -> None
        """Smooth the impedance step and compute its logarithmic derivative.

        This wraps ``eng.derivative`` which performs adaptive windowed
        smoothing, padding, and interpolation to obtain a stable derivative
        over logarithmic time.  The derivative is the common starting point
        for FFT and Bayesian deconvolution, so a failure here usually means
        the heating/cooling direction was swapped or the data is degenerate.
        """

        if TYPE_CHECKING:
            self.impedance = cast(Array, self.impedance)
            self.log_time = cast(Array, self.log_time)
        method = self.selected_derivative_method
        if method in ("covariance_lowess", "monotone_spline"):
            self._step_smoother = (
                covariance_lowess(self.log_time, self.impedance, self.smooth_derivative_endpoints)
                if method == "covariance_lowess" else monotone_spline(self.log_time, self.impedance)
            )
            result = self._smoother_grid(self._step_smoother)
        elif method in ("auto", "lowess_sure"):
            check_trace(self.log_time, self.impedance, 4)
            support = self.lowess_minimum_support
            if isinstance(support, bool) or not isinstance(support, (int, np.integer)) or support < 4:
                raise ValueError("lowess_minimum_support must be an integer of at least four.")
            result = differentiate(
                self.impedance, self.log_time, self.log_time_size, support,
                self.expected_var, self.pad_factor_pre, self.pad_factor_after,
            )
        elif method in ("legacy", "tuned_lowess_sure"):
            raise ValueError(f"derivative_method={method!r} was removed. Use 'lowess_sure'.")
        else:
            raise ValueError(f"Unknown derivative_method: {method!r}.")

        self.imp_smooth = result.smooth_impedance
        self.imp_deriv_interp = result.log_derivative
        self.log_time_interp = result.interpolated_log_time
        self.imp_smooth_full = result.measured_grid_smooth_impedance
        self.log_time_pad = result.padded_log_time
        self.log_time_delta = result.log_time_step
        self.pad_time_size = np.size(self.log_time_pad)

        if not np.any(self.imp_deriv_interp):
            raise ValueError(
                "Impedance derivative is empty or contains all zeros. Maybe  heating / cooling transient interchanged?"
            )

        self._update_bz_curve()

    def _smoother_grid(self, predictor: Smoother) -> DerivativeResult:
        x = cast("Array", self.log_time)
        n = self.log_time_size
        if n < 2:
            raise ValueError("log_time_size must be at least 2 for step smoothing.")
        grid = np.linspace(x[0], x[-1], n + 1)[:-1]
        delta = (x[-1] - x[0]) / n
        before = int(n * self.pad_factor_pre)
        after = int(n * self.pad_factor_after)
        level, slope = predictor(grid)
        native, _ = predictor(x)
        domain = x[0] + np.arange(-before, n + after) * delta
        positive = np.pad(np.maximum(slope, 0), (before, after))
        return DerivativeResult(level, positive, grid, native, domain, delta)

    @property
    def native_response_axis(self) -> Array | None:
        return self._response_log_time

    @property
    def response_log_time(self) -> Array:
        """Grid of the response, which can differ from the spectral grid."""
        native: Array | None = getattr(self, "_response_log_time", None)
        return native if native is not None else cast("Array", self.log_time_pad)

    def z_fit_direct(self, mode: str) -> None:
        """Fit native measurements and publish an atomic Foster spectrum."""
        x, y = cast("Array", self.log_time), cast("Array", self.impedance)
        result = fit_direct(
            mode, cast("Array", self.time), x, y,
            penalty=self.ridge_penalty, weighted=self.ridge_observability_weighted,
            profile_level=self.input_mode != "impedance" or self._profile_bootstrap_ridge_level,
            compact_order=self.compact_order,
        )
        self._native_network = result.network
        self.step_fit_choice = result.network.choice if result.network is not None else mode
        self.taper_radius_ratio = result.network.taper_radius_ratio if result.network is not None else None
        self.step_selection = result.selection
        if result.selection is not None:
            self.ridge_penalty = result.selection.penalty
        fit = result.spectrum
        self.step_offset = fit.offset
        self.step_fit_evaluations = fit.evaluations
        self.step_fit_converged = fit.converged
        self.step_fit_seed_grid_size = fit.seed_grid_size
        self.log_time_pad = fit.log_tau
        self.pad_time_size = len(fit.log_tau)
        self.time_spec = fit.resistance
        self.sum_time_spec = np.cumsum(fit.resistance)
        grid = np.linspace(x[0], x[-1], max(self.log_time_size, 2))
        self._response_log_time = self.log_time_interp = grid
        level, self.imp_deriv_interp = foster_response(grid, fit.log_tau, fit.resistance)
        self.imp_smooth = level + fit.offset
        self.imp_smooth_full = foster_response(x, fit.log_tau, fit.resistance)[0] + fit.offset
        self._update_bz_curve()

    @property
    def total_resistance(self) -> float:
        """Steady-state resistance of the retained passive network, in K/W."""
        if self.therm_resist_fost is None:
            raise ValueError("Calculate a Foster spectrum before requesting total resistance.")
        return float(np.sum(self.therm_resist_fost))

    @property
    def reconstruction_rmse(self) -> float:
        """RMS difference between the fitted step and supplied levels, in K/W."""
        fitted, _ = self.predict_step(cast("Array", self.time))
        return float(np.sqrt(np.mean((fitted - cast("Array", self.impedance)) ** 2)))

    def use_native_structure(self) -> bool:
        """Publish the originally fitted ladder, without a second inversion."""
        network = self._native_network
        if network is None or network.resistance is None or network.capacitance is None:
            return False
        self.cau_res = network.resistance
        self.cau_cap = network.capacitance
        self._finalize_cauer()
        return True

    def predict_step(self, time: Array, *, native: bool = False) -> tuple[Array, Array]:
        """Evaluate the fitted impedance and dZ/dln(t) at positive query times.

        By default this evaluates the retained Foster response and adds the
        measurement level if the fitter estimated one. With native=True a
        local smoother, when present, is evaluated before spectral inversion.
        """
        query = np.asarray(time, dtype=float)
        if query.ndim != 1 or not np.isfinite(query).all() or np.any(query <= 0):
            raise ValueError("Step query times must be a finite positive vector.")
        log_query = np.log(query)
        smoother: Smoother | None = getattr(self, "_step_smoother", None)
        if native and smoother is not None:
            return smoother(log_query)
        if getattr(self, "crop_log_time", None) is None or self.therm_resist_fost is None:
            raise ValueError("Calculate a Foster spectrum before predicting a step.")
        level, slope = foster_response(log_query, self.crop_log_time, self.therm_resist_fost)
        return level + getattr(self, "step_offset", 0.0), slope

    def _update_bz_curve(self):
        # type: () -> None
        """Compute the B(z) signature as log of the derivative magnitude."""

        if self.imp_deriv_interp is None:
            self.bz_curve = np.array([])
            return

        deriv_abs = np.abs(self.imp_deriv_interp)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.bz_curve = np.where(deriv_abs > 0.0, np.log(deriv_abs), np.nan)

    @utl.timer_decorator
    def z_fit_lasso(self):
        # type: () -> None
        """Recover the time-constant spectrum via non-negative LASSO.

        Unlike FFT/Bayesian paths this method works directly in the impedance
        domain.  It constructs a design matrix of exponential responses, then
        solves an L1-regularised least-squares problem (with optional
        cross-validation or adaptive Bayesian weights) to produce a sparse
        spectrum.  The resulting ``time_spec`` feeds the same Foster/Cauer
        converters as every other deconvolution strategy.
        """
        if TYPE_CHECKING:
            self.impedance = cast(Array, self.impedance)
            self.time = cast(Array, self.time)
            self.log_time_pad = cast(Array, self.log_time_pad)
            self.time_spec = cast(Array, self.time_spec)
            self.log_time = cast(Array, self.log_time)
        if not np.any(self.impedance > 0):
            logger.error("z_fit_lasso: impedance must contain positive values")
            logger.error(f"Impedance: {self.impedance}")
            raise ValueError("z_fit_lasso: impedance must contain positive values")

        time = self.time.flatten()

        if self.deconv_mode == "lasso":
            tau_min = 0.5 * np.diff(time).min()
            tau_max = 1 * time.max()
            grid_size = self.log_time_size
            tau_grid = np.logspace(np.log10(tau_min), np.log10(tau_max), grid_size)

        elif self.deconv_mode == "adaptive_lasso":
            tau_grid = np.exp(self.log_time_pad.flatten())
        else:
            raise ValueError(
                f"z_fit_lasso: deconv_mode '{self.deconv_mode}' not recognised"
            )

        warm_start = self.deconv_mode == "adaptive_lasso"

        phi_unnormalized = 1.0 - np.exp(-time[:, None] / tau_grid[None, :])

        phi_norms = np.linalg.norm(phi_unnormalized, axis=0, keepdims=True)

        phi_norms[phi_norms == 0] = 1.0
        phi = phi_unnormalized / phi_norms

        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        if debug_enabled:
            logger.debug("Condition number of unnormalized phi: %.4e", np.linalg.cond(phi_unnormalized))
            logger.debug("Condition number of phi: %.4e", np.linalg.cond(phi))

        if self.deconv_mode == "adaptive_lasso":
            epsilon = 1e-6
            gamma = 0.8
            weights = 1.0 / (np.abs(self.time_spec) + epsilon) ** gamma

            weights = np.clip(weights, 0.05, 20.0)

            phi = phi / weights[None, :]

            if debug_enabled:
                logger.debug("Condition number of weighted phi: %.4e", np.linalg.cond(phi))

        lasso: Lasso | LassoCV
        if hasattr(self, "lasso_cv_folds") and self.lasso_cv_folds > 1:
            logger.debug(
                f"Performing Lasso with Cross-Validation (folds={self.lasso_cv_folds})..."
            )
            lasso = LassoCV(
                alphas=self.lasso_alpha,
                cv=self.lasso_cv_folds,
                positive=True,
                fit_intercept=False,
                max_iter=self.lasso_max_iter,
                tol=self.lasso_tol,
                n_jobs=-1,
                verbose=False,
                selection=self.lasso_selection,
                precompute=self.lasso_precompute,
            )
        else:
            if not isinstance(self.lasso_alpha, (int, float)):
                raise TypeError(
                    f"When not using CV, lasso_alpha must be a number, but got {type(self.lasso_alpha)}"
                )
            logger.debug(f"Performing Lasso with fixed alpha={self.lasso_alpha}...")
            lasso = Lasso(
                alpha=self.lasso_alpha,
                positive=True,
                fit_intercept=False,
                max_iter=self.lasso_max_iter,
                tol=self.lasso_tol,
                selection=self.lasso_selection,
                precompute=self.lasso_precompute,
                warm_start=warm_start,
            )

        if self.deconv_mode == "adaptive_lasso" and self.lasso_cv_folds > 1:
            lasso.coef_ = self.time_spec.copy()

        lasso.fit(phi, self.impedance.ravel())
        a_hat_normalized = lasso.coef_

        if self.deconv_mode == "adaptive_lasso":
            a_hat = a_hat_normalized / (phi_norms.flatten() * weights)
        else:
            a_hat = a_hat_normalized / phi_norms.flatten()

        y_fit_unnormalized = (phi_unnormalized @ a_hat).ravel()
        sigma_hat = np.sqrt(
            ((self.impedance.ravel() - y_fit_unnormalized) ** 2).mean()
        )

        r2 = r2_score(self.impedance.ravel(), y_fit_unnormalized)

        r_th_model = np.sum(a_hat)

        if hasattr(lasso, "alpha_"):
            used_alpha = lasso.alpha_
        else:
            used_alpha = lasso.alpha

        active_components = np.count_nonzero(a_hat > 0)
        logger.info(
            "Lasso results (mode=%s): R_meas=%.4f, R_model=%.4f, alpha=%.2e, RMSE=%.4f, R2=%.4f, active=%d",
            self.deconv_mode,
            self.impedance[-1],
            r_th_model,
            used_alpha,
            sigma_hat,
            r2,
            active_components,
        )

        if not np.any(a_hat > 0):
            raise ValueError(
                "z_fit_lasso: time constant spectrum is empty (no active Lasso components)"
            )

        self.time_spec = a_hat.flatten()
        self.sum_time_spec = np.cumsum(self.time_spec)

        if self.deconv_mode == "lasso":
            self.log_time_pad = np.log(tau_grid.copy())
            self.log_time_interp = self.log_time.copy()
            self.imp_smooth = y_fit_unnormalized.flatten()
            self.imp_smooth_full = y_fit_unnormalized.flatten()
            self.pad_time_size = np.size(self.log_time_pad)

            active = a_hat > 0.0
            _, self.imp_deriv_interp = foster_response(
                self.log_time_pad, self.log_time_pad[active], a_hat[active]
            )
            self._update_bz_curve()

    def fft_signal(self):
        # type: () -> None
        """Transform the impedance derivative into the frequency domain.

        Computes the FFT of ``imp_deriv_interp`` (the smoothed derivative) and
        stores the periodogram and frequency grid so that ``fft_time_spec`` can
        perform a frequency-domain deconvolution with the selected window.
        """
        if TYPE_CHECKING:
            self.imp_deriv_interp = cast(Array, self.imp_deriv_interp)
            self.log_time_delta = cast(float, self.log_time_delta)
        self.fft_idi = fftpack.fft(self.imp_deriv_interp)
        self.fft_idi_pegrm = np.abs(self.fft_idi * self.log_time_delta) ** 2

        self.fft_freq = fftpack.fftfreq(self.pad_time_size, self.log_time_delta)

    def fft_weight(self):
        # type: () -> None
        """Transform the thermal kernel sampled at signed circular lags."""
        if TYPE_CHECKING:
            self.log_time_delta = cast(float, self.log_time_delta)
            self.fft_freq = cast(Array, self.fft_freq)
        lags = np.arange(self.pad_time_size)
        first_negative = (self.pad_time_size + 1) // 2
        lags[first_negative:] -= self.pad_time_size
        self.trans_weight = utl.weight_z(lags * self.log_time_delta)
        self.fft_wgt = fftpack.fft(self.trans_weight) * self.log_time_delta
        self.fft_wgt_freq = fftpack.fftfreq(self.pad_time_size, self.log_time_delta)

        if not np.array_equal(self.fft_freq, self.fft_wgt_freq):
            raise ValueError("Frequency ranges do not match up, check fouriertransform")

    def fft_time_spec(self):
        # type: () -> None
        """Divide spectrum by the kernel and apply the requested filter.

        After the derivative and kernel are in the frequency domain this step
        performs the actual deconvolution, multiplies by the chosen window, and
        inverse-transforms back to logarithmic time to obtain ``time_spec`` and
        its cumulative sum.
        """

        if TYPE_CHECKING:
            self.fft_freq = cast(Array, self.fft_freq)
            self.fft_idi = cast(ComplexArray, self.fft_idi)
            self.fft_wgt = cast(ComplexArray, self.fft_wgt)
            self.log_time_delta = cast(float, self.log_time_delta)
        self.current_filter = flt.give_current_filter(
            self.filter_name, self.fft_freq, self.filter_range, self.filter_parameter
        )
        self.deconv_t = np.zeros_like(self.fft_idi)
        np.divide(self.fft_idi, self.fft_wgt, out=self.deconv_t, where=self.current_filter != 0.0)
        self.deconv_t *= self.current_filter
        self.time_spec = np.real(fftpack.ifft(self.deconv_t))

        self.time_spec *= self.log_time_delta

        self.sum_time_spec = np.cumsum(self.time_spec)

    @utl.timer_decorator
    def perform_bayesian_deconvolution(self):
        # type: () -> None
        """Run the iterative Bayesian solver described in the theory chapter.

        Use the configured backend for the forward and adjoint products on
        the padded log-time grid. Integrate the resulting bin masses for the
        later network synthesis steps.
        """
        if TYPE_CHECKING:
            self.log_time_pad = cast(Array, self.log_time_pad)
            self.imp_deriv_interp = cast(Array, self.imp_deriv_interp)
            self.log_time_delta = cast(float, self.log_time_delta)
        self.time_spec = eng.solve_bayesian(
            self.log_time_pad, self.imp_deriv_interp, self.bay_steps, self.bay_solver
        )

        self.time_spec *= self.log_time_delta

        self.sum_time_spec = np.cumsum(self.time_spec)


    def foster_network(self):
        # type: () -> None
        """Convert the time-constant spectrum into parallel Foster branches.

        Removes padded zeros, optionally oversamples the spectrum, culls tiny
        entries, and creates the resistance/capacitance arrays that represent
        each Foster branch.  These values are the shared starting point for the
        MPFR-based rational reconstruction and every Foster→Cauer converter.
        """

        if TYPE_CHECKING:
            self.log_time_pad = cast(Array, self.log_time_pad)
            self.time_spec = cast(Array, self.time_spec)
        sample_count = len(self.log_time_pad)
        refined_count = round(sample_count * self.timespec_interpolate_factor)
        int_log_time: Array
        int_time_spec: Array
        if refined_count > sample_count and getattr(self, "_response_log_time", None) is None:
            int_log_time = np.linspace(
                self.log_time_pad[0], self.log_time_pad[-1], refined_count
            )
            # Interpolate on the physical log-time grid, then conserve the
            # total positive resistance before applying the branch cutoff.
            int_time_spec = np.interp(
                int_log_time, self.log_time_pad, self.time_spec
            )
            int_time_spec = np.maximum(int_time_spec, 0.0)
            old_mass = np.sum(np.maximum(self.time_spec, 0.0))
            new_mass = np.sum(int_time_spec)
            if new_mass > 0.0:
                int_time_spec *= old_mass / new_mass
        else:
            int_log_time = self.log_time_pad.copy()
            int_time_spec = self.time_spec.copy()

        # A fitted network already has physical atoms. Dropping small
        # residues here would change the network used by predict_step.
        if getattr(self, "_native_network", None) is not None:
            where = np.where(int_time_spec > 0)
        else:
            where = np.where(int_time_spec >= 1e-10)
        self.crop_time_spec = int_time_spec[where]
        self.crop_log_time = int_log_time[where]

        if self.crop_time_spec.size == 0 and (self.calc_struc or self.native_response_axis is None):
            raise ValueError("Time constant spectrum is empty after filtering.")

        self.therm_resist_fost = self.crop_time_spec
        self.therm_capa_fost = np.exp(self.crop_log_time) / self.therm_resist_fost

    def mpfr_foster_impedance(self):
        # type: () -> None
        """Lift the Foster ladder into arbitrary precision and build Z(s).

        Stores MPFR copies of the Foster elements and calls
        ``transient_mpfr_utils.make_z_s`` to obtain the numerator/denominator
        polynomials of the driving-point impedance.  The MPFR representation
        keeps the subsequent Euclidean conversions numerically stable even for
        ladders with dozens of elements.
        """
        (
            self.mpfr_resist_fost,
            self.mpfr_capa_fost,
            self.mpfr_z_num,
            self.mpfr_z_denom,
        ) = mpu.build_mpfr_foster_impedance(self.therm_resist_fost, self.therm_capa_fost)

    def poly_long_div(self):
        # type: () -> None
        """Classical Euclidean Foster→Cauer conversion with MPFR arithmetic."""

        self.cau_res, self.cau_cap = mpu.poly_long_division_to_cauer(
            self.mpfr_z_num, self.mpfr_z_denom
        )

        self._finalize_cauer()

    def boor_golub(self):
        # type: () -> None
        """Execute the Boor–Golub continued-fraction algorithm in MPFR space."""

        if self.mpfr_resist_fost is None:
            self.mpfr_resist_fost, self.mpfr_capa_fost = mpu.lift_foster_elements(
                self.therm_resist_fost, self.therm_capa_fost
            )
        self.cau_res, self.cau_cap = mpu.boor_golub_cauer(
            self.mpfr_resist_fost, self.mpfr_capa_fost
        )

        self._finalize_cauer()

    def j_fraction_methods(self):
        # type: () -> None
        """Select between the Khatwani or Sobhy J-fraction routes to Cauer.

        Uses MPFR copies of the rational impedance, then either builds Markov
        parameters (Khatwani) or interlaced A/B tables (Sobhy) to obtain the
        intermediate H–h fraction.  ``conti_frac_convers`` subsequently turns
        that J-fraction into the desired Cauer S-fraction.
        """

        cleaned_mpfr_num, cleaned_mpfr_denom = mpu.normalize_rational_polynomials(
            self.mpfr_z_num, self.mpfr_z_denom
        )

        n_terms = len(cleaned_mpfr_denom)

        if self.struc_method == "khatwani":
            markov_parameters = mpu.generate_markov_params(
                cleaned_mpfr_num, cleaned_mpfr_denom
            )
            large_h, small_h = mpu.khatwani_method(n_terms, markov_parameters)
        elif self.struc_method == "sobhy":
            large_h, small_h = mpu.sobhy_method(
                n_terms, cleaned_mpfr_num, cleaned_mpfr_denom
            )
        else:
            raise ValueError(
                f"Unsupported struc_method '{self.struc_method}' for J-fraction conversion"
            )

        self.cau_res, self.cau_cap = mpu.conti_frac_convers(n_terms, large_h, small_h)

        self._finalize_cauer()

    def lanczos(self):
        # type: () -> None
        """Convert the Foster network to a Cauer ladder with Lanczos."""

        res, cap = eng.lanczos_inner(self.therm_capa_fost, self.therm_resist_fost)

        self.cau_res = np.array(res)
        self.cau_cap = np.array(cap)

        self._finalize_cauer()

    def _compute_diff_structure(self):
        # type: () -> None
        """Derive the differential structure function, guarding zero slopes."""

        if len(self.int_cau_res) < 2:
            self.diff_struc = np.array([])
            return

        delta_res = np.diff(self.int_cau_res)
        delta_cap = np.diff(self.int_cau_cap)

        self.diff_struc = np.zeros_like(delta_res)

        non_zero = delta_res != 0.0
        self.diff_struc[non_zero] = delta_cap[non_zero] / delta_res[non_zero]

    def _finalize_cauer(self):
        # type: () -> None
        """Common post-processing after Cauer ladder generation."""

        if np.any(self.cau_res < 0.0) or np.any(self.cau_cap < 0.0):
            logger.error(
                "negative structure-function values detected for n_terms=%d", len(self.cau_cap)
            )

        self.int_cau_res = np.cumsum(self.cau_res)
        self.int_cau_cap = np.cumsum(self.cau_cap)

        self._compute_diff_structure()

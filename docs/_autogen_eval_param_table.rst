Analysis settings
~~~~~~~~~~~~~~~~~

``bay_solver`` (default ``"auto"``)
    str: Bayesian solver backend. Options: "auto" (FFT for uniform padded grids of at least 1536 bins, or with FFTW at least 240 bins spanning at most 80 natural-log units and a positive integer update count), "dense", or "fft" (requires uniform spacing).

``bay_steps`` (default ``1000``)
    int: Number of steps for Bayesian deconvolution.

``bootstrap_mode`` (default ``"from_data"``)
    str: Method for generating bootstrap samples. Options: "from_theo" and "from_data".

``calc_struc`` (default ``True``)
    bool: Whether to calculate the structure function after impedance calculation.

``calib`` (default ``None``)
    np.ndarray | None: 2D array of calibration data [temperature, voltage]. Required if input_mode is 'volt'.

``compact_order`` (default ``7``)
    int: Maximum requested Foster branches for compact_foster, from 1 to 12.

``data`` (default ``None``)
    np.ndarray | None: Input data. 2D array: [time, measurement].

``data_cut_lower`` (default ``0``)
    int: Index to cut data; points below this index are excluded from the transient analysis.

``data_cut_upper`` (default ``float('inf')``)
    int | float: Index to cut data; points above this index are excluded from the transient analysis.

``deconv_mode`` (default ``"ridge"``)
    str: Step identification. Choose ridge (default), bounded_refit, adaptive_foster, smooth_cauer, experimental generalized_cauer, bayesian, compact_foster, fourier, lasso or adaptive_lasso.

``derivative_method`` (default ``"auto"``)
    str: How to estimate the slope before inversion. auto uses LOWESS/SURE for slope-based inversion. Choices are lowess_sure, covariance_lowess and monotone_spline. Leave auto for direct fits.

``early_zth_time`` (default ``0.0001``)
    float | (float, float): Reference time or interval [start, stop] in seconds used to sample/average Zth when normalizing consecutive impedance runs.

``evaluation_type`` (default ``"standard"``)
    str: Type of evaluation module to run within `standard_module_set`.

``expected_var`` (default ``0.09``)
    float: Expected noise standard deviation in impedance units, used by the derivative estimator and synthetic bootstrap data.

``extrapolate`` (default ``True``)
    bool: Whether to extrapolate the thermal response using a sqrt(time) fit at early times.

``filter_name`` (default ``"hann"``)
    str: Name of the filter for FFT deconvolution. Options: "fermi", "gauss", "nuttall", "blackman_nuttall", "hann", "blackman_harris", "rectangular".

``filter_parameter`` (default ``0.0``)
    float: Width of the Fermi transition or Gaussian window. These filters require a finite positive value. Other filters ignore this parameter.

``filter_range`` (default ``0.6``)
    float: Range parameter for the FFT deconvolution filter (if applicable).

``identification_type`` (default ``"standard"``)
    str: Estimator to provide trace, spectrum, and Cauer inputs to optimization.

``infile`` (default ``None``)
    str | None: Input file path for T3ster data files.

``infile_pwr`` (default ``None``)
    str | None: Input file path for T3ster power files.

``infile_tco`` (default ``None``)
    str | None: Input file path for T3ster calibration files.

``input_mode`` (default ``"impedance"``)
    str: Input data type. Options: 'impedance', 'temp', 'volt', 't3ster'.

``is_heating`` (default ``False``)
    bool: True if the transient corresponds to a heating step (positive power), False for cooling.

``iterable_keywords`` (default ``[]``)
    list[str]: Keyword argument names that should be iterated over in `standard_module_set`.

``kfac_fit_deg`` (default ``2``)
    int: Degree of the polynomial fit for K-factor calculation from calibration data.

``label`` (default ``"no_label"``)
    str: Label used for naming output files and figures.

``lasso_alpha`` (default ``0.0001``)
    array-like or float: Regularization parameter(s) for Lasso deconvolution.

``lasso_cv_folds`` (default ``1``)
    int: Number of cross-validation folds for Lasso deconvolution.

``lasso_max_iter`` (default ``10000``)
    int: Maximum number of iterations for Lasso deconvolution.

``lasso_precompute`` (default ``True``)
    bool: Whether to precompute the Gram matrix for Lasso deconvolution.

``lasso_selection`` (default ``"cyclic"``)
    str: Selection method for Lasso deconvolution. Options: "cyclic", "random".

``lasso_tol`` (default ``0.0001``)
    float: Tolerance for convergence in Lasso deconvolution.

``lin_sampling_period`` (default ``0.001``)
    float: Sampling period [s] for linear interpolation of the impulse response in temperature prediction.

``log_time_size`` (default ``250``)
    int: Number of log-time points for the response and for grid-based inversion. Direct fits choose their own time constants.

``lower_fit_limit`` (default ``None``)
    float | None: Lower time limit (seconds) for the extrapolation fit range.

``lowess_minimum_support`` (default ``12``)
    int: Minimum samples per LOWESS/SURE window, at least 4 and capped at trace length.

``normalize_impedance_to_previous`` (default ``False``)
    bool: In batch processing, normalize subsequent impedance curves to the first one.

``only_make_z`` (default ``False``)
    bool: If True, only calculate the impedance curve and skip spectrum/structure function steps.

``opt_max_nfev`` (default ``1000``)
    int: Maximum residual evaluations for the direct TRF fit.

``opt_method`` (default ``"Powell"``)
    str: Impedance fitting method: Powell, COBYLA, or trf (direct step-response fit).

``opt_model_layers`` (default ``10``)
    int: Number of uniform RC-line sections in the optimization model.

``opt_use_extrapolate`` (default ``True``)
    bool: Whether to use the extrapolated impedance curve during optimization.

``optical_power`` (default ``0.0``)
    float: Optical power [W] to subtract, relevant for LED testing.

``output_dir`` (default ``"output"``)
    str: Base directory for saving output files.

``pad_factor_after`` (default ``0.01``)
    float: Padding factor to append zeros after deconvolution.

``pad_factor_pre`` (default ``0.01``)
    float: Padding factor to prepend zeros before deconvolution.

``perf_eval`` (default ``False``)
    bool: Enable optional performance monitoring for major pipeline stages.

``power_data`` (default ``None``)
    np.ndarray | None: Excitation power curve for temperature prediction. 2D array: [time, power].

``power_scale_factor`` (default ``1.0``)
    float: Scaling factor applied to power, useful for analyzing multiple DUTs in series to get per-component properties.

``power_step`` (default ``1.0``)
    float: Power step [W] applied during the measurement. Used for impedance calculation.

``precision`` (default ``250``)
    int: MPFR significand precision in bits for applicable high-precision Foster/Cauer conversions.

``random_seed`` (default ``None``)
    int | None: Random seed for bootstrapping to ensure reproducibility.

``repetitions`` (default ``1000``)
    int: Positive number of repetitions for bootstrapping analysis.

``ridge_observability_weighted`` (default ``False``)
    bool: Increase the ridge penalty for weakly observed columns.

``ridge_penalty`` (default ``None``)
    float: Positive passive ridge amplitude. None selects the amplitude from the trace in ridge and bounded_refit. Set a number to fix it.

``signal_to_noise_ratio`` (default ``100.0``)
    float: Signal-to-noise ratio for adding noise to theoretical impedance data.

``smooth_derivative_endpoints`` (default ``False``)
    bool: Apply tapered endpoint smoothing with covariance_lowess.

``struc_init_method`` (default ``"optimal_fit"``)
    str: Method to determine the initial structure function approximation for optimization.

``struc_method`` (default ``"lanczos"``)
    str: Foster-to-Cauer conversion method. Fitted Cauer ladders bypass conversion. Options: "lanczos", "sobhy", "boor_golub", "khatwani", "polylong".

``temp_0_avg_range`` (default ``(0, 1)``)
    tuple[int, int]: Index range (start, end) to average the initial temperature/voltage to determine the baseline.

``theo_capacitances`` (default ``None``)
    list | None: Total thermal capacitance [J/K] of each uniform RC-line section in the Cauer-type model, starting at the heat source.

``theo_delta`` (default ``0.008726646259971648``)
    float: Angle (radians) to rotate Z(s) into the complex plane for theoretical calculations to avoid singularities.

``theo_inverse_specs`` (default ``None``)
    dict | None: Dictionary of theoretical inverse specifications.

``theo_resistances`` (default ``None``)
    list | None: Total thermal resistance [K/W] of each uniform RC-line section in the Cauer-type model, starting at the heat source.

``theo_time`` (default ``[4e-08, 1000.0]``)
    list[float, float]: Time range [start, end] in seconds for theoretical model calculation.

``theo_time_size`` (default ``30000``)
    int: Number of time points for the theoretical model calculation.

``timespec_interpolate_factor`` (default ``1.0``)
    float: Interpolation factor for the time constant spectrum before Foster conversion.

``upper_fit_limit`` (default ``None``)
    float | None: Upper time limit (seconds) for the extrapolation fit range.

File and figure settings
~~~~~~~~~~~~~~~~~~~~~~~~

``annotate_figures`` (default ``True``)
    bool: Overlay concise parameter comments on exported figures.

``look_at_backwards_imp_deriv`` (default ``True``)
    bool: Generate plot of derivative recalculated from measured spectrum.

``look_at_backwards_impedance`` (default ``True``)
    bool: Generate plot of impedance recalculated from measured spectrum.

``look_at_boot_cumul_struc`` (default ``True``)
    bool: Generate plot of bootstrapped cumulative structure function results.

``look_at_boot_deriv`` (default ``True``)
    bool: Generate plot of bootstrapped derivative results.

``look_at_boot_impedance`` (default ``True``)
    bool: Generate plot of bootstrapped impedance results.

``look_at_boot_sum_time_spec`` (default ``True``)
    bool: Generate plot of bootstrapped cumulative time constant spectrum results.

``look_at_boot_time_spec`` (default ``True``)
    bool: Generate plot of bootstrapped time constant spectrum results.

``look_at_bz`` (default ``True``)
    bool: Plot B(z), the natural log of the absolute log-time slope.

``look_at_cumul_struc`` (default ``True``)
    bool: Generate plot of the cumulative structure function.

``look_at_deriv`` (default ``True``)
    bool: Generate plot of logarithmic time derivative vs time.

``look_at_diff_struc`` (default ``True``)
    bool: Generate plot of the differential structure function.

``look_at_extrpl`` (default ``True``)
    bool: Generate plot showing extrapolation fit.

``look_at_fft`` (default ``True``)
    bool: Generate plot related to FFT processing (if used).

``look_at_impedance`` (default ``True``)
    bool: Generate plot of thermal impedance vs time.

``look_at_local_gradient`` (default ``True``)
    bool: Generate plot of the local gradient structure function.

``look_at_local_resist`` (default ``True``)
    bool: Generate plot of the local resistance structure function.

``look_at_network`` (default ``False``)
    bool: Combine the step, fitted slope, Foster spectrum and Cauer structure in 34_network.png.

``look_at_optimize_struc`` (default ``True``)
    bool: Generate plot related to optimization results (structure function).

``look_at_perf`` (default ``False``)
    bool: Generate performance profile figure when perf_eval is enabled.

``look_at_prediction`` (default ``True``)
    bool: Generate plot comparing predicted temperature with measured data.

``look_at_prediction_figure`` (default ``True``)
    bool: Generate a specific figure related to temperature prediction.

``look_at_raw_data`` (default ``True``)
    bool: Generate plot of raw input data.

``look_at_residual`` (default ``True``)
    bool: Generate plot of the residuals from temperature prediction.

``look_at_struc_comparison`` (default ``True``)
    bool: Generate plot comparing structure functions.

``look_at_sum_time_spec`` (default ``True``)
    bool: Generate plot of the cumulative time constant spectrum.

``look_at_temp`` (default ``True``)
    bool: Generate plot of temperature vs time.

``look_at_theo_backwards_impedance`` (default ``True``)
    bool: Generate plot of impedance recalculated from theoretical spectrum.

``look_at_theo_cstruc`` (default ``True``)
    bool: Generate plot of the theoretical cumulative structure function.

``look_at_theo_diff_struc`` (default ``True``)
    bool: Generate plot of the theoretical differential structure function.

``look_at_theo_imp_deriv`` (default ``True``)
    bool: Generate plot of the theoretical impedance derivative.

``look_at_theo_impedance`` (default ``True``)
    bool: Generate plot of the theoretical impedance.

``look_at_theo_sum_time_const`` (default ``True``)
    bool: Generate plot of the theoretical cumulative time constant spectrum.

``look_at_theo_time_const`` (default ``True``)
    bool: Generate plot of the theoretical time constant spectrum.

``look_at_time_const_comparison`` (default ``True``)
    bool: Generate plot comparing time constant spectra.

``look_at_time_spec`` (default ``True``)
    bool: Generate plot of the time constant spectrum.

``look_at_total_resist_comparison`` (default ``True``)
    bool: Generate plot comparing total thermal resistances.

``look_at_voltage`` (default ``True``)
    bool: Generate plot of voltage vs time.

``save_back_derivative`` (default ``True``)
    bool: Save derivative recalculated from the time constant spectrum.

``save_back_impedance`` (default ``True``)
    bool: Save impedance recalculated from the time constant spectrum.

``save_boot_cumul_struc`` (default ``True``)
    bool: Save bootstrapped cumulative structure function results.

``save_boot_deriv`` (default ``True``)
    bool: Save bootstrapped derivative results.

``save_boot_impedance`` (default ``True``)
    bool: Save bootstrapped impedance results.

``save_boot_sum_time_spec`` (default ``True``)
    bool: Save bootstrapped cumulative time constant spectrum results.

``save_boot_time_spec`` (default ``True``)
    bool: Save bootstrapped time constant spectrum results.

``save_bz`` (default ``True``)
    bool: Save B(z), the natural log of the absolute log-time slope. Zero slope gives an undefined value.

``save_cumul_struc`` (default ``True``)
    bool: Save cumulative resistance (K/W) and cumulative heat capacity (J/K), in that order.

``save_derivative`` (default ``True``)
    bool: Save calculated logarithmic time derivative of Zth.

``save_diff_struc`` (default ``True``)
    bool: Save cumulative resistance (K/W) at the left endpoint and slope Delta C / Delta R in (J/K)/(K/W).

``save_extrpl`` (default ``True``)
    bool: Save extrapolated impedance data.

``save_frequency`` (default ``True``)
    bool: Save frequency domain data (if applicable).

``save_impedance`` (default ``True``)
    bool: Save calculated thermal impedance (Zth) data.

``save_impedance_smooth`` (default ``True``)
    bool: Save smoothed thermal impedance data.

``save_local_resist_struc`` (default ``True``)
    bool: Save local resistance structure function data.

``save_perf`` (default ``False``)
    bool: Save performance monitor results when enabled.

``save_prediction`` (default ``True``)
    bool: Save temperature prediction results.

``save_residual`` (default ``True``)
    bool: Save residual data (e.g., difference between prediction and measurement).

``save_struc_comparison`` (default ``True``)
    bool: Save data comparing structure functions.

``save_sum_time_spec`` (default ``True``)
    bool: Save the cumulative sum of the time constant spectrum.

``save_temperature`` (default ``True``)
    bool: Save calculated temperature data.

``save_theo_diff_struc`` (default ``True``)
    bool: Save theoretical differential structure function data.

``save_theo_imp_deriv`` (default ``True``)
    bool: Save theoretical impedance derivative data.

``save_theo_impedance`` (default ``True``)
    bool: Save theoretical impedance data.

``save_theo_struc`` (default ``True``)
    bool: Save theoretical structure function data.

``save_theo_time_const`` (default ``True``)
    bool: Save theoretical time constant spectrum data.

``save_time_const_comparison`` (default ``True``)
    bool: Save data comparing time constant spectra.

``save_time_spec`` (default ``True``)
    bool: Save the calculated time constant spectrum (resistance in K/W vs time constant in s).

``save_total_resist_comparison`` (default ``True``)
    bool: Save data comparing total thermal resistances.

``save_voltage`` (default ``True``)
    bool: Save calculated voltage data.


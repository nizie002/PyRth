
Usage
==============


Overview
----------------

PyRth offers several evaluation methods to process thermal transient data. The main functions are:

- :py:meth:`~PyRth.transient_scripts.Evaluation.standard_module`
  Provides a basic evaluation for processing input data to compute thermal impedance and structure functions.

- :py:meth:`~PyRth.transient_scripts.Evaluation.standard_module_set`
  Enables batch processing over multiple parameter configurations. This method iterates over provided iterable keywords and generates a set of evaluation modules.

- :py:meth:`~PyRth.transient_scripts.Evaluation.bootstrap_module`
  Applies statistical bootstrapping to estimate variability and compute pointwise 10th and 90th percentiles for the calculated thermal properties.

- :py:meth:`~PyRth.transient_scripts.Evaluation.optimization_module`
  Optimizes model parameters, refining the fit between the theoretical model and the measured data.

- :py:meth:`~PyRth.transient_scripts.Evaluation.theoretical_module`
  Generates theoretical predictions based on given resistances and capacitances, computing the theoretical thermal impedance.

- :py:meth:`~PyRth.transient_scripts.Evaluation.comparison_module`
  Compares evaluation results, e.g. between theoretical predictions and experimental data or between different evaluation strategies.

- :py:meth:`~PyRth.transient_scripts.Evaluation.temperature_prediction_module`
  Predicts temperature changes from measured power data using computed impulse responses and convolution.

Choosing a step estimator
-------------------------

For a first look at the mathematics, :ref:`two_branch_step` follows two
time constants from a heating step to a fitted curve. :ref:`step_estimators`
uses those same numbers to explain what the standard fit minimizes.

``Evaluation.standard_module`` defaults to ``deconv_mode="auto"``. It fits
dense passive ridge on both regular and thin log-time grids, choosing
penalty 0.002 or 0.006 from the observed noise proxy. Set
``ridge_penalty`` to override the automatic penalty.
Inspect ``selected_deconv_mode``, ``selected_derivative_method`` and
``step_selection`` for the selected route and its input diagnostics.
Select an individual route by adding one of these settings to the usual
parameters.

- ``deconv_mode="ridge"`` fits a dense passive spectrum with a fixed
  penalty. The unweighted preset is 0.002.
  ``ridge_observability_weighted=True`` applies the observability weights.
- ``derivative_method="tuned_lowess_sure"`` selects repaired LOWESS/SURE
  with Bayesian inversion. Supply the noise standard deviation in
  impedance units as ``expected_var``.
- ``derivative_method="covariance_lowess"`` selects covariance-aware
  smoothing with Bayesian inversion. ``smooth_derivative_endpoints=True``
  applies the tapered endpoint treatment.
- ``derivative_method="monotone_spline"`` selects an integrated monotone
  spline with Bayesian inversion.
- ``deconv_mode="bounded_refit"`` starts with adaptive ridge and refits
  its occupied Foster bands and total resistance against the native measurements.
  It limits the time constants to the last observed time. Inspect
  ``step_fit_converged`` and ``step_fit_evaluations`` on the result.
  See :ref:`bounded_free_total_refit`.
- ``deconv_mode="compact_foster"`` fits an atomic model with at most
  ``compact_order`` branches. The default order is seven.
- ``deconv_mode="bayesian", derivative_method="legacy"`` reproduces the
  original LOWESS and Bayesian pipeline with its existing settings.

To fit only the step and spectrum, set ``calc_struc=False``. The returned
model's ``predict_step(times)`` evaluates the fitted step and
:math:`dZ/d\ln t` at positive times in seconds. Use ``native=True`` to
evaluate a fitted covariance or spline front end before inversion. Set
``save_back_impedance=True`` to generate the physical backward projection.
``response_log_time`` pairs with derivative and backward response arrays.
``log_time_pad`` pairs with the spectrum. For supplied impedance, ridge fixes
the model at zero at the original step origin. Keep a cut trace's original
times and values. With a fitted measurement level on converted inputs,
``step_offset`` is reported separately from the passive network.

Bootstrap starts from measured data or a theoretical reference and refits the
replicas. The automatic ridge penalty stays fixed across those replicas.
Measured replicas retain the reference ridge level policy. A converted trace
that fitted a constant continues to fit that constant in each replica.
Replicas from theoretical impedance use zero impedance at the step origin.
Measured bootstrap with ridge, compact Foster, covariance-aware LOWESS
or monotone spline uses the standard deviation of the fitted residuals
to draw independent Gaussian noise.
The resulting intervals describe that noise model.
Compact fits put replica pole masses on a common axis for spectral
percentiles and keep each replica's native Foster network for prediction.
See :ref:`step_estimators` for the equations and selector.

To apply several power profiles to the same fitted model, pass the completed
model to each prediction call.

.. code-block:: python

    fitted = evaluation.optimization_module(fit_parameters)
    first = evaluation.temperature_prediction_module({
        "model": fitted, "power_data": first_profile, "label": "first_prediction",
    })
    second = evaluation.temperature_prediction_module({
        "model": fitted, "power_data": second_profile, "label": "second_prediction",
    })

Each call registers a separate prediction and reads the current response from
the supplied model. The fitted or theoretical response is selected when
available. Pass ``evaluation_type="standard"`` to select the original identified
response from a fitted model. The ``model`` option applies only to that call.

Optimization can also reuse an identification. Supply the completed model
and the fit settings to create a separate fit.

.. code-block:: python

    identified = evaluation.standard_module(identification_parameters)
    fitted = evaluation.optimization_module({
        **fit_parameters, "model": identified, "label": "fitted",
    })

``identification_type`` selects the estimator that supplies the initial trace,
spectrum, and Cauer curve. It defaults to ``"standard"`` and applies to
optimization inside sweeps, comparisons, and bootstrap as well. If a
completed identification was produced by a different estimator, supply its
``identification_type`` with the model. A reused fit also retains the original
response when the identification supplies one. You can apply an excitation
to that response by passing ``evaluation_type="standard"`` with the fit.



Data Sources
----------------

The following examples use measurement data provided under `tests/data` in the repository, loaded via the helper module `tests/data/measurement_data.py`:

- **MOSFET_DRY_DATA** and **MOSFET_TIM_DATA**: Voltage transients from MOSFET devices, with and without thermal interface material.
- **LED_DATA**: Voltage transients from LED devices for thermo-optical calibration testing.
- **TEMP_DATA**: Time and temperature differences extracted from ASCII data files (.asc) for thermal response.
- **Calibration arrays**: `MOSFET_CALIB_DATA` and `LED_CALIB_DATA`, used to convert voltage or resistance readings into temperature.

Measurement data are returned as NumPy arrays of shape `(n, 2)`, with columns `[time, measurement]`. Calibration arrays use `[temperature, voltage]`. In your own workflows, replace these with your own arrays (e.g., from CSV, T3ster exports, or other sources) before passing to the evaluation methods.

Input Modes
----------------

PyRth supports four input modes to describe how raw measurement data is interpreted. Set the `input_mode` key in your parameter dictionary to one of the following:

- **impedance**
  - Data columns: `[time, Zth]` (thermal impedance vs. time).
  - No conversion applied; data are assumed to be impedance already.
  - Use when you have precomputed impedance values.

- **temp**
  - Data columns: `[time, temperature]`.
  - Converts ΔT to Zth = ΔT / P, where `power_step` (W) must be set. Use ``is_heating=True`` for a heating step (the default is cooling).
  - Use when your measurement yields temperature vs. time.

- **volt**
  - Data columns: `[time, voltage]`.
  - Converts voltage to temperature via a calibration array (`calib`) and then to Zth.
  - Requires: `calib` array (e.g., `MOSFET_CALIB_DATA`), `kfac_fit_deg` to set polynomial fit degree.
  - Use when measuring a voltage-based temperature-sensitive parameter (TSP) (e.g., a MOSFET).

- **t3ster**
  - Specialized mode for Siemens T3Ster raw data files.
  - Parses `infile` (`.raw`), `infile_pwr` (`.pwr`), and `infile_tco` (`.tco`) to extract voltage and calibration.
  - Use when working directly with legacy T3Ster companion-file exports.

.. _reading_diagnostic_curves:

What do the derivative, Fourier and reconstruction plots show?
--------------------------------------------------------------

**The log-derivative signature.** The derivative export gives the fitted
slope :math:`h=dZ/d\ln t` on the response grid. The ``bz_log_derivative``
export takes one more logarithm: :math:`B(z)=\ln |h(z)|`, using the
numerical slope in K/W per natural-log time unit. For a 1 K/W Foster
branch at its time constant the slope is :math:`e^{-1}`, so the signature
reads :math:`-1`. A positive and negative slope of equal size give the
same signature. Zero slope gives a missing value (NaN) in the CSV and
is omitted from the plot. Use the derivative export for signed values.

**The Fourier diagnostic.** The ``frequency`` CSV stores the complex
Fourier transform :math:`H_m` of those slope samples on a uniform grid
with log-time spacing :math:`\Delta z`. Its frequency is in cycles per
unit of *natural-log time*. The figure multiplies that coordinate by
:math:`2\pi` to give radians per log-time unit. Its ``fft`` curve is
:math:`|\Delta z\,H_m|^2`. At zero frequency the transform adds all
the samples: slopes of (1, 2, 1, 0) spaced by 0.5 give a scaled sum
of 2 K/W and a plotted value of 4 (K/W) squared. The other curves
show the window gain :math:`F_m` and the plotted magnitude squared
multiplied by that gain once. The reconstructed time-constant spectrum
also requires :ref:`division by the thermal kernel <nid_fft_deconv>`.

**The backward impedance difference.** In the step comparison plot, the
red curve subtracts the observed impedance from the reconstructed step.
The two can have different time grids. Over their overlap PyRth linearly
interpolates the observations in *seconds* to the reconstruction times.
For readings of 0.4 K/W at 1 s and 1.0 K/W at 3 s, the interpolated
level at 2 s is 0.7 K/W. A reconstruction of 0.8 K/W gives a plotted
difference of +0.1 K/W. The observations participated in the fit.
The :ref:`measured benchmark <public_standard_step_benchmark>` instead
withholds readings before fitting. For the relation between the spectrum
and the backward curve, see :ref:`nid_foster_network`.

Exports and Naming
---------------------

PyRth writes figures to ``<output_dir>/<label>/png`` and CSVs to ``<output_dir>/<label>/csv``. Each artifact is prefixed with a numeric ID so related files stay grouped and sortable. CSV IDs have three digits. Figures use the following two-digit IDs:

- **00–03**: raw inputs (voltage, raw temp, extrapolation, cleaned temp)
- **10–13**: impedance, smoothed impedance, derivative/B(z), FFT
- **20–23**: time spectra (forward, backward, cumulative)
- **30–33**: structure functions (cumulative, differential, local)
- **40–46**: theoretical spectra/structure/impedance
- **50**: optimization views
- **60–62**: comparison outputs
- **70–72**: prediction and residuals
- **80–84**: bootstrap summaries
- **90**: utilities/diagnostics (e.g., performance monitor when enabled)

Handler flags (e.g., ``module.data_handlers.add("impedance")``) decide which exporters run; ``save_*`` / ``look_at_*`` toggles control per-artifact emission. If ``perf_eval`` is enabled, the performance figure uses prefix ``90`` and its CSV uses ``900``.


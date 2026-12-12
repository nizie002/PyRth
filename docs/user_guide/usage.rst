Working with a measurement
==========================

If you want to try PyRth without preparing a file, start with
:ref:`first_steps`. For your own data, first identify the quantity your
instrument recorded. A thermal step is a sudden change in heating power.
The temperature change per watt after that step is the thermal impedance,
:math:`Z_\mathrm{th}(t)`, in K/W.

.. _measurement_inputs:

Load a thermal impedance recording
----------------------------------

Suppose ``step.csv`` has a single header row, ``time_s,zth_K_per_W``, then
one pair of numbers per line. Put the file in Python's working directory
or replace the filename with its full path. The following code reads the
columns in that order and checks the time axis before fitting.

.. code-block:: python

   import numpy as np
   from PyRth import Evaluation

   data = np.loadtxt("step.csv", delimiter=",", skiprows=1, ndmin=2)
   if data.shape[1] != 2 or not np.isfinite(data).all():
       raise ValueError("Expected two finite numbers per row")
   time_s, impedance = data.T
   if np.any(time_s <= 0) or np.any(np.diff(time_s) <= 0):
       raise ValueError("Use positive, strictly increasing times in seconds")

   evaluation = Evaluation()
   model = evaluation.standard_module({
       "data": data,
       "input_mode": "impedance",
       "output_dir": "results",
       "label": "step",
   })
   print("Fitted total resistance (K/W)", model.total_resistance)
   print("Root mean square fit error (K/W)", model.reconstruction_rmse)

For a file without a header, omit ``skiprows=1``. For a space-separated
file, omit ``delimiter=","``. If your time column is in milliseconds,
divide ``data[:, 0]`` by 1000 before fitting. With separate arrays, build
the same two columns using ``np.column_stack((time_s, impedance))``.
PyRth warns for fewer than 100 readings.

**Keep the original step time and impedance levels.** The default model
starts at zero impedance when the power changes. If you have a row at
zero seconds, exclude it before the check above because the fit uses
logarithms of time. If the first usable reading is 0.3 K/W at 0.002 s,
pass that pair unchanged. Subtracting the first value would discard the
temperature rise that has already occurred. The default input mode
``"impedance"`` takes the supplied values directly, with no division by power.

.. _reading_step_output:

Read the result and save the curves
-----------------------------------

The printed resistance estimates the eventual temperature change per
watt. If the measured curve is still rising at the end, part of this
estimate comes from extending the fit beyond the recording. The error
summarizes how closely the model follows the readings used to fit it.
To see *where* they differ, compare values at the same times.

.. code-block:: python

   fitted, slope = model.predict_step(time_s)
   difference = fitted - impedance
   i = np.argmax(np.abs(difference))
   print("Largest absolute difference occurs at (s)", time_s[i])
   print("Model minus measurement there (K/W)", difference[i])

   evaluation.save_as_csv()
   resistance, capacity = np.loadtxt("results/step/csv/300_cumul_struc.csv").T

The two columns correspond to ``model.int_cau_res`` and
``model.int_cau_cap``. Each row sums the thermal resistance and heat
capacity up to one point in an equivalent chain of resistors and
capacitors, called a *Cauer ladder*. Plot capacity against resistance to
see the cumulative structure function. A steep section means a large
increase in heat capacity for a small increase in resistance. Several
different chains can produce nearly the same measured temperatures, so
a close fit alone cannot identify individual material layers.

PyRth's numeric curve files use **spaces and no header** despite the
``.csv`` extension. Each file has its own horizontal axis. Read both
columns together, even when two files have the same number of rows.

.. list-table::
   :header-rows: 1

   * - File
     - First column
     - Second column
   * - ``100_impedance.csv``
     - Elapsed time (s)
     - Input impedance (K/W)
   * - ``110_derivative.csv``
     - Elapsed time (s)
     - Slope per unit of natural-log time (K/W)
   * - ``200_back_impedance.csv``
     - Elapsed time (s)
     - Reconstructed impedance (K/W)
   * - ``202_time_spec.csv``
     - Time constant (s)
     - Resistance at that time constant (K/W)
   * - ``300_cumul_struc.csv``
     - Cumulative resistance (K/W)
     - Cumulative heat capacity (J/K)
   * - ``310_diff_struc.csv``
     - Cumulative resistance at the start of an interval (K/W)
     - Increase in heat capacity divided by increase in resistance

Use ``evaluation.save_figures()`` to write the corresponding plots to
``results/step/png``, or ``evaluation.save_all()`` for both formats.
For a four-panel overview, include ``"look_at_network": True`` in the
standard fit settings and leave ``calc_struc=True``. After
``evaluation.save_figures()``, open ``results/step/png/34_network.png``.
The top row compares the readings with the reconstructed step and shows
its slope on a logarithmic time axis. Both curves come from the retained
Foster network, even if the fit started by smoothing the measured slope.
The bottom row shows how resistance accumulates as the time constant
increases (Foster spectrum) and how heat capacity accumulates along the
heat path (Cauer structure).

Saving includes all results registered with that ``Evaluation``. Choose
distinct labels for separate runs to avoid overwriting files.

.. _temperature_and_voltage_inputs:

Convert temperature or voltage to impedance
--------------------------------------------

For a cooling measurement, use the temperature drop from the value at
switch-off. For heating, use the rise from the value at switch-on and
set ``is_heating=True``. In both cases set ``power_step`` to the size of the
power change in watts. For example, a 6 K drop after removing 3 W gives
2 K/W. If you specify optical output or a scale factor, the divisor is
``(abs(power_step) - optical_power) * power_scale_factor``. Check that it
is positive.

**When you recorded the starting temperature**, you can check the
conversion alone. In this example ``cooling.csv`` has one header line,
then time in seconds and temperature in degrees Celsius. The first
reading is the temperature at switch-off. All later rows follow it.

.. code-block:: python

   import numpy as np
   from PyRth import Evaluation

   readings = np.loadtxt("cooling.csv", delimiter=",", skiprows=1)
   settings = {
       "data": readings,
       "input_mode": "temp",
       "power_step": 3.0,
       "extrapolate": False,
       "temp_0_avg_range": (0, 1),
       "data_cut_lower": 1,
   }
   converted = Evaluation().standard_module({**settings, "only_make_z": True})
   print(converted.time[:5], converted.impedance[:5])

The range ``(0, 1)`` averages only row 0. The cut starts at row 1 and
subtracts the clock reading of row 0. More generally, with extrapolation
off, the reference temperature uses the original rows from the start
index up to but excluding the end index. A positive ``data_cut_lower``
sets the clock to zero at the last excluded row. Choose this row at the
power change. Check the sign and scale of the converted impedance, then
run ``model = Evaluation().standard_module(settings)`` for the full fit.

**For voltage**, use the same timing and power settings with voltage
readings in the second column. Supply a calibration with temperature
first and voltage second. For example, a linear sensor giving 0.55 V at
25 degrees Celsius and 0.45 V at 75 degrees Celsius uses

.. code-block:: python

   settings.update({
       "data": np.loadtxt("voltage.csv", delimiter=",", skiprows=1),
       "input_mode": "volt",
       "calib": np.array([[25.0, 0.55], [75.0, 0.45]]),
       "kfac_fit_deg": 1,
   })
   converted = Evaluation().standard_module({**settings, "only_make_z": True})

Use your sensor's calibration across the measured range and the same
voltage unit in both arrays. The default quadratic fit needs at least
three distinct calibration voltages.

**When the starting temperature is missing**, the default for ``"temp"``
and ``"volt"`` is ``extrapolate=True``. Supply both ``lower_fit_limit`` and
``upper_fit_limit`` in seconds. Use positive elapsed times and choose an
interval after the switching disturbance where temperature is close to
a straight line against the square root of time. PyRth fits that line
from the lower limit up to but excluding the upper limit. It estimates
the starting temperature at zero and replaces earlier readings with
points on the line. Inspect the fit before interpreting the fast response.

**For legacy T3Ster exports**, use ``input_mode="t3ster"`` and supply paths
for ``infile`` (raw readings), ``infile_pwr`` (power) and ``infile_tco``
(calibration). Supply the two fit limits in seconds. The reader converts
the raw microsecond times to seconds. For instruments with proprietary
SI files, use an exported two-column recording if available.


Choose how to fit the measurement
-----------------------------------

Start with the default fit. It describes the measured rise as a sum of
simple responses. Each adds a nonnegative amount of thermal resistance
and has a characteristic time, called a *time constant*. This is a
*Foster network*. A larger resistance makes a larger contribution to
the final rise. A longer time constant spreads that rise over more time.

For a first look at the mathematics, :ref:`two_branch_step` follows two
time constants from a heating step to a fitted curve. :ref:`step_estimators`
uses those same numbers to explain what the standard fit minimizes.

- **Full-resolution structure function.** Use ``deconv_mode="ridge"`` or
  omit it for the default. Ridge fits nonnegative resistances on a dense
  grid of time constants. The penalty limits how much resistance can
  concentrate at a single time constant. ``ridge_penalty=None`` chooses 0.002 or 0.006 from the
  observed noise. A positive numeric value fixes the base penalty. Set
  ``ridge_observability_weighted=True`` to give weakly observed branches
  larger penalties, independently of how the base value is set. The result
  reports the value in ``ridge_penalty`` and records the automatic choice
  in ``step_selection``. Set
  ``deconv_mode="bounded_refit"`` to adjust the time constants and
  resistances found by the initial fit. It uses the original readings
  and limits time constants to the last observed time. See :ref:`bounded_free_total_refit` for the fit
  and its convergence diagnostics.
- **A few distinct time constants or a diffusion line.** Set ``deconv_mode="poles_or_line"``
  to compare up to eight movable time constants with three descriptions
  of diffusion. Read ``step_fit_choice`` for ``movable_foster_poles``, ``uniform_diffusion_line``,
  ``two_section_diffusion_line`` or ``tapered_diffusion_line``. The last three fit a physical line and
  derive its Foster spectrum afterward. See :ref:`poles_or_line`.
  When a :ref:`tapered line <tapered_line>` wins, ``taper_radius_ratio``
  gives the effective radius at the sink divided by that at the source.
  Values above one mean widening and values below one mean narrowing.
  For other choices this field is ``None``.
- **Distributed heat path.** Set ``deconv_mode="smooth_cauer"`` to fit a
  positive 48-rung ladder with smooth heat capacity per unit resistance.
  The experimental ``"generalized_cauer"`` allows up to two changes in
  that profile. See :ref:`direct_cauer`.
- **Fit the slope first.** For network identification by deconvolution, set
  ``deconv_mode="bayesian"`` to estimate slopes with local polynomial fits
  (LOWESS/SURE), then infer resistances by Bayesian inversion.
  You can select the derivative explicitly with
  ``derivative_method="lowess_sure"``. It requires at least four finite
  samples at strictly increasing times. ``lowess_minimum_support=12``
  sets the default minimum window size in samples, capped at the trace
  length. Supply the noise standard deviation in impedance units as
  ``expected_var`` (default 0.09). PyRth selects the Bayesian backend
  automatically by default.
- **Small Foster network.** Set ``deconv_mode="compact_foster"``. Use
  ``compact_order`` to set the maximum number of branches. It defaults to
  seven.

Other choices include covariance-aware LOWESS (``"covariance_lowess"``)
with optional ``smooth_derivative_endpoints=True``, and integrated monotone
splines (``"monotone_spline"``). Set either value as ``derivative_method``
with ``deconv_mode="bayesian"``. The specialist spectrum modes are
``"fourier"``, ``"lasso"`` for a sparse fit to the measured step, and
``"adaptive_lasso"`` for a sparse fit weighted by a preliminary Bayesian
spectrum. With ``derivative_method="auto"``, Fourier and Bayesian-weighted
LASSO also use LOWESS/SURE. See :doc:`/theory/algorithms/lasso_deconvolution`.

``Evaluation`` retains settings across calls. When switching an existing
instance from an explicit derivative method back to ridge, set both
``deconv_mode="ridge"`` and ``derivative_method="auto"``. Ridge computes the
slope analytically from its Foster fit. A fresh ``Evaluation`` already uses
these settings.

To compare individual time constants with diffusion along a line,
reuse the impedance array from :ref:`measurement_inputs`.

.. code-block:: python

   from PyRth import Evaluation

   model = Evaluation().standard_module(dict(data=data, deconv_mode="poles_or_line"))
   z, slope = model.predict_step(data[:, 0])
   print(model.step_fit_choice, model.step_fit_converged, model.step_fit_evaluations)
   print(model.total_resistance, model.reconstruction_rmse)
   print(model.structure_source)

``total_resistance`` sums the retained Foster resistances.
``reconstruction_rmse`` measures the step error on the input samples.
Both have units of K/W. Neither tests the interior structure.
``structure_source`` reports the converter used, ``"direct"`` for an
already fitted ladder or line, and ``None`` when no structure was requested.
``struc_method`` selects a converter only when conversion is needed.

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

.. _reading_diagnostic_curves:

What do the derivative, Fourier and reconstruction plots show?
--------------------------------------------------------------

**The log-derivative signature.** The derivative export gives the fitted
slope :math:`h=dZ/d\ln t` on the response grid. The ``bz_log_derivative``
export takes one more logarithm, :math:`B(z)=\ln |h(z)|`, using the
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
the samples. Slopes of (1, 2, 1, 0) spaced by 0.5 give a scaled sum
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

Find a plot by filename
------------------------

Look for figures in ``<output_dir>/<label>/png`` and data files in
``<output_dir>/<label>/csv``. Data filenames start with three digits.
Figure filenames start with two digits, grouped by the quantity shown.

- **00-03** show voltage, temperature and the early fit.
- **10-13** show impedance, slope, the logarithm of its magnitude and the Fourier transform.
- **20-23** show the time constants, their resistances and the reconstructed response.
- **30-33** show the cumulative and differential structure functions and local properties.
- **34** combines the step, slope, time constants and structure in one figure.
- **40-46** show the theoretical spectrum, structure and impedance.
- **50** shows the optimized structure.
- **60-62** compare spectra, structures and total resistance.
- **70-72** show predicted temperature and residuals.
- **80-84** summarize repeated fits with simulated noise.
- **90** shows the time spent on each part of the calculation.

PyRth chooses the available outputs from the calculation you ran.
The ``save_*`` settings control individual data files and ``look_at_*``
settings control individual plots. For example, set
``look_at_deriv=False`` to skip the derivative plot while keeping the
slope values. With ``perf_eval=True``, the performance figure uses prefix
``90`` and its data file uses ``900``.

Other ways to use an evaluation
--------------------------------

Use these methods on an ``Evaluation`` instance.

- :py:meth:`~PyRth.Evaluation.standard_module` fits one recording.
- :py:meth:`~PyRth.Evaluation.standard_module_set` repeats the analysis
  for several recordings or settings.
- :py:meth:`~PyRth.Evaluation.bootstrap_module` estimates how repeated
  measurements might vary and reports the 10th and 90th percentiles.
- :py:meth:`~PyRth.Evaluation.optimization_module` adjusts a model to
  fit the measured response.
- :py:meth:`~PyRth.Evaluation.theoretical_module` calculates the response
  of a network with known resistances and heat capacities.
- :py:meth:`~PyRth.Evaluation.comparison_module` compares results from
  different measurements or methods.
- :py:meth:`~PyRth.Evaluation.temperature_prediction_module` predicts
  temperature changes for a power profile.

Estimate how much the result varies with noise
-----------------------------------------------

A bootstrap repeats the analysis with simulated noise. It starts from
a measurement or theoretical reference and fits each simulated recording.
Ridge keeps the automatically selected penalty fixed. Bounded refit
with ``ridge_penalty=None`` selects a new starting penalty for each recording.
Measured replicas retain the reference ridge level policy. A converted trace
that fitted a constant continues to fit that constant in each replica.
Replicas from theoretical impedance use zero impedance at the step origin.
Measured bootstrap with ridge, bounded refit, compact Foster,
``poles_or_line``, smooth Cauer, generalized Cauer,
covariance-aware LOWESS or monotone spline uses the standard deviation
of the fitted residuals to draw independent Gaussian noise. With
LOWESS/SURE, PyRth fits that noise width to the residual histogram.
The resulting intervals describe that noise model.
When fitted time constants vary between recordings, PyRth groups
their resistances on a shared time axis to calculate percentiles.
Predictions still use the network fitted to each recording.
See :ref:`step_estimators` for the equations and penalty rule.

Reuse a fitted model
--------------------

The following examples show how to connect calls. Supply your own
settings dictionaries (``identification_parameters`` and ``fit_parameters``)
and two arrays of time in seconds and power in watts (``first_profile``
and ``second_profile``). See :ref:`default-configuration-label` for the
available settings.

To apply several power profiles to the same fitted model, pass the completed
model to each prediction call.

.. code-block:: python

    evaluation = Evaluation()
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

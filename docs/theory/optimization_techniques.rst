.. _optimization_techniques:

Optimization Techniques
=======================

Network identification by deconvolution (NID) normally concludes once
the Foster ladder (see :ref:`nid_foster_network`) has been converted to a
structure function (:ref:`structure_functions`).  PyRth can extend that
flow with an optimisation stage that refines the structure function so
its forward-simulated thermal impedance matches the measurement as
closely as possible.  This page describes the optimisation workflow
implemented by :mod:`PyRth.transient_optimizer` and the
``optimization_module`` helpers.


Why Optimise?
-------------

Steps such as differentiation (:ref:`nid_derivation`), Fourier/Bayesian
deconvolution (:ref:`nid_fft_deconv`, :ref:`nid_bayes_deconv`) and the
Foster→Cauer conversions (:ref:`polynomial_long_division`,
:ref:`nid_khatwani`, :ref:`nid_sobhy`, :ref:`nid_lanczos`,
:ref:`nid_boor_golub`) amplify noise and sparsity in the raw data.  The
resulting structure function may show smeared peaks, few points in slow
regions, or a blurred divergence near steady state.  Optimisation-based
identification addresses these artefacts by fitting a simplified
structure function directly to the thermal impedance, which is a much
better-behaved quantity numerically.


Three-Stage Pipeline
--------------------

The optimisation workflow is split into three consecutive stages:

1. **Classical baseline.** Run a standard evaluation (FFT, Bayesian,
	 LASSO) to obtain a smooth derivative, a time-constant spectrum and an
	 initial Cauer ladder.  These artefacts provide a high-quality initial
	 guess and ensure the optimiser starts close to a feasible solution.
2. **Structure simplification.** Sample the cumulative structure
	 function at ``n`` sections, typically between 4 and 10.  Each section
	 represents a uniform RC slice (one resistance, one capacitance).
	 Truncating the far end of the structure prevents the steady-state
	 tail from dominating subsequent error metrics.
3. **Non-linear optimisation.** Adjust the ``2n`` section parameters so
	 the reconstructed impedance `a_opt(z)` minimises its distance to the
	 measured curve `a_measured(z)` on the logarithmic time axis.

All three steps are driven automatically by
``Evaluation.optimization_module`` or can be scripted manually through
``TransientOptimizer``.


Structure Simplification Objective
----------------------------------

The simplification step compares the logarithmic capacitance of the
conventional structure to that of the simplified one.  The objective

.. math::

	 o_\text{struc} = \biggl[ \int_{0}^{R}
	 \left( \ln C_{\Sigma,\text{conv}} - \ln C_{\Sigma,\text{opt}} \right)^2
	 \mathrm{d}R_\Sigma \biggr]^{1/2}

weights early and late sections equally even though their capacitances
can span many orders of magnitude.  The minimiser is free to reposition
the section breakpoints as long as the cumulative resistance remains
monotonic.


Impedance-Fitting Objective
---------------------------

Once a simplified structure function exists, the optimiser searches for
the best fit to the measured impedance via

.. math::

	 o_\text{imp} = \biggl[ \int_{z_\text{min}}^{z_\text{max}}
	 \bigl( a_\text{measured}(z) - a_\text{opt}(z) \bigr)^2
	 \mathrm{d} z \biggr]^{1/2}.

Powell and COBYLA use the following settings:

* **Variables.** The first half of the decision vector contains cumulative
  resistance breakpoints. The second half contains logarithms of cumulative
  capacitances. The objective exponentiates the capacitances, sorts each
  set of breakpoints, and takes successive differences from zero to obtain
  each uniform section's total resistance and capacitance.
* **Constraints.** Each section increment is bounded below by
  :math:`10^{-10}` in its respective units.
* **Solvers.** Derivative-free Powell search works well for smooth
	problems; COBYLA is available when explicit inequality constraints are
	desired.  Both are provided by SciPy and integrate cleanly with the
	PyRth optimiser wrapper.
* **Precision.** The distributed RC-line forward calculation uses NumPy
  complex128 arithmetic. The ``precision`` option sets MPFR significand
  precision in bits for the high-precision Foster-to-Cauer conversions.

Optimising in impedance space naturally produces smooth impulse
responses, spectra and structure functions without reintroducing the
noise associated with numerical differentiation.


Direct step-response fitting
----------------------------

Set ``opt_method="trf"`` in ``Evaluation.optimization_module`` to fit the
piecewise-uniform, isothermally terminated line using bounded trust-region
least squares. The default ``opt_method="Powell"`` uses the
spectrum-reconvolution objective. The solver predicts the unit-power step directly by inverting
the line impedance divided by the Laplace variable with 16 fixed Talbot nodes.
The returned derivative is with respect to natural logarithmic time. The
reported spectrum still uses ``theo_delta`` and ``theo_time_size``. These
settings can change how well that spectrum reconvolves to the direct response.

The fit uses log total resistance, log ratios of section resistances to the
last resistance, and log section capacitances. This keeps every section
positive and caps total resistance at 1.3 times the final measured impedance.
The cap assumes that the observation window approaches steady state. The
Jacobian is obtained by differentiating the RC-line recursion. All samples
enter the trapezoidal log-time objective. For dense traces the solver evaluates
the smooth model and Jacobian on a log-time grid and interpolates both.

A good step-response fit can coexist with poorly determined internal
boundaries. Compare cumulative structures across fits and model orders before
interpreting a fitted section as a physical layer.

Set ``opt_max_nfev`` to a positive integer to limit residual evaluations
(default 1,000). Each evaluation compares the prediction to the entire fit
trace. If the returned fit reaches its limit before convergence, PyRth logs
a warning and returns the fit. Inspect ``module.optimization_result``
for the termination message and the evaluation count (``nfev``).
PyRth also warns when a converged fit reaches the total-resistance bound.
When optimization is used in bootstrap, fits returned with warnings still
contribute to the aggregate. Check the warnings when interpreting the bands.

Assessing Accuracy
------------------

PyRth uses three metrics when comparing optimisation runs to classical
deconvolution results or to synthetic reference data:

* :math:`m_R` – L2 integral norm of the difference between cumulative
	time-constant spectra. For bootstrap comparisons, PyRth accumulates each
	run first and compares the pointwise median with the cumulative reference.
* :math:`m_S` – integral of the absolute logarithmic deviation between
  cumulative structure functions, from the resistance at the theoretical minimum
  capacitance to that at the recovered maximum, truncating at :math:`10^6` J/K.
  PyRth interpolates capacitance linearly, using the cumulative origin at the
  low end and extending the final theoretical segment if needed.
* :math:`\Delta R_\Sigma` – absolute difference in total cumulative
	thermal resistance.

Together with the impedance objective :math:`o_\text{imp}`, these metrics
highlight whether residual error stems from the spectrum, the structure
function or the overall steady-state value.


Practical Tips
--------------

* **When to enable optimisation.** Use it for low signal-to-noise data,
	sparse sampling, or scenarios that demand a reconvolved impedance that
	closely matches measurements (for example, transient dual-interface
	tests).
* **Section count.** Begin with 6–8 sections for power packages and
	increase only if residuals point to missing layers.  Excess sections
	slow down convergence and may overfit noise.
* **Model limitations.** The piecewise-uniform structure function assumes a
	one-dimensional heat path.  When the measured transient shows significant
	lateral heat spreading—often near the end of the data—the optimiser may
	lack the degrees of freedom to reproduce that portion of the trace.
	In such cases the fit remains tight at early times but residuals grow in the
	tail, because the physical assumptions no longer hold.
* **Initial guess.** Feed the optimiser with the Bayesian or LASSO
	spectrum whenever possible; doing so keeps the search near a physically
	meaningful solution.
* **Frequency tilt and sampling.** The forward solver typically evaluates
	response matrices along a small complex tilt :math:`\delta \approx
	0.5^\circ` with 10⁴–10⁶ logarithmic samples so the impedance integral
	remains stable.
* **Validation.** Always reconvolve the optimised spectrum and compare it
	with the measured impedance and its derivative.  Large residuals or
	oscillations indicate that the section count or solver tolerances need
	adjustment.

Refer to :mod:`PyRth.transient_optimizer` for concrete API details and to
``Evaluation.optimization_module`` for the high-level orchestration used
by the CLI tooling.

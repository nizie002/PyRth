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

1. **Initial network.** Run the selected identification method, or reuse a
   completed identification. The standard path uses passive ridge. Its
   spectrum and Cauer ladder provide the starting point for refinement.
2. **Structure simplification.** Sample the cumulative structure
	 function at ``n`` sections, typically between 4 and 10.  Each section
	 represents a uniform RC slice (one resistance, one capacitance).
	 Truncating the far end of the structure prevents the steady-state
	 tail from dominating subsequent error metrics.
3. **Non-linear optimisation.** Adjust the ``2n`` section parameters so
	 the reconstructed impedance `a_opt(z)` minimises its distance to the
	 measured curve `a_measured(z)` on the logarithmic time axis.

To read the two objectives below, follow what changes at each trial.
In the first, the reference is the cumulative capacity of the initial
ladder. At a given resistance, subtracting two log capacities gives
:math:`\ln C_1-\ln C_2=\ln(C_1/C_2)`. An estimate twice its reference
therefore gives the same squared error as an estimate half its reference.
This lets the comparison cover capacities that span orders of magnitude.

In the second, the reference is the measured step. At each time subtract
the model's predicted K/W from the observed K/W. Squaring these differences
keeps an overprediction at one time from cancelling an underprediction at
another. The integral adds these squared errors with their widths in log
time. Taking the square root returns a score in K/W. Reducing the score
improves agreement with the measured step.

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

measures relative capacitance discrepancies over cumulative resistance.
Equal resistance intervals receive equal weight.  The minimiser is free to reposition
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
spectrum-reconvolution objective. The line impedance :math:`Z(s)` maps power to temperature rise in
the Laplace domain. A constant unit step switched on at time zero has
transform :math:`\int_0^\infty e^{-st}\,dt=1/s` for real :math:`s>0`.
The output transform is therefore :math:`Z(s)/s`. The solver uses 16 fixed
Talbot nodes to evaluate the inverse transform and predict the step in time.
The returned derivative is with respect to natural logarithmic time. The
reported spectrum still uses ``theo_delta`` and ``theo_time_size``. These
settings can change how well that spectrum reconvolves to the direct response.

Why take a square root when weighting a residual? Think of three
measurements at 1, 2 and 4 s. Their log-time spacings are equal.
Trapezoidal integration gives half an interval to each endpoint and two
halves to the middle. Dividing by the full width gives weights
:math:`1/4,1/2,1/4`. Call the three prediction errors, each divided by
the final observed impedance, :math:`e_1,e_2,e_3`. We want their weighted
sum of squares. A least-squares solver squares whatever we pass it, so we
give it :math:`e_1/2,\ e_2/\sqrt{2},\ e_3/2`. Their squares sum to
:math:`e_1^2/4+e_2^2/2+e_3^2/4`. PyRth computes those widths from the
actual log times for an irregular trace.

At each trial the Jacobian predicts how these residuals change under a
small change in section parameters. The trust-region solver uses that
local approximation to propose a bounded change, then evaluates the
actual step to see how much the error fell.

For two sections, let :math:`q=\ln(R_1/R_2)`. Then :math:`R_1=e^qR_2`.
The sections must add to :math:`R_\mathrm{tot}`, so

.. math::

   R_2=\frac{R_\mathrm{tot}}{1+e^q},\qquad
   R_1=\frac{R_\mathrm{tot}\,e^q}{1+e^q}.

For example, :math:`q=\ln 2` assigns two thirds to the first section and
one third to the second. Both stay positive at any finite ratio. PyRth
uses the same construction for more sections, with one log ratio per
section relative to the last. It fits the logarithm of each capacitance
and the log of total resistance divided by the final measured impedance.
Bounding the latter by :math:`\ln 1.3` caps total resistance at 1.3
times that measurement.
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

To read a *cumulative spectrum*, add up the resistance of every branch
whose log time constant is at or below :math:`\zeta`. For the 1 s and 3 s
branches with 1 K/W each, the ideal total is zero before :math:`\zeta=0`,
1 K/W from zero to just below :math:`\ln 3`, then 2 K/W. PyRth compares
the sampled cumulative curves and the structure curves as follows:

* :math:`m_R` compares cumulative resistance along the **log-time-constant
  axis**. PyRth interpolates the two sums on their shared domain,
  integrates the squared gap, and takes the square root. For bootstrap
  comparisons it accumulates each run before taking the pointwise median.
* :math:`m_S` – integral of the absolute logarithmic deviation between
  cumulative structure functions, from the resistance at the theoretical minimum
  capacitance to that at the recovered maximum, truncating at :math:`10^6` J/K.
  PyRth interpolates capacitance linearly, using the cumulative origin at the
  low end and extending the final theoretical segment if needed. For example,
  if one capacitance is twice the reference throughout a 0.4 K/W interval
  below the cutoff, that interval contributes :math:`0.4|\ln 2|\approx0.277`
  K/W to :math:`m_S`.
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

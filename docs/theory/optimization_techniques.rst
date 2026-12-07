.. _optimization_techniques:

.. _optimization-techniques:

Simulating and fitting distributed thermal RC lines
===================================================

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


.. _theoretical_rc_line:

Simulating a piecewise-uniform RC line
--------------------------------------
``Evaluation.theoretical_module`` takes ``theo_resistances`` and
``theo_capacitances`` in order from the heat source. Each pair
:math:`(R_i,C_i)` gives the totals of **one distributed section**. Its
resistance and capacitance are spread uniformly along the section, so the
cumulative structure is a straight line of slope :math:`C_i/R_i` there.
For example, sections of 2 and 3 K/W with 1 and 6 J/K give cumulative
breakpoints :math:`(0,0)`, :math:`(2,1)` and :math:`(5,7)`. The slope
changes from 0.5 to 2 on entering the second section.

Along a uniform section of length :math:`\ell_i`, let
:math:`r_i=R_i/\ell_i` and :math:`c_i=C_i/\ell_i`. Use :math:`x` along
that section, :math:`\Theta(x,s)` for the Laplace transform of temperature
rise and :math:`Q(x,s)` for the transform of heat flow. Heat flow sets the
local temperature gradient. Heat stored in the section reduces the heat
flow that continues downstream. With zero initial temperature rise,

.. math::

   \frac{d\Theta}{dx}=-r_i Q,\qquad
   \frac{dQ}{dx}=-s c_i\Theta,\qquad
   \frac{d^2\Theta}{dx^2}=s r_i c_i\Theta.

The last equation has exponential solutions with rates
:math:`\pm\sqrt{s r_i c_i}`. Across the whole section the dimensionless
exponent is :math:`\gamma_i=\ell_i\sqrt{s r_i c_i}=\sqrt{sR_i C_i}`.
The temperature-to-heat-flow ratio for a decaying exponential is the
characteristic impedance :math:`Z_{0,i}=R_i/\gamma_i`. Combining
both exponentials gives a convenient way to work backwards from the
load. Write :math:`u=\ell_i-x` for distance from the far end and
:math:`a=\sqrt{s r_i c_i}`. At :math:`u=0` the temperature is
:math:`\Theta_L` and :math:`d\Theta/du=r_iQ_L`, where :math:`Q_L`
is the heat flow there. The function
:math:`\Theta(u)=\Theta_L\cosh(au)+(r_i/a)Q_L\sinh(au)` satisfies both
conditions: at zero, the hyperbolic cosine is one and the sine is zero.
Differentiate this expression and divide by :math:`r_i` to get the heat
flow. At the source :math:`u=\ell_i`, so :math:`au=\gamma_i` and
:math:`r_i/a=Z_{0,i}`. Written with the original :math:`x` coordinate,
the two endpoint values are

.. math::

   \Theta(0,s)&=\cosh\gamma_i\,\Theta(\ell_i,s)
                  +Z_{0,i}\sinh\gamma_i\,Q(\ell_i,s),\\
   Q(0,s)&=\sinh\gamma_i\,\Theta(\ell_i,s)/Z_{0,i}
                  +\cosh\gamma_i\,Q(\ell_i,s).

Insert the load relation :math:`\Theta(\ell_i,s)=Z_L Q(\ell_i,s)` and
divide the hot-side temperature by the hot-side heat flow. The common
factor :math:`Q(\ell_i,s)\cosh\gamma_i` cancels, leaving

.. math::

   Z_\mathrm{in}(s)=Z_{0,i}\,
       \frac{Z_L+Z_{0,i}\tanh\gamma_i}{Z_{0,i}+Z_L\tanh\gamma_i}.

Start with :math:`Z_L=0` at the isothermal end and apply this equation
from the last section back towards the source. One section with this
termination gives :math:`Z(s)=R\tanh(\gamma)/\gamma`. As :math:`s\to0`,
:math:`\tanh(\gamma)/\gamma\to1`. With downstream sections the same limit
gives :math:`Z_\mathrm{in}=Z_L+R_i`, so the 2 and 3 K/W sections give
5 K/W at steady state. At high positive :math:`s`, the hot section looks
semi-infinite and :math:`Z(s)\sim\sqrt{R_1/(sC_1)}`. Dividing by
:math:`s` for the step input gives a term proportional to :math:`s^{-3/2}`.
Its inverse transform gives the early response
:math:`2\sqrt{R_1/C_1}\sqrt{t/\pi}`, which explains the square-root fit
used in :ref:`nid_input_calibration`.
Ziegeler derives the loaded-line recursion and its inverse use in
*Thermal Equivalence Networks for Analysis of Transient Thermography*
(2022). Equation (2.11) on p. 57 is the form implemented here.
When comparing the earlier general transmission-line formula (1.44)
on p. 34, note its conjugated characteristic impedance. For the
thermal Laplace balances above the same :math:`Z_{0,i}` appears
throughout, as in (2.11).

PyRth evaluates :math:`Z(s)` just below the negative real axis, as in
:ref:`nid_alternative_route`. For each logarithmic time-constant bin it
stores the mass
:math:`R_i^\mathrm{bin}\approx\operatorname{Im} Z(s_\delta)\,\Delta\zeta/\pi`
in K/W. The finite tilt ``theo_delta`` broadens the spectral features. The
spacing set by ``theo_time_size`` must resolve those features. With a
fixed grid a smaller tilt can leave a narrow peak undersampled. The
default grid has 30,000 points and the default tilt is 0.5 degrees,
expressed in radians in ``theo_delta``.

To recover the response, PyRth adds the log-time kernels centered at each
bin's :math:`\zeta_i`, weighted by :math:`R_i^\mathrm{bin}`, as in
:ref:`nid_time_constant_spectrum`. Integrating the resulting slope on the
``theo_time`` grid by the trapezoidal rule gives the simulated step. The
integral starts at the first grid point. A window that starts after the
fast response or ends before the relevant slow dynamics can change the
simulated curve. The theoretical workflow and the Powell and COBYLA
fits share this simulation path.


.. _three-stage-pipeline:

Starting from a network, simplifying it and fitting the step
------------------------------------------------------------

The optimisation workflow is split into three consecutive stages:

1. **Initial network.** Run the selected identification method, or reuse a
   completed identification. The standard path uses passive ridge. Its
   spectrum and Cauer ladder provide the starting point for refinement.
2. **Structure simplification.** Choose ``opt_model_layers`` uniform RC
   sections. The section count sets both the number of slopes in the
   cumulative structure and the number of resistance and capacitance
   parameters. ``struc_init_method="optimal_fit"`` fits a piecewise-linear
   structure to the initial Cauer curve. ``"x_sampling"`` places breakpoints
   at evenly spaced cumulative resistances across a slightly shortened
   curve. The initial sections supply a starting point for the impedance fit.
3. **Non-linear optimisation.** Adjust the ``2n`` section parameters to fit
   the measured step on the logarithmic time axis.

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


.. _structure-simplification-objective:

How well do a few sections reproduce the structure function?
------------------------------------------------------------

The simplification step compares the logarithmic capacitance of the
conventional structure to that of the simplified one.  The objective

.. math::

	 o_\text{struc} = \biggl[ \int_{R_\mathrm{lo}}^{R_\mathrm{hi}}
	 \left( \ln C_{\Sigma,\text{conv}} - \ln C_{\Sigma,\text{opt}} \right)^2
	 \mathrm{d}R_\Sigma \biggr]^{1/2}

measures relative capacitance discrepancies over the resistance interval
retained from the initial structure. PyRth drops about the last 5% of its
resistance span before sampling the log-capacitance reference. For two or
more sections it seeds breakpoints along the arc of that curve in
:math:`(R_\Sigma,\ln C_\Sigma)` and uses Powell to fit their positions.
The last resistance breakpoint is restored to the original total for
initialization.
For a single section :math:`C_\Sigma=kR_\Sigma`, the log error at each
point is :math:`\ln C_\Sigma-\ln R_\Sigma-\ln k`. Least squares fits a
constant to these log slopes, so :math:`\ln k` is their sample mean.


.. _impedance_fit_optimizers:

.. _impedance-fitting-objective:

How PyRth scores the difference from the measured step
------------------------------------------------------
Once a simplified structure function exists, the optimiser searches for
the best fit to the measured impedance over the selected log-time window.
The score is

.. math::

	 o_\text{imp} = \biggl[ \int_{z_\text{min}}^{z_\text{max}}
	 \bigl( a_\text{measured}(z) - a_\text{opt}(z) \bigr)^2
	 \mathrm{d} z \biggr]^{1/2}.

**Powell and COBYLA.** Each trial starts from cumulative resistance
breakpoints and the logarithms of cumulative capacitances. PyRth sorts
each set, exponentiates the capacitances and takes successive differences
from zero. Each section total has a numerical floor of :math:`10^{-10}` in
its own units. PyRth simulates their step by
:ref:`tilt and reconvolution <theoretical_rc_line>`,
interpolates to the fit times and applies trapezoidal integration to the
squared residuals in :math:`z`.

``opt_method="Powell"`` is the default in ``Evaluation``. Powell makes
bounded one-dimensional searches along a set of directions and updates
those directions using the progress over a cycle. ``opt_method="COBYLA"``
uses nearby trial values to build local linear approximations to the
objective and inequality constraints, then searches within a trust region.
PyRth passes separate bounds on the breakpoint coordinates to Powell and
explicit endpoint and ordering constraints to COBYLA. Both methods work
from scalar objective values without computing a Jacobian. The RC-line
impedance uses complex128 arithmetic. The Foster-to-Cauer initialization
uses the MPFR ``precision`` setting.

.. _direct_step_fit:

Direct step-response fitting
----------------------------
Set ``opt_method="trf"`` to fit the same RC line by bounded trust-region
reflective least squares. A unit power step at time zero has Laplace
transform :math:`1/s`, so the step response is the inverse transform of
:math:`Z(s)/s`. Laplace inversion integrates this quantity with the factor
:math:`e^{st}` on a complex contour. The Talbot method bends the contour
so the integral can be approximated with a short weighted sum. At time
:math:`t`, PyRth evaluates the RC-line recursion at 16 nodes
:math:`s_j=\lambda_j/t`, where the dimensionless :math:`\lambda_j` and
quadrature weights are fixed.

Why can the same nodes give the step and its log-time slope? In the
inverse integral put :math:`s=\lambda/t`. Then :math:`e^{st}=e^\lambda`
at every time and :math:`ds=d\lambda/t`. For the step, the factor
:math:`1/s=t/\lambda` cancels the :math:`1/t` in :math:`ds`. For
the impulse response we invert :math:`Z(s)` alone. Multiplying that
response by :math:`t` converts it to the log-time slope and cancels
the same :math:`1/t`. The two integrands, including their differentials,
are therefore

.. math::

   \text{step:}\quad e^\lambda Z(\lambda/t)\,\frac{d\lambda}{\lambda},
   \qquad
   \text{log-time slope:}\quad e^\lambda Z(\lambda/t)\,d\lambda.

The contour and its common prefactor are the same in both integrals.
At each node, multiplying the step contribution by :math:`\lambda_j`
gives its log-slope contribution. The reported spectrum still uses ``theo_delta`` and
``theo_time_size``. These settings can change how well that spectrum
reconvolves to the direct response.

Consider three measurements at 1, 2 and 4 s. Their log-time spacings are
equal.
Trapezoidal integration gives half an interval to each endpoint and two
halves to the middle. Dividing by the full width gives weights
:math:`1/4,1/2,1/4`. Call the three prediction errors, each divided by
the final observed impedance, :math:`e_1,e_2,e_3`. We want their weighted
sum of squares. A least-squares solver squares whatever we pass it, so we
give it :math:`e_1/2,\ e_2/\sqrt{2},\ e_3/2`. Their squares sum to
:math:`e_1^2/4+e_2^2/2+e_3^2/4`. PyRth computes those widths from the
actual log times for an irregular trace.

For a general grid, write :math:`w_i` for those trapezoidal widths divided
by the full width in :math:`z`, and :math:`A` for the final observed
impedance. The objective sent to least squares is proportional to

.. math::

   \sum_i r_i^2,\qquad
   r_i=\sqrt{w_i}\,\frac{a_\mathrm{opt}(z_i)-a_\mathrm{measured}(z_i)}{A}.

These weights express integration in log time. All fits of a given trace
use the same :math:`A` and log-time width, so this normalization has no
effect on which direct prediction minimizes the integrated squared error.
At each trial the Jacobian predicts how the residuals change under a
small change in section parameters. PyRth differentiates the cascade
from each section through all the sections upstream of it. The
trust-region solver chooses a bounded update using this local model and
compares the predicted improvement with the evaluated one to adjust the
size of its next search region.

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
times that measurement. The spectrum-reconvolution solvers use the same
upper limit for the cumulative resistance breakpoints. That bound assumes
the fit window approaches steady state. All samples enter the trapezoidal
log-time objective. For dense traces the solver evaluates the smooth model
and Jacobian on a coarser log-time grid and interpolates both with cubic
splines.

Compare the same impedance score for the initial line, refined line and
response reconstructed from the original identification spectrum. A lower
score shows closer agreement with the observed step. Similar scores can
arise from structures with different boundaries, especially near the
ends of a limited observation window. Changes in those boundaries across
replicas or model orders help reveal which interfaces the data resolve.

Set ``opt_max_nfev`` to a positive integer to limit residual evaluations
(default 1,000). Each evaluation compares the prediction to the entire fit
trace. If the returned fit reaches its limit before convergence, PyRth logs
a warning and returns the fit. Inspect ``module.optimization_result``
for the termination message and the evaluation count (``nfev``).
PyRth also warns when a converged fit reaches the total-resistance bound.
When optimization is used in bootstrap, fits returned with warnings still
contribute to the aggregate. Check the warnings when interpreting the bands.


.. _bootstrap_uncertainty:

.. _bootstrap-variability:

How much do the fitted results change when the noise changes?
-------------------------------------------------------------
``Evaluation.bootstrap_module`` generates ``repetitions`` impedance
traces and refits the chosen estimator on each one. Set ``evaluation_type``
to ``"bootstrap_standard"`` to repeat identification or
``"bootstrap_optimization"`` to repeat identification and refinement.
``random_seed`` makes the draws repeatable. In either mode, for sample :math:`i` of replica
:math:`b` the drawn impedance is :math:`a_b(t_i)=a_\mathrm{center}(t_i)
+\sigma\epsilon_{bi}`, with independent :math:`\epsilon_{bi}` from the
standard normal distribution. Each replica uses the reference times. With
the automatic ridge selection, the decision is made once on the reference
and stays fixed for the replica fits.

* ``bootstrap_mode="from_data"`` starts with the smoothed identification
  curve and estimates the noise width from the measured-minus-smoothed
  residuals. Ridge, compact Foster, covariance-aware LOWESS and monotone
  spline use the residual standard deviation. The legacy route estimates
  a Gaussian width by fitting the residual histogram. For example, a
  noise width of 0.01 K/W around a fitted value of 1 K/W gives a replica
  input of :math:`1+0.01(-2)=0.98` K/W when the dimensionless draw is
  :math:`\epsilon_{bi}=-2`.
* ``bootstrap_mode="from_theo"`` starts with the
  :ref:`simulated step <theoretical_rc_line>` and sets :math:`\sigma` to
  its last impedance value divided by ``signal_to_noise_ratio``. A last
  value of 2 K/W and a ratio of 200 also give :math:`\sigma=0.01` K/W.
  The simulated curve supplies the center at each time.

For a small percentile example, suppose three refits yield the following
impedance values at two times.

.. list-table::
   :header-rows: 1
   :widths: 22 17 17 17 27

   * - Time
     - Fit 1
     - Fit 2
     - Fit 3
     - 10th / median / 90th (K/W)
   * - 1 s
     - 0.98
     - 1.00
     - 1.04
     - 0.984 / 1.000 / 1.032
   * - 3 s
     - 1.50
     - 1.56
     - 1.48
     - 1.484 / 1.500 / 1.548

For three values, NumPy places the 10th percentile at zero-based sorted
index :math:`0.10(3-1)=0.2`. At 1 s this is 20% of the way from 0.98 to
1.00.
Each time has its own sorted values, so the median at 1 s and the median
at 3 s can come from different fits. The same pointwise calculation
applies to the derivative and spectral bins on their common grids. For
cumulative spectrum bands, PyRth sums the bin masses within each replica
before taking percentiles. For structure bands, it samples each
cumulative curve on a shared resistance grid, using only curves that
have begun at a given resistance and holding their final capacitance
beyond their last sample. The 10th and 90th percentiles describe the
middle 80% of modeled variation at each coordinate under the assumed
noise model. Calibration error and time-correlated measurement noise
require additional uncertainty information.

.. _comparison_metrics:

Comparison with a known structure
---------------------------------
``Evaluation.comparison_module`` constructs a theoretical RC line and
passes its simulated step through the selected identification or
optimization. Give ``iterable_keywords`` to sweep settings across runs.
With a bootstrap evaluation type, each variant draws from its theoretical
step and PyRth compares its pointwise median cumulative spectrum and
structure with the corresponding reference.

To read a cumulative spectrum, add up the resistance of every branch
whose log time constant is at or below :math:`\zeta`. For the 1 s and 3 s
branches with 1 K/W each, the ideal total is zero before :math:`\zeta=0`,
1 K/W from zero to just below :math:`\ln 3`, then 2 K/W. The three
scores measure different aspects of the result.

* :math:`m_R=\bigl[\int (R_{\Sigma,\mathrm{fit}}-R_{\Sigma,\mathrm{ref}})^2
  \,d\zeta\bigr]^{1/2}` compares the cumulative spectra. PyRth uses
  linear interpolation on their shared log-time-constant domain. This
  measures how much resistance has accumulated by each time constant.
* :math:`m_S=\int |\ln(C_{\Sigma,\mathrm{fit}}/C_{\Sigma,\mathrm{ref}})|
  \,dR_\Sigma` compares cumulative capacity at equal resistance. It
  runs from the first theoretical resistance to the recovered maximum
  or the first crossing of :math:`10^6` J/K. PyRth interpolates capacity
  linearly and extends the final theoretical segment if necessary. It
  caps both capacities at :math:`10^6` J/K for the log comparison. A
  factor-of-two error over a 0.4 K/W interval below the cutoff contributes
  :math:`0.4\ln 2\approx0.277` K/W.
* :math:`\Delta R_\Sigma=|R_{\Sigma,\mathrm{fit}}^{\mathrm{end}}
  -R_{\Sigma,\mathrm{ref}}^{\mathrm{end}}|` compares the last resistances
  of the two structure curves. These endpoints are taken before applying
  the integration cutoff used by :math:`m_S`.

These scores can distinguish a small step residual from recovery of the
known synthetic structure. On measured data with unknown internal
structure, :math:`o_\mathrm{imp}` measures agreement within the fitted
window and fit sections may be poorly determined.

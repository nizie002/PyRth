.. _optimization_techniques:

.. _optimization-techniques:

Simulating and fitting distributed thermal RC lines
===================================================

.. _why-optimise:

PyRth can start from an identified :ref:`structure function <structure_functions>`,
approximate it by a piecewise-uniform RC line, and fit that line to the
thermal step response. Differentiation and inverse estimation can make an
identified structure sensitive to noise and gaps in time coverage. The fit
compares directly with impedance samples and uses fewer parameters
than the starting ladder. The resulting section boundaries
are features of the fitted model. The step data may resolve only some of
those features.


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

PyRth samples the spectrum on a uniform grid in :math:`\zeta=\ln\tau`
using the :ref:`tilted Laplace axis <nid_alternative_route>`. At grid point
:math:`\zeta_j`, the complex frequency and resistance per bin are

.. math::

   s_j=-e^{-\zeta_j}(\cos\delta+\mathrm{i}\sin\delta),
   \qquad
   B_j=\frac{\Delta\zeta}{\pi}\operatorname{Im}Z(s_j).

The finite tilt :math:`\delta` (setting ``theo_delta``) broadens spectral
features. For a fixed range, increasing ``theo_time_size`` makes the
spacing smaller. A narrower tilt needs smaller spacing to avoid missing
peaks. The default grid has 30,000 points and the default tilt is 0.5
degrees, expressed in radians.

The slope of a single step branch of unit resistance on the logarithmic
time axis is :math:`w(x)=\exp(x-e^x)`, with :math:`x=z-\zeta_j` and
:math:`z=\ln t`. PyRth convolves the bin masses :math:`B_j` with samples
of this kernel on a finite grid spanning approximately :math:`[-7,7]` in
:math:`x` and aligns the kernel maximum with each bin. It then integrates
the resulting slope by the trapezoidal rule, starting with zero at the
first point of the ``theo_time`` grid. With the full kernel and spectrum,
that finite integral would yield :math:`a(z)-a(z_\mathrm{first})`.
Fast dynamics before the first point and slow modes outside the spectral
grid can therefore affect the simulation. The theoretical workflow and
the Powell and COBYLA fits use this route.


.. _three-stage-pipeline:

Starting from a network, simplifying it and fitting the step
------------------------------------------------------------

The optimisation workflow has three stages.

1. **Initial network.** Run standard identification, or pass its completed
   result as ``model`` to ``Evaluation.optimization_module``. The default
   standard estimator uses passive ridge. Other standard identification
   methods can also supply the processed impedance, spectrum and Cauer
   curve.
2. **Structure simplification.** Choose ``opt_model_layers`` uniform RC
   sections. The default ``struc_init_method="optimal_fit"`` fits a
   piecewise-linear structure to the initial Cauer curve.
   With ``"x_sampling"``, a multi-section seed uses evenly spaced cumulative
   resistances from the first point to 97% of the resistance span and
   interpolates the corresponding capacities. A one-section seed uses the
   original endpoint.
3. **Non-linear optimisation.** Adjust the :math:`n` section resistances and
   :math:`n` section capacities against the impedance samples on the
   logarithmic time axis.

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

The two objectives follow equations (2.12) and (2.13) of Ziegeler's
dissertation. ``Evaluation.optimization_module`` runs all three stages.
``TransientOptimizer`` exposes the two fitting stages for callers that
already have the trace and initial structure.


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
resistance span and interpolates the reference log capacity onto 10,000
evenly spaced resistance points. For two or more sections it seeds
breakpoints using distances along the curve in
:math:`(R_\Sigma,\ln C_\Sigma)`. In each Powell trial it sorts the resistance
and log-capacity coordinates independently, exponentiates the capacity
coordinates, interpolates the resulting piecewise-linear cumulative
capacity, then takes its logarithm for comparison. The last fitted
resistance breakpoint is restored to the original total for initialization.
For a single section :math:`C_\Sigma=kR_\Sigma`, the log error at each
point is :math:`\ln C_\Sigma-\ln R_\Sigma-\ln k`. Least squares fits a
constant to these log slopes, so :math:`\ln k` is their sample mean.


.. _impedance_fit_optimizers:

.. _impedance-fitting-objective:

How PyRth scores the difference from the measured step
------------------------------------------------------
The fit uses the impedance samples supplied by identification. With
``opt_use_extrapolate=False`` and a ``lower_fit_limit``, it starts at the
first sample at or after that limit. Otherwise it uses the full processed
trace. If identification estimated a constant impedance offset, PyRth
subtracts it from the target because the RC line starts at zero.

For target samples :math:`a_\mathrm{measured}` and model values
:math:`a_\mathrm{opt}` at :math:`z=\ln t`, the score is

.. math::

	 o_\text{imp} = \biggl[ \int_{z_\text{min}}^{z_\text{max}}
	 \bigl( a_\text{measured}(z) - a_\text{opt}(z) \bigr)^2
	 \mathrm{d} z \biggr]^{1/2}.

**Powell and COBYLA.** Each trial starts from cumulative resistance
breakpoints and the logarithms of cumulative capacitances. PyRth sorts
each set, exponentiates the log capacitances and takes successive
differences from zero. For example, cumulative resistance coordinates
:math:`(5,2)` and log-capacitance coordinates :math:`(\ln 7,0)` give
section totals :math:`(2,3)` K/W and :math:`(1,6)` J/K. Each section
total has a numerical floor of :math:`10^{-10}` in its own units.
PyRth simulates their step by
:ref:`tilt and reconvolution <theoretical_rc_line>`,
interpolates to the fit times and applies trapezoidal integration to the
squared residuals in :math:`z`.

``opt_method="Powell"`` is the default in ``Evaluation``. Powell makes
bounded one-dimensional searches along a set of directions and updates
those directions using the progress over a cycle. ``opt_method="COBYLA"``
uses nearby trial values to build local linear approximations to the
objective and inequality constraints, then searches within a trust region.
PyRth passes separate bounds on the breakpoint coordinates to Powell and
explicit endpoint and ordering constraints to COBYLA. Both use a
nominal resistance interval from :math:`10^{-4}` K/W to 1.3 times the last target
sample. Let :math:`c_-` and :math:`c_+` be the smallest and largest seed
log-capacitance coordinates, with span :math:`d=c_+-c_-`. The interval
is :math:`[c_--0.35d,\ c_++2d]`. For a one-section seed this interval
collapses to the seed log capacitance.
For one section, keep the initial resistance at or below 1.3 times the
last target sample. Above that bound the seed adjustment divides by the
number of sections minus one, and Powell can return a nonfinite resistance.

Both solvers work from scalar objective values without computing a
Jacobian. The RC-line impedance uses complex128 arithmetic. The initial
Foster-to-Cauer conversion follows the arithmetic of the selected
:ref:`conversion method <nid_lanczos>`.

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

PyRth uses the fixed Talbot rule of
`Abate and Whitt (2006), equations (42) and (43) <https://doi.org/10.1287/ijoc.1050.0137>`_.
Set :math:`M=16`, :math:`b=2M/5`, and
:math:`\theta_j=j\pi/M`. The real node uses a half factor. The nodes and
weight factors are

.. math::

   \lambda_0 &= b,\qquad v_0=\tfrac12,\\
   \lambda_j &= b\,\theta_j(\cot\theta_j+\mathrm{i}),\\
   v_j &= 1+\mathrm{i}\bigl(\theta_j(1+\cot^2\theta_j)-\cot\theta_j\bigr),
          \qquad 1\le j<M.

With :math:`W_j=(2/5)e^{\lambda_j}v_j/\lambda_j`, PyRth computes

.. math::

   a(\ln t) &\approx \operatorname{Re}\sum_{j=0}^{M-1}W_j Z(\lambda_j/t),\\
   \frac{da}{dz}(\ln t) &\approx
          \operatorname{Re}\sum_{j=0}^{M-1}\lambda_j W_j Z(\lambda_j/t).

Multiplying each step contribution by its node thus gives its log-slope
contribution. The reported spectrum still comes from the tilted-axis
calculation on the theoretical grid. Its approximation error depends on
``theo_delta`` and ``theo_time_size``. The direct step and slope use the
Talbot sums.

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

For spacings :math:`d_i=z_{i+1}-z_i`, each sample gets half the
interval to its left and half the interval to its right, with a missing
interval treated as zero. Dividing by :math:`z_\mathrm{max}-z_\mathrm{min}`
gives :math:`w_i`. The scale :math:`A` is positive and uses the same
offset-adjusted target as the fit. Multiplying the residual norm by
:math:`A\sqrt{z_\mathrm{max}-z_\mathrm{min}}` recovers the unnormalized
trapezoidal score :math:`o_\mathrm{imp}` for the direct prediction.

For two sections, let :math:`q=\ln(R_1/R_2)`. Then :math:`R_1=e^qR_2`.
The sections must add to :math:`R_\mathrm{tot}`, so

.. math::

   R_2=\frac{R_\mathrm{tot}}{1+e^q},\qquad
   R_1=\frac{R_\mathrm{tot}\,e^q}{1+e^q}.

For example, :math:`q=\ln 2` assigns two thirds to the first section and
one third to the second. Both stay positive at any finite ratio. PyRth
uses the same construction for more sections. If
:math:`q_i=\ln(R_i/R_n)` for :math:`i<n` and :math:`q_n=0`, it sets
:math:`f_i=e^{q_i}/\sum_k e^{q_k}` and :math:`R_i=R_\mathrm{tot} f_i`.
It fits :math:`\ln C_i` and :math:`p=\ln(R_\mathrm{tot}/A)`. The
upper bound :math:`p\le\ln 1.3` assumes the fit window approaches
steady state.

To build the Jacobian, write the impedance of a section as
:math:`F=Z_0(u+h)/(1+hu)`, where :math:`u=Z_L/Z_0` and
:math:`h=\tanh\gamma`. Differentiating with respect to the load at
fixed section parameters gives :math:`F_L=(1-h^2)/(1+hu)^2`.
At fixed load the two logarithmic derivatives are

.. math::

   \frac{\partial F}{\partial\ln Z_0}&=F-Z_L F_L,\\
   \frac{\partial F}{\partial\ln \gamma}&=Z_0\gamma(1-u^2)F_L.

Since :math:`Z_0\propto\sqrt{R/C}` and
:math:`\gamma\propto\sqrt{RC}` at fixed :math:`s`, half the sum of
these expressions gives the derivative with respect to :math:`\ln R_i`.
Half the second expression minus half the first gives the derivative
with respect to :math:`\ln C_i`. Each section's sensitivity is multiplied
by the load derivatives of the upstream sections to give its effect at the
source. PyRth sums those contributions with the same Talbot weights as
for the step. In the numerical cascade, when the real part of
:math:`\gamma` exceeds 20, PyRth uses :math:`h=1` and the load derivative
vanishes.

Let :math:`J_{R,i}` be the resulting derivative of the step with respect
to :math:`\ln R_i`. Increasing :math:`p` increases every log resistance
equally, so the step derivative with respect to :math:`p` is
:math:`\sum_i J_{R,i}`. Increasing :math:`q_j` gives a derivative
:math:`J_{R,j}-f_j\sum_i J_{R,i}` because the fractions share a common
denominator. The residual Jacobian applies the same
:math:`\sqrt{w_i}/A` row scale as the residual. On dense traces PyRth
can evaluate the step and Jacobian on a coarser log-time grid with at
most 0.08 log units between points, then cubic-spline interpolate both.
Every measurement keeps its original trapezoidal weight.

The trust-region solver uses this Jacobian to predict how a bounded
parameter update will change the residual. It compares predicted and
evaluated improvement to set the size of the next search region.

PyRth logs the impedance score for the initial line, refined line and
response reconstructed from the original identification spectrum. A lower
score shows closer agreement with the observed step. Similar scores can
arise from structures with different boundaries, especially near the
ends of a limited observation window. Changes in those boundaries across
replicas or model orders help reveal which interfaces the data resolve.
For an exact example, two adjacent sections of :math:`(2,4)` and
:math:`(3,6)` in K/W and J/K share the same :math:`C/R` and hence
the same :math:`Z_0`. With :math:`Z_L=Z_0\tanh\gamma_2` in the
first section, the loaded recursion reduces by the addition rule for
:math:`\tanh` to :math:`Z_0\tanh(\gamma_1+\gamma_2)`. That is
the impedance of the single :math:`(5,10)` section. Both give about
0.798 K/W at 1 s. The step therefore contains no information about the
location of that interface.

For TRF, set ``opt_max_nfev`` to a positive integer to limit residual
evaluations (default 1,000). Each evaluation compares the prediction to
the entire fit trace. If the fit reaches its limit before convergence, PyRth logs
a warning and returns the fit. Inspect ``module.optimization_result``
for the termination message and the evaluation count (``nfev``).
PyRth also warns when a converged fit reaches the total-resistance bound.
When optimization is used in bootstrap, fits returned with warnings still
contribute to the aggregate. Check the warnings when interpreting the bands.


An independent check on the forward calculation
-------------------------------------------------

A single section terminated at a fixed temperature has an independent
solution as a sum of diffusion modes. After a unit heat-flow step, the
steady temperature profile is :math:`R(1-\xi)`, where :math:`\xi` runs
from zero at the source to one at the sink. Subtract the time-dependent
temperature from this steady profile. The difference starts at the
steady profile and decays with zero flux at the source and zero
temperature at the sink. Its modes are :math:`\cos(u_n\xi)` with
:math:`u_n=\pi(n+1/2)`: the derivative is zero at :math:`\xi=0` and the
value is zero at :math:`\xi=1`. The decay time is :math:`RC/u_n^2`.
Projecting :math:`1-\xi` onto each cosine gives :math:`2/u_n^2` because
the projection integral is :math:`1/u_n^2` and the squared cosine
integrates to :math:`1/2`. At the source every cosine is one. With
:math:`x=t/(RC)`, the resulting step and log-time slope are

.. math::

   Z_\mathrm{step}(t) &= R\left(1-\sum_{n=0}^\infty
                                  \frac{2}{u_n^2}e^{-u_n^2 x}\right),\\
   \frac{dZ_\mathrm{step}}{d\ln t}(t) &= 2Rx\sum_{n=0}^\infty e^{-u_n^2 x}.

At very early times the semi-infinite square-root solution above
avoids subtracting two nearly equal step terms. Near steady state
the slowest mode gives an exponentially decaying derivative.

For a section with :math:`R=2` K/W and :math:`C=3` J/K, a forward check
used 801 logarithmically spaced times from :math:`10^{-8}RC` to
:math:`100RC`. The 16-node Talbot calculation differed from the
independent reference by at most :math:`3.8\times10^{-11}` K/W in the
step and :math:`2.9\times10^{-9}` K/W in its log-time slope. The
tilted-spectrum reconstruction on the same interval, with the
30,000-point, 0.5-degree settings, differed by up to
:math:`9.8\times10^{-3}` K/W and :math:`4.6\times10^{-3}` K/W,
respectively. This compares forward calculations with the section
parameters held fixed. The difference can affect a fit, where the
optimizer is free to change the section values.

A lumped Cauer element puts :math:`C_i` at a single node. Its impedance
recursion is :math:`Z_i=1/(sC_i+1/(R_i+Z_{i+1}))`, starting from
:math:`Z_{n+1}=0`. It also adds the resistances at DC. At early times
its first capacitance gives a step proportional to :math:`t`,
while a uniform distributed section gives a step proportional to
:math:`\sqrt{t}`. The distributed optimizer consequently fits a
different physical model from a direct fit of lumped Cauer elements.


.. _bootstrap_uncertainty:

.. _bootstrap-variability:

How much do the fitted results change when the noise changes?
-------------------------------------------------------------
``Evaluation.bootstrap_module`` generates ``repetitions`` impedance
traces and refits the chosen estimator on each one. Set ``evaluation_type``
to ``"bootstrap_standard"`` to repeat identification or
``"bootstrap_optimization"`` to repeat identification and refinement.
Standard bootstrap summarizes the smoothed identification curves. The
optimization variant summarizes the responses of the fitted RC lines.
``random_seed`` makes the draws repeatable. Each replica uses the
reference times and adds independent Gaussian noise to its reference
center,

.. math::

   a_b(t_i)=a_\mathrm{center}(t_i)+\sigma\epsilon_{bi},
   \qquad \epsilon_{bi}\sim\mathcal N(0,1).

PyRth passes every replica as an impedance trace. With
``deconv_mode="ridge"`` and ``ridge_penalty=None``, it uses the reference to
select the penalty and holds it fixed across replicas. With
``deconv_mode="bounded_refit"``, an automatic seed penalty is selected on
each replica. The observability-weighting setting comes from the fit
parameters.

* ``bootstrap_mode="from_data"`` starts with the smoothed identification
  curve on the processed measurement times, including when the completed
  fits will be refined RC lines. With ridge, bounded refit, compact
  Foster, ``poles_or_line``, both direct Cauer methods, covariance-aware
  LOWESS or monotone spline, let :math:`e_i` be the
  measured impedance minus the smooth curve. The noise width is the
  population standard deviation
  :math:`\sqrt{\sum_i(e_i-\bar e)^2/N}`, where :math:`N` is the number
  of samples and :math:`\bar e` is their mean residual. With
  LOWESS/SURE, PyRth fits a Gaussian to the 30-bin residual histogram
  and uses the magnitude of the fitted width. A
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
applies to the derivative and bin masses on their respective common
grids. Movable or ladder-derived poles can fall off grid. For the ensemble
spectrum a pole contributes its resistance to the first bin whose log
time constant is at least that of the pole, using an endpoint bin if
outside the grid. For cumulative spectrum bands, PyRth sums bin masses
within each replica before taking percentiles. For example, replicas with
bin masses :math:`(0,2)`, :math:`(1,1)` and :math:`(2,0)` K/W
all give 2 K/W at the last cumulative bin. The 10th and 90th percentiles
there are both 2 K/W, though each individual bin spans 0.2 to 1.8 K/W
between its 10th and 90th percentiles.

For structure bands, PyRth uses 10,000 evenly spaced points from the
earliest starting resistance to the largest ending resistance among
the replicas. At each point it linearly interpolates the curves that
have started and holds their final capacitance beyond their last sample.
For example, consider curves with endpoints at 2 K/W and 4 K/W and final
capacitances 2 J/K and 8 J/K. If the second curve gives 6 J/K at 3 K/W,
the median at 3 K/W is the average of 2 and 6, or 4 J/K.

These are pointwise intervals under the independent, common-width
Gaussian noise model. Coverage for an entire curve is a different
quantity. Calibration uncertainty, time-correlated noise and estimator
bias can affect the real error.

.. _comparison_metrics:

Comparison with a known structure
---------------------------------
``Evaluation.comparison_module`` uses a simulated impedance trace to
test recovery of a known RC line. With ``evaluation_type="standard"``
or ``"optimization"``, one theoretical response supplies the trace and
reference for every variant. Set ``input_mode="impedance"`` for that
trace. With a bootstrap evaluation type, each variant draws from its
own theoretical reference and PyRth compares the pointwise median
cumulative spectrum and structure against that reference.

Name the settings to vary in ``iterable_keywords`` and supply
equal-length sequences for them. The sweep pairs corresponding entries.
For example, ``opt_model_layers=[2, 4]`` and
``opt_method=["Powell", "trf"]`` give a two-section Powell fit and a
four-section TRF fit when both settings are named. On bootstrap rows
with the same reference trace, use the same ``random_seed`` and
``repetitions`` to compare fits on the same simulated perturbations.

To read a cumulative spectrum, add up the resistance of every branch
whose log time constant is at or below :math:`\zeta`. For the 1 s and 3 s
branches with 1 K/W each, the ideal total is zero before :math:`\zeta=0`,
1 K/W from zero to just below :math:`\ln 3`, then 2 K/W. The three
scores measure different aspects of the result.

* :math:`m_R=\bigl[\int (R_{\Sigma,\mathrm{fit}}-R_{\Sigma,\mathrm{ref}})^2
  \,d\zeta\bigr]^{1/2}` compares the cumulative spectra. PyRth uses
  linear interpolation on the union of both grids inside their common
  log-time-constant interval, then applies the trapezoidal rule. This
  measures how much resistance has accumulated by each time constant.
  For bounded refit, compact Foster, ``poles_or_line`` and the two direct
  Cauer fits, the comparison
  inserts a point just before each pole to preserve its jump during
  interpolation. The cumulative curve extends at least one natural-log
  unit beyond each end of the observation window. The number of response
  queries cannot move these poles. Bootstrap summaries use shared bins
  because each replica can have different poles. The separate
  :ref:`six-case benchmark <six_case_benchmark>` integrates staircases
  on a fixed domain.
  For two bins at 1 and 3 s, masses :math:`(1,1)` and :math:`(2,1)`
  K/W differ by 1 K/W in cumulative resistance across the shared
  interval. Their score is :math:`\sqrt{\ln 3}\approx 1.048` K/W.
* :math:`m_S=\int |\ln(C_{\Sigma,\mathrm{fit}}/C_{\Sigma,\mathrm{ref}})|
  \,dR_\Sigma` compares cumulative capacity at equal resistance. It
  runs from the reference resistance at minimum capacitance to the first
  recovered capacitance maximum. The upper limit is the first crossing
  of :math:`10^6` J/K if reached sooner. PyRth interpolates capacity linearly,
  adds the origin if a curve starts above zero resistance, and extends the
  final theoretical segment if necessary. It caps both capacities at
  :math:`10^6` J/K and integrates with one million equal-width midpoint
  samples. A factor-of-two error over a 0.4 K/W interval below the cutoff
  contributes :math:`0.4\ln 2\approx0.277` K/W.
* :math:`\Delta R_\Sigma=|R_{\Sigma,\mathrm{fit}}^{\mathrm{end}}
  -R_{\Sigma,\mathrm{ref}}^{\mathrm{end}}|` compares the last resistances
  of the two structure curves. These endpoints are taken before applying
  the integration cutoff used by :math:`m_S`.

The comparison result exposes one score per variant in each of
``time_const_comparison``, ``structure_comparison`` and
``total_resist_diff``. Read :math:`m_S` with the endpoint error. A short
recovered curve can have small log-capacitance error over the interval
it covers while missing substantial resistance. For bootstrap comparisons, the resistance grid
ends at the largest endpoint across replicas, so
:math:`\Delta R_\Sigma` uses that endpoint. The reported comparison
scores are distances from the summary curves to the reference.
On measured data with unknown internal structure, :math:`o_\mathrm{imp}`
measures agreement within the fitted window.

.. _step_estimators:

Estimating a thermal step and its derivative
============================================

For positive native times :math:`t_i`, write :math:`x=\ln t`. A passive
Foster model with positive time constants :math:`\tau_j` and nonnegative
thermal resistances :math:`R_j` gives

.. math::

   Z(t)=\sum_j R_j(1-e^{-t/\tau_j}),\qquad
   g(x)=\frac{dZ}{d\ln t}=\sum_j R_j(t/\tau_j)e^{-t/\tau_j}.

The ordinary impulse response is :math:`dZ/dt=g(\ln t)/t`. Both equations
can be evaluated at the actual first and last measured times. PyRth fits
the observed step and derives its slope from the fitted curve. The slope
contains information from those same observations.

Dense passive ridge
-------------------

Set ``deconv_mode="ridge"``. PyRth places candidate :math:`\ln\tau_j`
on a uniform grid from :math:`x_1-1` to :math:`x_n+1`. Its target spacing
is 0.12 natural-log units, limited to 20--320 candidates. Write
:math:`A_{ij}=1-e^{-t_i/\tau_j}` and let :math:`P=I-\mathbf{1}\mathbf{1}^T/n`
subtract the mean across observations. For a fixed amplitude vector, the
least-squares measurement level is :math:`b=\bar y-\bar A R`. Profiling
that level yields

.. math::

   \min_{R\ge 0}
   \frac{\|P(AR-y)\|_2^2}{n} +
   \sum_j\lambda_j^2 R_j^2 .

Use ``ridge_penalty`` to set the base :math:`\lambda`. The unweighted
preset uses 0.002. Set ``ridge_observability_weighted=True`` to use the
weighted preset, whose base is 0.006. With
:math:`s_j=\|P A_{:j}\|_2/\sqrt{n}` the weight is

.. math::

   \lambda_j = \lambda\left[
   1+4\max\left(\frac{0.3}{\max(s_j,0.03)}-1,0\right)\right].

A very fast branch can have almost the same value at every measured time,
so centering greatly reduces its column norm. A very slow branch can also
have a small column norm because little of its rise is observed. The
weight discourages assigning substantial mass to such columns. A measurement
offset and the already-saturated resistance of a sufficiently fast mode
can be indistinguishable in a single observed window. PyRth stores the
fitted level in ``step_offset`` and uses only the passive masses in the
Foster ladder, Cauer conversion, and thermal impulse response. Downstream
RC-line refinement of a ridge fit also subtracts this level from its
observations before fitting the physical model.

For long traces PyRth reduces blocks of the centered augmented least-squares
matrix to a QR factor. Orthogonal transformations preserve the residual norm
and the nonnegative optimization still acts on the same resistance coefficients.

Compact Foster fitting
----------------------

Set ``deconv_mode="compact_foster"`` and specify the maximum branch count
with ``compact_order``. Here the time constants move. The fit normalizes
time by the final recorded time and impedance by the absolute median of the
last five samples. At each trial :math:`u=(\ln\tau_1,\ldots,\ln\tau_k)`,
solve a bounded linear least-squares problem for the resistances and use
its residual in a trust-region search over :math:`u`. Each normalized
resistance lies in :math:`[0,2]` and the physical response starts from zero.

This is variable projection. On an active set of free resistances, the
Jacobian includes both the projection of each column derivative away from
the free column space and a residual-dependent term. If
:math:`E=A R-y` and :math:`D_j=\partial A_{:j}/\partial u_j`, then for a
free column the derivative is

.. math::

   J_j=(I-A_F A_F^+)D_jR_j -
        (A_F^+)^T e_j (D_j^T E),

where :math:`e_j` indexes the column among the free amplitudes. Active
bounds are held fixed in this local derivative. One evenly spaced start
and two deterministic stratified starts share a budget of 180 residual
evaluations, including refinement of the best start. Inactive branches are
removed before Cauer conversion. The returned model reports
``step_fit_evaluations`` and ``step_fit_converged``. See the original
`variable projection paper <https://doi.org/10.1137/0710036>`_.

Covariance-aware LOWESS
-----------------------

Select ``derivative_method="covariance_lowess"`` with a derivative-based
inverse such as Bayesian deconvolution. On the native log-time samples,
tricube-weighted local quadratic and cubic fits give a bank of linear
rows for level and slope. Effective support and conditioning checks screen
the rows.

Let :math:`a^T y` be a candidate and :math:`c^T y` a fixed local reference
contrast. For fixed rows and noise covariance :math:`\Sigma`,
:math:`((a-c)^T y)^2-(a-c)^T\Sigma(a-c)` estimates the squared difference
between their expectations. The method pools this proxy near the query,
clips negative estimates, and adds the candidate variance
:math:`a^T\Sigma a`. It combines level and slope risks with slope multiplier
:math:`0.85^2` and uses smooth weights over the candidate rows. The
reference itself can be biased. The resulting score is a local risk proxy
for bandwidth selection. See `Stein's risk-estimation paper
<https://doi.org/10.1214/aos/1176345632>`_.

Short disjoint blocks supply contrasts that annihilate local cubic trends.
Their projected likelihood selects a white or correlated noise model, with
optional smoothly varying marginal deviation. A PCHIP interpolant joins
the selected slopes. Integrating it supplies the level, and the derivative
of the smooth residual correction is added to the slope. Set
``smooth_derivative_endpoints=True`` with this front end for a tapered,
integrated correction at the ends. Bayesian inversion receives the
nonnegative part of the coherent slope on its padded uniform grid.

Integrated monotone spline
--------------------------

Select ``derivative_method="monotone_spline"``. The slope uses a cubic
B-spline basis with nonnegative coefficients. For basis functions
:math:`B_j(x)` define :math:`F_{ij}=\int_{x_1}^{x_i}B_j(u)\,du`. Profiling
a constant gives the fit

.. math::

   \min_{a\ge0} \|P(Fa-y)\|_2^2/n
     + 0.064^2\|\Delta^2 a\|_2^2 .

Nominal knot spacing is 0.45 in natural-log time, with 4--56 intervals
within the observed window. The fitted slope is :math:`\sum_j a_j B_j(x)`;
its integral is monotone. A separate inverse and converter supply the
physical network.

Automatic penalty selection
---------------------------

``deconv_mode="auto"`` fits one dense passive spectrum on the supplied
timestamps. The same estimator handles regular and thin log-time traces
for prediction or Cauer recovery. With no explicit ``ridge_penalty``,
the default sets :math:`\lambda=0.006` for a noise proxy at or above 0.4%
of the measured impedance range and :math:`\lambda=0.002` below it.

For :math:`x_i=\ln t_i`, let
:math:`w_i=(x_i-x_{i-1})/(x_{i+1}-x_{i-1})`. The standardized residual
and estimated noise fraction are

.. math::

   u_i = \frac{y_i-(1-w_i)y_{i-1}-w_i y_{i+1}}
                {\sqrt{1+(1-w_i)^2+w_i^2}},\qquad
   \widehat f =
   \frac{1.4826\,\operatorname{median}_i|u_i-\operatorname{median}_j u_j|}
        {\max_i y_i-\min_i y_i}.

The denominator of :math:`u_i` accounts for the three independent
sample errors when the signal is locally linear. Curvature can raise
this proxy on a thin grid, and correlated noise can lower it. For
repeated timestamps, the selector uses the mean level at each distinct
time and the spectrum fit retains every observation. Fewer than three
distinct times gives the lower penalty. A constant step has a zero
noise proxy. Sampling and terminal-rise statistics in ``step_selection``
are diagnostics. The penalty rule uses the noise proxy alone.

.. _adaptive_ridge_evaluation:

Adaptive ridge evaluation
-------------------------

On 64 synthetic reference networks, the benchmark compared the default with
fixed penalties of 0.002 and 0.006 across two time grids and four noise
levels (512 paired inputs). All three methods used the same positive Foster
fit and Lanczos converter. The :download:`grid and noise summary
<../../../benchmarks/standard_step/results/ridge_default/summary.csv>` reports
structure and spectrum errors, and the :download:`paired comparisons
<../../../benchmarks/standard_step/results/ridge_default/paired-effects.csv>`
give differences against each fixed penalty. To reproduce the comparison from
the repository root, run ``python -m benchmarks.standard_step.ridge_default
--out ridge-results``.

Explicit LOWESS/SURE
--------------------

Use ``derivative_method="tuned_lowess_sure"`` for the repaired
first-order LOWESS/SURE window selector. It has a 35-sample minimum,
half-span bounds of 0.35--3.0 natural-log units, and analytic leverage.
Set ``expected_var`` to the noise standard deviation in impedance units.
The low-noise setting reduces the SURE variance penalty, which can favor
narrower windows when the sampling provides sufficient local support.
Minimum support, window bounds and endpoint geometry still affect the
derivative. The SURE score targets the fitted step level. Derivative error
and Cauer error after Bayesian inversion need separate checks.

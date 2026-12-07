.. _step_estimators:

Estimating a thermal step and its derivative
============================================

A step fit assigns a share of the measured rise to each of several time
scales. The :ref:`two-branch example <two_branch_step>` gives each time
scale one resistance. In the general formula below, :math:`j` counts the
branches. For each one, multiply its final height :math:`R_j` by the
fraction of the rise completed at time :math:`t`, then add:

.. math::

   Z(t)=\sum_j R_j(1-e^{-t/\tau_j}).

To see *when* the curve rises, calculate its slope. Differentiating a single
branch with respect to seconds gives :math:`(R_j/\tau_j)e^{-t/\tau_j}`.
On a plot whose horizontal coordinate is :math:`x=\ln(t/1\,\mathrm{s})`,
equal distances represent equal ratios of times. Since :math:`dt/dx=t`,
the chain rule multiplies the ordinary slope by :math:`t`:

.. math::

   g(x)=\frac{dZ}{dx}=\frac{dZ}{dt}\frac{dt}{dx}
       =\sum_j R_j(t/\tau_j)e^{-t/\tau_j}.

For a 1 K/W branch with :math:`\tau=3` s, at 3 s the ordinary slope is
:math:`e^{-1}/3\approx0.123` K/W per second. Its log-time slope is three
times as large numerically, about 0.368 K/W per unit of natural-log time.
The standard fit returns the step and the log-time slope from the same
branch parameters. Dividing the latter by time gives the ordinary impulse
response used for temperature prediction.

Dense passive ridge
-------------------

Suppose the time constants are fixed. At each measured time we can calculate
the fraction completed by every candidate branch. Put these fractions in
a table :math:`A`. Row :math:`i` corresponds to a measurement time and
column :math:`j` to a candidate time constant. Entry
:math:`A_{ij}=1-e^{-t_i/\tau_j}` is one of the numbers such as 0.632 in
the worked example. Multiplying each column by its resistance and summing
across a row predicts one sample. :math:`AR` means all those predictions
together.

**The origin of supplied impedance.** With ``input_mode="impedance"``,
the supplied times are elapsed times from the step and the supplied levels
are already thermal impedance. Every branch starts at zero when :math:`t=0`.
If the first sample is at a later time, its value includes the rise before
that time. Ridge fits those original timestamps and values, including the
first sample. The zero follows from the model equation and introduces no
extra observation or early continuation.

**Why add a penalty?** Suppose two candidate branches rise at practically
the same time. The data mostly constrain their *sum*. In the limiting case
of identical curves, heights of 2 and 0 K/W predict exactly the same step
as heights of 1 and 1 K/W. Their sums of squares are 4 and 2, respectively.
A ridge penalty gives the shared assignment a lower cost when the penalties
are equal. This explains why one broad group of fitted branches can describe
a single feature in the data.

The solver chooses nonnegative resistances to minimize

.. math::

   \underbrace{\frac{\|AR-y\|_2^2}{n}}_{\text{mean squared prediction error}}
   +\underbrace{\sum_j\lambda_j^2 R_j^2}_{\text{ridge penalty}}.

Here :math:`y` is the vector of supplied impedance values and :math:`n`
is the number of samples. :math:`\|v\|_2^2` means to square each entry
of the vector :math:`v` and add the squares.
Increasing :math:`\lambda_j` makes a large resistance on that branch more
costly. The default chooses the penalty from the observed trace as described
under :ref:`ridge_penalty_selection`. For explicit ``deconv_mode="ridge"``
the same fit uses a fixed penalty. The grid spans :math:`x_1-1` to
:math:`x_n+1` in log time, with target spacing 0.12 and 20--320 candidates.

Use ``ridge_penalty`` to set the base :math:`\lambda`. The unweighted
preset uses 0.002. Set ``ridge_observability_weighted=True`` to use the
weighted preset, whose base is 0.006. Let :math:`P` subtract the sample mean. With
:math:`s_j=\|P A_{:j}\|_2/\sqrt{n}` the weight is

.. math::

   \lambda_j = \lambda\left[
   1+4\max\left(\frac{0.3}{\max(s_j,0.03)}-1,0\right)\right].

A very fast branch can have almost the same value at every measured time.
A very slow branch can also vary little because little of its rise is
observed. The optional weight penalizes both cases using column variation.
The unweighted default still uses the supplied impedance levels when fitting
their amplitudes.

**When ridge fits a constant.** For impedance constructed from temperature,
voltage, or T3Ster inputs, ridge retains the profiled measurement level
:math:`b`. For fixed resistances, the minimizing constant is the mean
residual:

.. math::

   \frac{d}{db}\sum_i\big[(AR)_i+b-y_i\big]^2
      =2\sum_i\big[(AR)_i+b-y_i\big]=0
   \quad\Longrightarrow\quad b=\bar y-\overline{AR}.

A bar denotes the sample mean. Substituting this value replaces :math:`AR-y` in the objective by
:math:`P(AR-y)`. A constant and an already-saturated fast branch can give
nearly identical levels across the observed window. PyRth stores the fitted
constant in ``step_offset`` for prediction. The physical spectrum, Cauer
ladder, and thermal impulse response use the passive masses. Downstream
RC-line refinement subtracts the fitted constant from the observations used
for that physical fit.

**Total thermal resistance.** The fitted physical total is
:math:`R_\infty=\sum_j R_j`. At the final time :math:`t_n`, the model's
remaining rise is :math:`\sum_j R_j e^{-t_n/\tau_j}`. A good fit through
:math:`t_n` can still allow different slow tails and different totals. If
the true record extends to five times the slowest time constant, at most
:math:`e^{-5}\simeq 0.674\%` of its true resistance remains in the rise.
This bound describes the true step and does not guarantee fit accuracy.
After an early cut, the fitted fast resistance can be accurate even when
its exact time constant is unresolved.

For long traces PyRth reduces blocks of the least-squares matrix to a QR
factor. Orthogonal transformations preserve the residual norm, and the
nonnegative optimization still acts on the same resistance coefficients.

Compact Foster fitting
----------------------

Suppose we want a network small enough to put into a circuit simulator.
Two branches require four numbers, one height and one time constant per
branch. Try time constants of 1 and 3 s. That choice fixes the table
:math:`A`, so the best allowed heights can be found by a linear fit.
Now try 1 and 5 s, rebuild the table, and fit both heights again. Compare
the two sets of prediction errors *after* each has had its best heights.
With just the two readings in the example, both choices fit exactly.
A sufficiently precise reading at 10 s would distinguish them. On a trace we compare the
errors over all the available fit samples. This is **variable projection**:
the outer search chooses times, and the inner fit chooses heights.

Set ``deconv_mode="compact_foster"`` and specify the maximum branch count
with ``compact_order``. Here the time constants move. The fit normalizes
time by the final recorded time and impedance by the absolute median of the
last five samples. For this search write :math:`u_j=\ln(\tau_j/t_\mathrm{last})`.
At each trial set of log time constants,
solve a bounded linear least-squares problem for the resistances and use
its residual in a trust-region search over :math:`u`. Each normalized
resistance lies in :math:`[0,2]` and the physical response starts from zero.

**How does the search know which way to move a time constant?** It uses a
Jacobian, a table showing how each sample error responds to a small change
in each log time constant. Two changes happen together. Moving a time
constant changes the shape of its column. Re-fitting the heights changes
how the columns add up. The search needs their combined effect.

Write :math:`E=AR-y` for the vector of sample errors and :math:`A_F` for
the columns whose heights are free to move between their bounds. At the
best heights, a small change in any free height has zero first-order effect
on the sum of squared errors. Differentiating that sum with respect to a
height gives twice the sum of its column entries times the errors.
Writing these sums together gives :math:`A_F^T E=0`. Here the superscript
:math:`T` transposes a table, exchanging its rows and columns.

Consider one free branch. As its time constant increases, its curve rises
more slowly. Put :math:`q=t/\tau_j`. Then :math:`dq/du_j=-q`, so the change
in its column :math:`1-e^{-q}` per unit increase in :math:`u_j` is
:math:`D_j=-q e^{-q}` at each sample. Call the resulting change in all
sample errors :math:`J_j=\partial E/\partial u_j`. The product rule gives

.. math::

   J_j=D_j R_j + A_F\frac{\partial R_F}{\partial u_j}.

The first term moves the curve at its old height. The second changes the
heights when we refit them. This second change lies along the free
columns. The part of :math:`D_j R_j` perpendicular to all those columns
therefore passes straight through to :math:`J_j`.

For the part *along* the columns, differentiate :math:`A_F^T E=0`. Only
column :math:`j` changes shape, so the product rule now gives
:math:`e_j(D_j^T E)+A_F^T J_j=0`. Here :math:`e_j` places the number
:math:`D_j^T E` in position :math:`j` among the free columns and puts
zeros elsewhere. Combining the perpendicular and parallel parts gives

.. math::

   J_j=(I-A_F A_F^+)D_jR_j - (A_F^+)^T e_j (D_j^T E).

:math:`I` leaves a vector unchanged. :math:`A_F^+` is the least-squares
pseudoinverse: it gives the coefficients for a closest fit using the free
columns. Thus :math:`A_F A_F^+` keeps the part along those columns and
:math:`I-A_F A_F^+` keeps the rest. The last term is the solution along
the columns to the differentiated condition above. On an exact fit
:math:`E=0`, so that correction vanishes. This calculation describes a
small change for which the same heights remain free and the rank stays fixed.

One evenly spaced start and two deterministic stratified starts share a
budget of 180 residual evaluations, including refinement of the best start.
Inactive branches are removed before Cauer conversion. The returned model reports
``step_fit_evaluations`` and ``step_fit_converged``. See the original
`variable projection paper <https://doi.org/10.1137/0710036>`_.

Covariance-aware LOWESS
-----------------------

A local slope uses several nearby samples. If the instrument reads high
twice in a row, those two readings can carry much the same error.
Averaging two independent readings with noise variance :math:`\sigma^2`
gives variance :math:`\sigma^2/2`. If their errors are identical the
average still has variance :math:`\sigma^2`. The covariance matrix
:math:`\Sigma` records how errors vary together. The expression
:math:`a^T\Sigma a` below applies this calculation to any weighted
combination of samples, including the weights of a local slope estimate.

Select ``derivative_method="covariance_lowess"`` with a derivative-based
inverse such as Bayesian deconvolution. On the native log-time samples,
tricube-weighted local quadratic and cubic fits give a bank of linear
rows for level and slope. Effective support and conditioning checks screen
the rows.

A row :math:`a` is a list of sample weights. For example,
:math:`a=(0.5,0.5)` gives :math:`a^T y=(y_1+y_2)/2`. At the same
location the method makes a reference estimate :math:`c^T y` by linear
interpolation for a level or a local quartic fit for a slope. Call their
difference :math:`d=(a-c)^T y`. It includes both a systematic difference
and measurement noise. For fixed weights the mean square of a noisy
difference obeys

.. math::

   \mathbb{E}[d^2]=(\mathbb{E}[d])^2+\operatorname{Var}(d),\qquad
   \operatorname{Var}(d)=(a-c)^T\Sigma(a-c).

This explains the subtraction in the score: :math:`d^2-\operatorname{Var}(d)`
estimates the squared systematic difference from the reference. PyRth pools
that estimate over nearby samples, clips negative estimates to zero, and
adds the candidate's own noise variance :math:`a^T\Sigma a`. It combines level and slope risks with slope multiplier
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

Here we build a rising curve by choosing its slope first. Over a short
interval, the rise is its average slope times the interval width. On the
log-time axis the width from 1 to 2 s is :math:`\ln 2`. An average slope
of 0.5 K/W on that interval therefore adds :math:`0.5\ln 2\approx0.347`
K/W to the step. Integrating a nonnegative slope in this way produces a
step that can flatten or rise. Each column of :math:`F` below accumulates
the area under one smooth, local slope shape. Its coefficient :math:`a_j`
sets how much of that shape to use. The second-difference penalty limits
changes in successive increments. For three adjacent coefficients, compute
:math:`\Delta^2 a_j=(a_{j+2}-a_{j+1})-(a_{j+1}-a_j)`. The coefficients
(0, 2, 4) give zero because both increments are 2. For (0, 2, 8) the
increments are 2 and 6, so this triple contributes :math:`4^2` to the
sum of squared second differences.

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

.. _ridge_penalty_selection:

Automatic penalty selection
---------------------------

How can the fit estimate noise from one trace? Take three samples equally
spaced in log time, for instance at 1, 2 and 4 s. If the end values are
1.00 and 1.20 K/W, a straight line between them predicts 1.10 K/W in the
middle. A middle reading of 1.13 K/W leaves a discrepancy of 0.03 K/W.
PyRth repeats that calculation across the trace. The weights below handle
unequal spacing. With independent errors of variance :math:`\sigma^2`,
the middle reading contributes :math:`\sigma^2` to the discrepancy's
variance, and averaging its two neighbors contributes :math:`\sigma^2/2`.
Dividing by :math:`\sqrt{1.5}` puts the equally spaced discrepancy back on
the scale of one reading. The square root in the general formula does the
same for unequal spacing. PyRth uses a median-based estimate of the size
of these discrepancies to choose the penalty.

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

For the zero-at-origin fit, the mean structure-function error :math:`m_S`
was 2.758 K/W with the automatic penalty, 2.665 with fixed 0.002, and
2.848 with fixed 0.006. This score accumulates the absolute difference in
log capacitance along the resistance axis. The lighter fixed penalty had
the lowest pooled mean on this panel. The :ref:`measured benchmark
<public_standard_step_benchmark>` tests step prediction in withheld bands.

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

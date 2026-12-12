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

.. _dense_ridge_fit:

.. _dense-passive-ridge:

Fitting positive resistances on a fixed grid with ridge
-------------------------------------------------------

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
that time. Ridge fits the supplied timestamps and levels, including the
first sample. The zero follows from the model equation and introduces no
extra observation or early continuation. If you explicitly enable
:ref:`early impedance normalization <nid_early_normalization>`, ingest
rescales the levels before they reach the fit.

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
costly. ``deconv_mode="ridge"`` is the default step estimator. With
``ridge_penalty=None`` it chooses the base penalty from the observed trace
as described under :ref:`ridge_penalty_selection`. Give ``ridge_penalty``
a positive numeric value to fix that base penalty. The grid spans
:math:`x_1-1` to :math:`x_n+1` in log time, with target spacing 0.12 and
20--320 candidates.

**Solve for one branch by hand.** Suppose one time constant is known.
Record the step at :math:`t=\tau\ln 2,\tau\ln 4,\tau\ln 8`. The fractions
completed by these times are :math:`a=(1/2,3/4,7/8)`. For a true height
of 2 K/W the three readings are :math:`y=2a`. Suppose we try a height
:math:`R`. The cost for this single column is the mean squared error plus
:math:`\lambda^2 R^2`. Differentiating with respect to the height gives

.. math::

   0=\frac{2}{n}\sum_i a_i(a_iR-y_i)+2\lambda^2R
   \quad\Longrightarrow\quad
   R=\max\!\left(0,\frac{\sum_i a_i y_i}{\sum_i a_i^2+n\lambda^2}\right).

The maximum enforces a passive branch: a negative unconstrained optimum
is replaced by zero. Here :math:`\sum a_i^2=101/64` and
:math:`\sum a_i y_i=202/64`. With no penalty the height is 2 K/W. To
make the effect visible by hand, try :math:`\lambda=1/4`. The denominator
grows by :math:`3/16` and the estimate shrinks to
:math:`202/113\approx1.788` K/W. The package presets below use much smaller
penalties. With many branches their predictions overlap, so their heights
must be fitted together. PyRth appends one extra equation per branch with
residual :math:`\lambda_j R_j` to the data residuals
:math:`(AR-y)/\sqrt n`. The sum of squares of these stacked rows is exactly
the stated objective. A nonnegative least-squares solver chooses the heights.

**How the optional weights change this fit.** With
``ridge_observability_weighted=True``, PyRth increases the branch penalty for
columns that vary little over the observed window. The same choice of base
:math:`\lambda` applies to both weighted and unweighted fits. Let :math:`P`
subtract the sample mean. With
:math:`s_j=\|P A_{:j}\|_2/\sqrt{n}` the weight is

.. math::

   \lambda_j = \lambda\left[
   1+4\max\left(\frac{0.3}{\max(s_j,0.03)}-1,0\right)\right].

To compute :math:`s_j`, take the column's completed fractions, subtract
their mean, then take the root mean square. This measures how much of
that branch's *shape* the timestamps resolve. At :math:`s_j=0.30` the
multiplier is 1. At :math:`s_j=0.15` it is :math:`1+4(2-1)=5`. Thus a
base of 0.006 becomes 0.030 for this branch. The squared penalty for
the same proposed resistance is 25 times as large. These weights apply
to candidate branch heights. Each data residual keeps its original
weight.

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

**How the solve handles a long trace.** PyRth evaluates a branch fraction
as ``-expm1(-t/tau)``. At :math:`t/\tau=10^{-18}`, subtracting the
rounded exponential from one in double precision gives zero, while
``expm1`` gives the completed fraction of about :math:`10^{-18}`.

When the number of observations times the number of candidates exceeds
two million, PyRth reduces the data residual rows in blocks. Write
:math:`X=A/\sqrt{n}` and :math:`b=y/\sqrt{n}` for the uncentered
fit (use :math:`PA` and :math:`Py` for the fit with a constant).
Include the observations as the last column of the block. The joint
factorization :math:`[X\; b]=QT` gives

.. math::

   \|XR-b\|_2^2
   =\left\|Q T\binom{R}{-1}\right\|_2^2
   =\left\|T\binom{R}{-1}\right\|_2^2.

The columns of :math:`Q` are orthonormal, so multiplication by
:math:`Q` preserves length. The same identity lets PyRth keep only the
short factor :math:`T` from each update. Stack the next rows under
that factor and reduce again. After appending the ridge penalty rows,
the nonnegative solve still chooses the original resistance coefficients.

.. _bounded_free_total_refit:

Refitting occupied Foster bands and the total resistance
--------------------------------------------------------

Choose ``deconv_mode="bounded_refit"`` to fit the supplied step in two
passes. The first pass finds groups of positive Foster resistances by ridge.
The second adjusts where each group rises, how broadly it rises, and how
much it contributes. The resulting Foster network goes through the usual
Foster-to-Cauer conversion. The reference Cauer curve used in a benchmark
plays no part in this fit.

**Start with the observed window.** Let :math:`T` be the final retained
timestamp. Construct the ordinary ridge dictionary, retain its points
strictly below :math:`T`, and include :math:`T` itself. For supplied
impedance the model has its physical zero at the step origin. A cut at the
start leaves the first retained timestamp and level in their original
coordinates. The seed follows the same :ref:`ridge penalty rule
<ridge_penalty_selection>` and optional observability weighting as the
default fit. Limiting the slowest candidate to :math:`T`
restricts the possible allocation of resistance to a slowly rising tail.
A physical mode slower than this bound can still contribute to the record.

**Move the occupied bands.** Sort the surviving poles by log time constant
:math:`x_j=\ln(\tau_j/1\,\mathrm{s})` and start a new band when the gap
exceeds 0.18. Within band :math:`b`, let :math:`M_b` be its seed
resistance, :math:`p_j=R_j/M_b` its internal shares and
:math:`c_b=\sum_{j\in b}p_j x_j` its center. The new pole positions are

.. math::

   x'_j=c_b+d_b+w_b(x_j-c_b).

A shift :math:`d_b=\ln(1.2)` makes all time constants in that band
20 percent longer when :math:`w_b=1`. A width of 0.5 halves their
log-distance from the center. For example, equally weighted 1 ms and
1.10 ms branches have a center at 1.049 ms. With zero shift and width 0.5
they move to approximately 1.024 and 1.074 ms. The two positive branches
are still available for conversion. A single-pole band needs only a shift.
The allowed shifts span -0.4 to +0.4 in natural log time and widths span
0.02 to 1.6. Near the upper boundary the fit restricts the combination to
keep the rightmost pole at or below :math:`T` on every evaluation.

**Fit the total as well as the shares.** Adjust a relative log weight
:math:`a_b` for each band, fixing the last to zero to identify the others.
Set :math:`q_b=M_b e^{a_b}/\sum_k M_k e^{a_k}`.
The fitted mass of branch :math:`j` is :math:`R'_j=S q_b p_j`, where
:math:`S>0` is a freely fitted total. The relative log weights range from
-1.5 to +1.5. Thus a change to the terminal level
can adjust :math:`S` while a change near a knee can move or resize a band.
The nonlinear least-squares objective for supplied impedance is

.. math::

   \sum_i\left[\sum_j R'_j(1-e^{-t_i/\tau'_j})-Z_i\right]^2.

The optimizer starts at the ridge allocation and uses derivatives of this
step equation. For example, a pole's contribution to the derivative with
respect to its log position is
:math:`-R'_j(t_i/\tau'_j)e^{-t_i/\tau'_j}`. Its sign expresses the
delay of the rise when a time constant increases. The solver tests changes
in cost, gradient and parameters with tolerances of :math:`10^{-10}` and
permits up to 350 function evaluations. A fit at the limit returns its
network, with ``step_fit_converged=False`` and the count in
``step_fit_evaluations``. For converted temperature inputs the optimizer
retains the level fitted by the ridge seed. The :ref:`six-case benchmark
<six_case_benchmark>` measures how fitting the step this way affects the
spectrum, structure and terminal resistance.

.. _compact_foster_fit:

.. _compact-foster-fitting:

Fitting a few Foster branches with movable time constants
---------------------------------------------------------

Suppose we want a network small enough to put into a circuit simulator.
Two branches require four numbers, one height and one time constant per
branch. Try time constants of 1 and 3 s. That choice fixes the table
:math:`A`, so the best allowed heights can be found by a linear fit.
Now try 1 and 5 s, rebuild the table, and fit both heights again. Compare
the two sets of prediction errors *after* each has had its best heights.
With just the two readings in the example, both choices fit exactly.
Suppose the additional 10 s reading is 1.96428 K/W, the original
model's prediction to five decimal places. Refit **both** heights to
all three unrounded readings. The 1 and 5 s trial now gives 1.242 and
0.844 K/W with RMS error 0.0184 K/W. The 1 and 3 s trial gives
1 K/W each and reproduces all three readings. This is **variable projection**:
the outer search chooses times, and the inner fit chooses heights.

Set ``deconv_mode="compact_foster"`` and specify the maximum branch count
with ``compact_order``. Here the time constants move. The fit normalizes
time by the final recorded time and impedance by the absolute median of the
last five samples. For this search write :math:`u_j=\ln(\tau_j/t_\mathrm{last})`.
At each trial set of log time constants,
solve a bounded linear least-squares problem for the resistances and use
its residual in a trust-region search over :math:`u`. Each normalized
resistance lies in :math:`[0,2]` and the physical response starts from zero.
In seconds the search spans
:math:`\max(5\times10^{-7}\,t_\mathrm{last},t_\mathrm{first}/e)
\le \tau_j\le e^{0.7}t_\mathrm{last}`. Even its slowest candidate thus
has a time constant of at most about twice the final measurement time.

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

What if branch :math:`j` is at a bound? While it stays at zero height,
moving its time constant changes no sample. At the upper bound its height
stays fixed but its column still changes shape. The other free heights
can absorb the part of :math:`D_j R_j` along their columns, leaving
:math:`(I-A_F A_F^+)D_jR_j`. The last term in the free-branch formula
drops out because column :math:`j` is absent from :math:`A_F`.

One evenly spaced start and two deterministic stratified starts share a
budget of 180 residual evaluations, including refinement of the best start.
Inactive branches are removed before Cauer conversion. The returned model reports
``step_fit_evaluations`` and ``step_fit_converged``. See the original
`variable projection paper <https://doi.org/10.1137/0710036>`_.

.. _covariance_lowess_fit:

.. _covariance-aware-lowess:

Smoothing readings whose noise is correlated
--------------------------------------------

A local slope uses several nearby samples. If the instrument reads high
twice in a row, those two readings can carry much the same error.
Averaging two independent readings with noise variance :math:`\sigma^2`
gives variance :math:`\sigma^2/2`. If their errors are identical the
average still has variance :math:`\sigma^2`. The covariance matrix
:math:`\Sigma` records how errors vary together. The expression
:math:`a^T\Sigma a` below applies this calculation to any weighted
combination of samples, including the weights of a local slope estimate.

Select ``derivative_method="covariance_lowess"`` with a derivative-based
inverse such as Bayesian deconvolution. It requires at least nine
strictly increasing times. On the native log-time samples, tricube-weighted
local quadratic and cubic fits give a bank of linear rows for level and
slope. The method tries several radii and increases them where the
sampling is sparse. Counting readings alone can overstate support when
one weight dominates. For example, four equal weights give an effective
sample count of four under :math:`(\sum_i w_i)^2/\sum_i w_i^2`, while
one positive weight gives one. PyRth uses this count and checks the
conditioning and size of the fitted rows. At a query :math:`x_*` with
trial radius :math:`B`, put
:math:`u=(x-x_*)/B`. A polynomial fitted on this scaled axis has the form
:math:`p(u)=c_0+c_1u+c_2u^2+\cdots`. At the query, :math:`u=0`. Its level
is therefore :math:`c_0` and, since :math:`du/dx=1/B`, its slope is
:math:`c_1/B`. With times and weights fixed, both are linear combinations
of the measured levels. These are the level and slope *rows*.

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
adds the candidate's own noise variance :math:`a^T\Sigma a`. For a
two-reading example, take a mean :math:`a=(1/2,1/2)` and compare it with
the first reading :math:`c=(1,0)`. Suppose both errors have variance
:math:`\sigma^2` and correlation :math:`\rho`. Expanding the weighted
sums gives

.. math::

   \operatorname{Var}[(y_1+y_2)/2]=\tfrac12\sigma^2(1+\rho),\qquad
   \operatorname{Var}[(y_2-y_1)/2]=\tfrac12\sigma^2(1-\rho).

When :math:`\rho` is close to one, the readings can agree closely even
though the mean still contains nearly all their common noise. This is
why both variances enter the score. In general the difference has
variance :math:`a^T\Sigma a+c^T\Sigma c-2a^T\Sigma c`. The last term
accounts for the fact that candidate and reference use the same readings.
The reference itself can be biased. The resulting score is a local risk
proxy for bandwidth selection. See `Stein's risk-estimation paper
<https://doi.org/10.1214/aos/1176345632>`_.

Estimating the covariance from one trace
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first estimate predicts each center reading from the previous two
and next two readings using cubic interpolation. For
interpolation weights :math:`w_k` and independent noise, the prediction
error has variance :math:`\sigma^2(1+\sum_k w_k^2)`. Divide by
:math:`\sqrt{1+\sum_k w_k^2}` and use the median absolute deviation
to estimate one reading's noise standard deviation. PyRth falls back
to this independent-noise estimate if it has fewer than four usable
blocks for comparing covariance models.

For that comparison, PyRth divides the samples into disjoint blocks and
discards blocks that span more than 1.72 log-time units. It forms
orthonormal contrasts :math:`C` on each block. Each row of :math:`C`
is perpendicular to the vectors of constant, linear, quadratic and
cubic values on the actual timestamps. Thus :math:`Cy` removes any
cubic trend in the block. If the original noise has covariance
:math:`\Sigma`, the contrast has covariance :math:`C\Sigma C^T`.
For example, on five equally spaced readings the contrast
:math:`c=(1,-4,6,-4,1)/\sqrt{70}` has variance :math:`\sigma^2` under
independent noise. If correlation is :math:`0.6^{|i-j|}` between
readings :math:`i` and :math:`j`, then :math:`c\Sigma c^T\approx
0.2823\sigma^2`. Differencing can hide noise shared by adjacent readings.

PyRth tests an independent model and a grid of positive correlations.
The correlated model decays as :math:`\rho^{|i-j|}` in sample order.
On sufficiently irregular grids it also tests decay with log-time
distance divided by the median gap. It tries either constant noise
amplitude or an amplitude that changes exponentially across the trace
in log time. For each candidate, factor the contrast covariance at unit
global amplitude as :math:`LL^T`. Solve :math:`Lv=Cy`. The squared
length of :math:`v` would follow a chi-squared law under the candidate
Gaussian model at unit amplitude. Dividing the median squared length
over blocks by the approximate median of that law estimates the global
variance scale. PyRth gives this scale a floor of one fifth of the
independent-noise standard deviation, squared.

How does the method choose between two plausible noise models? For a
block with :math:`d` contrasts, let :math:`r=\|v\|^2` and call the
estimated variance :math:`s^2`. PyRth averages the following cost over
the blocks:

.. math::

   d\ln s^2+2\sum_i\ln L_{ii}
   +(d+7)\ln\!\left(1+\frac{r}{7s^2}\right).

The first two terms charge for the overall size and shape of the
candidate covariance. The last charges for the unexplained contrast.
A very large contrast increases this cost only logarithmically, so a
single outlying block has less influence on the choice. PyRth adds a
penalty for each extra feature (correlation, varying amplitude or
time-based spacing) and chooses the smallest total. If the constant,
independent model wins, it uses the original independent-noise scale.

The resulting covariance enters the risk calculation through products
such as :math:`\Sigma a`. How can PyRth compute one without storing all
pairs of samples? For unit noise amplitude and constant spacing, consider
three weights :math:`a_1,a_2,a_3`. At sample 2 the left-to-right sum is
:math:`a_2+\rho a_1`, and the right-to-left sum is :math:`a_2+\rho a_3`.
Both sums include :math:`a_2`. Subtracting it once gives
:math:`\rho a_1+a_2+\rho a_3`, exactly row 2 of the covariance product.
For longer traces each pass carries the previous sum forward by one
correlation factor. With irregular log-time spacing the factor can vary
at each gap. With varying noise amplitude, PyRth scales the weights
before the passes and the result afterwards. The local polynomial fits
retain their original tricube weights.

Turning local slopes into a step curve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At each query, call the estimated risks of candidate :math:`j` for the
level and slope :math:`L_j` and :math:`G_j`. The method assigns cost
:math:`K_j=L_j+0.85^2 G_j`. With :math:`K_*` the lowest eligible cost and
:math:`s` the estimated noise standard deviation at the query, set
:math:`T=0.42(K_*+0.12s^2)`. Each eligible candidate gets weight

.. math::

   p_j=\frac{\exp[-(K_j-K_*)/T]}{\sum_l\exp[-(K_l-K_*)/T]}.

Two candidates with equal costs get equal weights. If one costs an extra
:math:`T\ln 2` it receives half the weight of the better candidate. The
same :math:`p_j` multiply the candidates' levels and slopes.

A shape-preserving cubic interpolant usually joins the blended slopes.
If there is a large gap between measurements, PyRth skips the queries
inside it and limits the slopes at its sides. On the gap, it uses a
quadratic in the fractional distance :math:`v\in[0,1]` across the gap.
For slopes :math:`g_\ell,g_r` at its sides and the secant :math:`s`
between the corresponding levels, the quadratic is

.. math::

   (1-v)g_\ell+vg_r+6\left(s-\frac{g_\ell+g_r}{2}\right)v(1-v).

The last term vanishes at both ends. Since
:math:`\int_0^1 v(1-v)\,dv=1/6`, the average slope is :math:`s` and
the integrated rise spans the difference between the two levels. For
end slopes of 0.1 and 0.3 K/W per log unit and a rise of 0.4 K/W across
one log unit, the slope at the midpoint is 0.5. This bridge allocates
the rise across a region with no samples.

Let :math:`F(x)` be the integral of the resulting slope, taken from the
first query. Compute the mean residual :math:`b=\overline{y-F(x)}`
at the observed samples, then fit a smoothing spline :math:`r(x)` to
the residuals after subtracting that mean. The returned level and slope
are :math:`F(x)+b+r(x)` and :math:`F'(x)+r'(x)`. Applying the
derivative of the correction keeps the returned slope equal to the
derivative of the returned level.

With ``smooth_derivative_endpoints=True``, PyRth takes the difference
between a Gaussian-smoothed slope and the original. It applies the
untapered correction at each end and tapers it to zero with a half cosine
at the join to the interior. Each join is 1.15 natural-log time units from
the end, or 49% of the observed span on shorter traces. If the interpolated
slope correction is :math:`d(x)` and the join is at :math:`x_j`, add
:math:`d(x)` to the slope and :math:`\int_{x_j}^x d(u)\,du` to the
level on that side.
Both corrections reach zero at the join. The local smoother returned
by ``predict_step(..., native=True)`` retains the signed slope.
Bayesian inversion receives the nonnegative part on a zero-padded
uniform log-time grid.

.. _monotone_spline_fit:

.. _integrated-monotone-spline:

Fitting a rising step by integrating a nonnegative spline
---------------------------------------------------------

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
a constant means that for any trial coefficients the best starting
level is :math:`b=\overline{y-Fa}`: subtract the accumulated rise from
each reading and average what remains. The step at a sample is then
:math:`b+\sum_j F_{ij}a_j`. For example, a 0.50 K/W starting level plus
the 0.347 K/W integrated rise above gives 0.847 K/W at 2 s. Centering
the level residuals (the operation :math:`P`) gives the fit

.. math::

   \min_{a\ge0} \|P(Fa-y)\|_2^2/n
     + 0.064^2\|\Delta^2 a\|_2^2 .

Nominal knot spacing is 0.45 in natural-log time, with 4--56 intervals
within the observed window. The fitted slope is :math:`\sum_j a_j B_j(x)`;
its integral is monotone. A separate inverse and converter supply the
physical network.

.. _ridge_penalty_selection:

.. _automatic-penalty-selection:

How ridge chooses a penalty from the measured noise
---------------------------------------------------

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

For both ``deconv_mode="ridge"`` and ``deconv_mode="bounded_refit"``,
``ridge_penalty=None`` sets :math:`\lambda=0.006` for a noise proxy at
or above 0.4% of the measured impedance range and :math:`\lambda=0.002`
below it. If you supply a numeric penalty, PyRth uses that value instead.

For :math:`x_i=\ln t_i`, let
:math:`w_i=(x_i-x_{i-1})/(x_{i+1}-x_{i-1})`. The standardized residual
and estimated noise fraction are

.. math::

   u_i = \frac{y_i-(1-w_i)y_{i-1}-w_i y_{i+1}}
                {\sqrt{1+(1-w_i)^2+w_i^2}},\qquad
   \widehat f =
   \frac{1.4826\,\operatorname{median}_i|u_i-\operatorname{median}_j u_j|}
        {\max_i y_i-\min_i y_i}.

To carry the calculation through to a decision, take five equally
log-spaced readings of (1.00, 1.10, 1.22, 1.32, 1.42) K/W. The three
middle-minus-neighbor discrepancies are :math:`(-0.01,0.01,0)` K/W.
After dividing by :math:`\sqrt{1.5}` their median is zero and their
median absolute deviation is :math:`0.01/\sqrt{1.5}` K/W. The factor
1.4826 puts this median-based measure on the scale of a Gaussian standard
deviation. Relative to the observed 0.42 K/W rise the estimate is
:math:`1.4826(0.01)/(\sqrt{1.5}\,0.42)=2.88\%`. PyRth selects 0.006.
Repeating with (1.00, 1.10, 1.202, 1.302, 1.402) gives 0.301% and
selects 0.002. This rule chooses between two strengths of the same fit.

The denominator of :math:`u_i` accounts for the three independent
sample errors when the signal is locally linear. Curvature can raise
this proxy on a thin grid, and correlated noise can lower it. For
repeated timestamps, the selector uses the mean level at each distinct
time and the spectrum fit retains every observation. Fewer than three
distinct times gives the lower penalty. A constant step has a zero
noise proxy. The automatic choice records the noise fraction, selected
penalty and reason in ``step_selection``.

.. _adaptive_ridge_evaluation:

.. _adaptive-ridge-evaluation:

How the automatic ridge penalty performed on known networks
-----------------------------------------------------------

The recorded benchmark compared noise-selected ridge with fixed penalties
of 0.002 and 0.006 on 64 synthetic reference networks across two time grids
and four noise levels (512 paired inputs). All three settings used the same
unweighted positive Foster fit and Lanczos converter. See :ref:`synthetic_step_scores` for the reference
networks, finite spectral interval and treatment of missing ladder coverage. The :download:`grid and noise summary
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

.. _when-to-select-the-tuned-lowess-sure-derivative:

.. _explicit-lowess-sure:

Choosing LOWESS/SURE and its noise scale
----------------------------------------

:ref:`LOWESS/SURE <nid_lowess>` is the automatic derivative for
``deconv_mode="bayesian"``, ``"fourier"`` and ``"adaptive_lasso"``. You can
also select it explicitly with ``derivative_method="lowess_sure"``.
It fits local lines to the native measurements and requires at least
four finite samples at strictly increasing times.
``lowess_minimum_support`` is an integer of at least four and defaults to
12. PyRth caps the requested sample count at the number of measurements.

Set ``expected_var`` to the noise standard deviation in impedance units.
Its default is 0.09. A smaller value reduces the SURE variance penalty,
which can favor narrower windows when the measurements provide enough
local support. The SURE score targets the fitted step level. Derivative
error and Cauer error after inversion need separate checks.

The :ref:`six-case benchmark <six_case_benchmark>` uses 12 samples as
the minimum support and estimates the noise scale from the supplied
step. The separate low-noise LOWESS/SURE comparison in
``benchmarks.standard_step.ridge_default`` keeps a minimum support of
35 and uses the injected noise standard deviation to reproduce the
archived settings.

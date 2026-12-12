.. _nid_derivation:

.. _differentiation:

Estimating the slope of a measured thermal step
===============================================

.. _why_differentiation_is_hard:

Why differentiation is hard
---------------------------
A derivative tells us how steeply the step is rising at a particular
time. Suppose two samples only 0.01 s apart differ by 0.005 K/W.
Their difference divided by the elapsed time gives a slope of
:math:`0.005/0.01=0.5` K/W per second. An error of 0.005 K/W in the
second sample alone could produce that entire slope. Subtraction and
division by a small number make even quite small reading errors visible.

A local fit estimates the slope from a neighborhood of samples. A wider
neighborhood averages out more noise, but can include a bend in the step.
A single straight line across that bend will miss the changing slope.
The competing effects are called **variance** (how much the estimate would
move if the noise changed) and **bias** (systematically missing the bend).

**Which slope does PyRth need?**

For :ref:`Fourier <nid_fft_deconv>` or :ref:`Bayesian <nid_bayes_deconv>`
deconvolution we want to know how much the step rises when time grows
by a given *factor*. Write :math:`z=\ln(t/1\,\mathrm{s})`. Since
:math:`\mathrm{d}z/\mathrm{d}t=1/t`, the chain rule gives

.. math::

   h(z)=\frac{\mathrm{d}Z_{\rm th}}{\mathrm{d}z}
       =t\,\frac{\mathrm{d}Z_{\rm th}}{\mathrm{d}t}.

At 2 s an instantaneous slope of 0.5 K/W per second gives
:math:`h=2(0.5)=1` K/W per unit of natural-log time. A 1% increase
in time advances :math:`z` by :math:`\ln(1.01)\approx0.00995`. If
the slope changes little over that interval, the step rises by about
0.010 K/W. The :ref:`standard ridge fit <step_estimators>` obtains
:math:`h` by differentiating its fitted branch curves analytically.

**Why sample spacing matters**

Going from 1 to 2 s covers the same horizontal distance as going
from 2 to 4 s. If a recorder
samples every second, 1 to 2 s occupies :math:`\ln 2\approx0.693` on
this axis, while 10 to 11 s occupies only :math:`\ln(11/10)\approx0.095`.
A fixed log-time window can then contain fewer early readings than late
ones. A recorder that already samples at equal ratios has even log spacing.

For example, a half-width of 0.35 in log time around 1 s reaches from
:math:`e^{-0.35}\approx0.705` s to :math:`e^{0.35}\approx1.419` s.
Around 10 s the corresponding interval is about 7.05 to 14.19 s.
Choosing the width and ensuring enough readings for a fit are two
separate decisions.


.. _nid_lowess:

.. _optimal-regression-filtering:

Choosing a local line width with LOWESS and SURE
------------------------------------------------
**Locally weighted scatterplot smoothing (LOWESS)** fits a line in a
small neighborhood and moves that neighborhood along the step. PyRth
chooses the window width with a score based on **Stein's unbiased risk
estimate (SURE)**. The line supplies a fitted level and a derivative.
See :ref:`step_estimators` for the other ways to obtain the slope.

**From a noisy reading to a local slope**

1. **Model** the samples

   .. math::

      x_i \;=\; s_i \;+\; w_i,

   where :math:`s_i=a(z_i)` is the unknown true impedance at log time
   :math:`z_i` and :math:`w_i` is white noise with variance :math:`\sigma^2`.

2. **Local regression**  
   Choose a candidate window with nominal half-width :math:`L` around
   the query :math:`z_*` on the log-time axis. Its frame begins at the
   first reading at or after :math:`z_*-L` and includes the first
   reading at or after :math:`z_*+L` when available. It can extend to
   meet the minimum sample count or shift at either end of the record.
   The center is normally the first reading at or after the query, with
   the fourth reading as the earliest possible center. A query one
   floating-point step above a native log time uses that reading as its
   center if it is more than one step below the next native log time.
   This handles rounding when a grid point coincides with a measured
   time and keeps the right-side rule between very close readings.
   The adjusted frame includes the center reading. The line is
   evaluated at the original query :math:`z_*`.
   Let :math:`\Delta z` be the distance from
   a sample to the center reading and :math:`B` the largest such distance
   in the actual frame. The **tricube weight** is

   .. math::

      w(\Delta z) \;=\;
      \begin{cases}
        \bigl(1 - |\Delta z|^3/B^3\bigr)^3, & |\Delta z| < B;\\[4pt]
        0,                                  & \text{otherwise}.
      \end{cases}

   A reading at the center receives weight one before the sample-spacing
   factor. The tricube weight falls to zero at the farthest edge. An
   additional factor multiplies it by the log-time gap to the next reading.
   The last reading uses its preceding gap. Suppose the log times are
   :math:`(0,0.2,0.5,0.9,1.3,1.9,2.4)`, the query is 0.65, and the
   candidate half-width is 0.35. The initial frame runs from 0.5
   through 1.3. If five readings are required it extends from 0.2
   through 1.9. The center is 0.9 and :math:`B=1`. The reading at
   0.5 then receives :math:`0.4(1-0.4^3)^3\approx0.328`, including
   its gap of 0.4. The regression still predicts the level at 0.65.

3. **Derivative**
   The slope of the fitted line estimates
   :math:`h(z_*)=\mathrm{d}a/\mathrm{d}z\big|_{z_*}`.

**How the local line is fitted.** Let :math:`z_*` be the log time where
we want a slope. For each reading :math:`y_k` in the window, write its
distance from the target as :math:`v_k=z_k-z_*` and its combined weight
as :math:`w_k`. Fit the line :math:`a+bv_k` by minimizing

.. math::

   \sum_k w_k(y_k-a-bv_k)^2.

At the target, :math:`v=0`, so :math:`a` is the fitted level and :math:`b`
is the slope per unit of log time. Differentiate the sum with respect to
:math:`a`. At the minimum the weighted errors add to zero, so
:math:`a=\bar y-b\bar v`, where the bars are weighted means. Substitute
that value and differentiate with respect to :math:`b`:

.. math::

   \sum_k w_k(v_k-\bar v)\big[(y_k-\bar y)-b(v_k-\bar v)\big]=0,
   \qquad
   b=\frac{\sum_k w_k(v_k-\bar v)(y_k-\bar y)}
           {\sum_k w_k(v_k-\bar v)^2}.

Try seven equally spaced positions :math:`z=-3,-2,\ldots,3`. Let the
readings follow :math:`y=1.10+0.10z` K/W except that the middle reading
is 1.13 K/W. Fit at :math:`z_*=0`. With a frame extending two log units
on either side, the two readings at distance one have weight
:math:`(1-1/8)^3\approx0.670`, the center has weight one, and the endpoints
have zero weight. The spacing factor is one throughout. By symmetry
:math:`\bar v=0`. The center bump therefore changes the level but
contributes nothing to the slope numerator:

.. math::

   a=\frac{0.670(1.00)+1.13+0.670(1.20)}{0.670+1+0.670}
      \approx1.11282,\qquad b=0.10.

Each new query can use a different local line. Joining the predicted
levels and differentiating that joined curve can therefore give a
different answer from taking the slope of each line. PyRth takes the
line slopes and sets negative ones to zero before deconvolution. If a
line slopes downward, this changes its contribution to the area under
the slope curve while leaving its predicted level alone.

**Choosing the window length**

First consider predicting the true level at an **observed** location. Its
*statistical risk*

.. math::

   \mathcal{R}_i \;=\;
      \mathbb{E}\Bigl[(f_i(\mathbf{x})-s_i)^2\Bigr]

measures the mean-square error of the estimator :math:`f_i`.  
Think of :math:`f_i` as the level predicted by one candidate window and
:math:`x_i` as the observed level. A window that follows point :math:`i`
very closely can look accurate simply because that same reading helped
set its prediction. SURE corrects for this reuse. For independent Gaussian
noise with variance :math:`\sigma^2` and a fixed candidate smoother, its
pointwise risk estimate is

.. math::

   (f_i-x_i)^2 + 2\sigma^2 h_{ii}-\sigma^2,\qquad
   h_{ii}=\frac{\partial f_i}{\partial x_i}.

The first term is the error we can measure. The *leverage* :math:`h_{ii}`
tells us how much the fitted value at point :math:`i` moves when that
reading moves. For example, the mean of five equally weighted readings has
leverage :math:`1/5` for each reading. Following a reading exactly has
leverage 1 and incurs a larger correction. To see where the correction
comes from, write the reading as
:math:`x_i=s_i+w_i` and expand the square:

.. math::

   (f_i-x_i)^2=(f_i-s_i)^2+w_i^2-2(f_i-s_i)w_i.

On average the first term is the risk we want. The second contributes
:math:`\sigma^2`. For a fixed local linear fit, one unit of noise in
reading :math:`i` changes the prediction by :math:`h_{ii}` units and the
other readings have independent noise. Thus the average of
:math:`(f_i-s_i)w_i` is :math:`h_{ii}\sigma^2`. Moving the last two
terms to the other side gives the correction in SURE.

To compare windows, expand :math:`(f_i-x_i)^2`. The terms :math:`x_i^2`
and :math:`-\sigma^2` stay the same for every window. The part that changes
is :math:`f_i^2-2f_i x_i+2\sigma^2 h_{ii}`. It scores the estimated
**step level**. We take the slope from the chosen local line.

**Which window wins?** Reuse the seven readings above. Since we are
exactly at the center, moving just the center reading by one unit moves
:math:`a` by its share of the total weight. The narrower line therefore
has leverage :math:`1/(1+2(0.670))\approx0.427`. For a frame of radius
three the additional neighbors reduce that share to 0.287. The table
uses unrounded tricube weights and compares the scores
:math:`(a-1.13)^2+2\sigma^2 h_{ii}`, omitting the common
:math:`-\sigma^2`. Smaller wins.

.. list-table:: Two candidate lines at the observed center (scores in squared K/W)
   :header-rows: 1

   * - Frame radius
     - Fitted level (K/W)
     - Leverage
     - Score for :math:`\sigma=0.01` K/W
     - Score for :math:`\sigma=0.03` K/W
   * - 2
     - 1.11282
     - 0.427
     - **0.000381**
     - 0.001064
   * - 3
     - 1.10861
     - 0.287
     - 0.000515
     - **0.000974**

On exactly the same readings the narrower line wins with the smaller
assumed noise. With more noise, the apparent gain from following that
middle reading is worth less, and the wider line wins. These small frames
illustrate the score by hand. In a fit, ``expected_var`` supplies :math:`\sigma`
in impedance units. PyRth squares it to get the variance in the score.
The selector also applies its window bounds and minimum sample count.

**What PyRth scores on a resampled grid.** A requested output time can
fall *between* measurements. The code evaluates each candidate line at
that output time and compares its level with the center reading used
for the tricube weights. For a line fitted to weights :math:`w_k`, write
:math:`\bar z` for the weighted center and
:math:`M=\sum_k w_k(z_k-\bar z)^2`. The fitted value
at output :math:`z_*` is :math:`\bar y+b(z_*-\bar z)`. A change to one
reading :math:`y_i` changes the mean by its weight fraction and changes
the slope through the numerator of the line fit. Differentiating gives

.. math::

   \frac{\partial f(z_*)}{\partial y_i}
   =\frac{w_i}{\sum_k w_k}
     +\frac{w_i(z_*-\bar z)(z_i-\bar z)}{M}.

At the weighted center only the first term survives, as in the
seven-reading example. At an off-center query the second term matters.
PyRth uses the magnitude of this analytic sensitivity in the
bandwidth score. The unbiased-risk derivation above applies to a fixed
candidate predicting the observed location with signed leverage. See
:ref:`explicit-lowess-sure` for the estimator settings.

**Can more assumed noise ever favor fewer readings?**

At the left edge, the center of the weights can be far from the
requested time. Try six readings at :math:`z=0,0.6,1.2,1.8,2.4,3.0`
with levels :math:`(1.00,1.03,1.06,1.09,1.12,1.12)` K/W. Set
``lowess_minimum_support=5``. At the first query, :math:`z_*=0`,
the candidate windows include either five or six readings. Both center
their weights on the fourth reading, 1.09 K/W. Both give zero weight to
the first reading because it is farthest from the center.

The first five readings lie on the line :math:`1+0.05z`. Including the
sixth flattens that line and raises its prediction at zero. This brings
the prediction closer to the **fourth** reading used in the score.
It also makes that prediction more sensitive to the fourth reading.
The score below uses the squared difference from 1.09 plus twice
the noise variance times that sensitivity.

.. list-table:: First query with scores in squared K/W
   :header-rows: 1

   * - Readings
     - Level (K/W)
     - Slope (K/W per log unit)
     - Sensitivity
     - Score at 0.02 K/W noise
     - Score at 0.09 K/W noise
   * - 5
     - 1.00000
     - 0.05000
     - 0.115
     - 0.008192
     - **0.009961**
   * - 6
     - 1.01071
     - 0.04238
     - 0.287
     - **0.006516**
     - 0.010938

At 0.09 K/W the sensitivity penalty tips the choice toward five
readings. This is why the usual intuition about wider windows needs
care at an endpoint. The score compares the predicted level to a
different reading there. It cannot certify the accuracy of the slope.

**How the selector moves along the trace.** PyRth uses nominal
half-width bounds of 0.35 and 3.0 natural-log units. At the first grid
point it scores widths from 0.35 to 2.95 in steps of 0.1. At each
subsequent point it scores the previous winner and its neighbors one
step away, within the bounds. The new winner supplies the
level and slope. The frame can extend past its nominal half-width to
reach ``lowess_minimum_support``, which defaults to 12 samples and is capped
at the trace length.

The native measurements supply each regression. The query grid has
``log_time_size`` equally spaced points in log time, beginning at the
first measurement and stopping one grid interval short of the last.
PyRth zero-pads the slope for deconvolution and linearly interpolates
the fitted levels back to the measurement grid, using the last fitted
level at the last measurement.

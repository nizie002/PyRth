.. _nid_derivation:

Differentiation
=================

.. _why_differentiation_is_hard:

**Why differentiation is hard**
------------------------------------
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

For Fourier or Bayesian deconvolution the input to the inverse calculation
is the slope against log time. The :ref:`standard ridge fit <step_estimators>`
gets this slope by differentiating its fitted branch curves analytically.

**Why sample spacing matters**

PyRth uses :math:`z=\ln(t/1\,\mathrm{s})`. Going from 1 to 2 s covers
the same horizontal distance as going from 2 to 4 s. If a recorder
samples every second, 1 to 2 s occupies :math:`\ln 2\approx0.693` on
this axis, while 10 to 11 s occupies only :math:`\ln(11/10)\approx0.095`.
A fixed log-time window can then contain fewer early readings than late
ones. A recorder that already samples at equal ratios has even log spacing.

**Simple differentiation schemes**

* **Straight-line fit** over a short window.  
* **Second-order Savitzky–Golay** filter over a longer window.

Both still require an informed choice of window length.


.. _nid_lowess:

Optimal regression filtering
------------------------------------
This section describes the legacy front end and its tuned preset. See
:ref:`step_estimators` for direct fits and the other front ends. The legacy
implementation replaces ad-hoc windows by an **adaptive
LOWESS/SURE filter** that simultaneously smooths the logarithmic step
response and provides its derivative.

**Basic idea**

1. **Model** the samples

   .. math::

      x_i \;=\; s_i \;+\; w_i,

   where :math:`s_i` is the unknown true signal at :math:`z_i` and
   :math:`w_i` is white noise with variance :math:`\sigma^2`.

2. **Local regression**  
   Around each target position :math:`z_i` take the subset
   :math:`\mathbf{x}` that falls inside a window of logarithmic length
   :math:`L`.  
   Fit a *low-order* polynomial (first order performs best in practice)
   using **tricubic weights**

   .. math::

      w(\Delta z) \;=\;
      \begin{cases}
        \bigl(1 - |\Delta z|^3/L^3\bigr)^3, & |\Delta z| < L;\\[4pt]
        0,                                  & \text{otherwise}.
      \end{cases}

   Additional weights compensate for local sample density so that sparse
   early data are not undervalued.

3. **Derivative**  
   The slope of the fitted line at :math:`z_i` furnishes
   :math:`h(z_i)=\mathrm{d}a/\mathrm{d}z`.

**Choosing the window length**

For each location the *statistical risk*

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
leverage 1 and incurs a larger correction. For a fixed local linear fit,
the noise in the prediction and the noise in reading :math:`i` have
covariance :math:`\sigma^2 h_{ii}`. Expanding the observed squared error
counts that shared noise with coefficient :math:`-2`, which explains the
positive correction above.

To compare windows, expand :math:`(f_i-x_i)^2`. The terms :math:`x_i^2`
and :math:`-\sigma^2` stay the same for every window. The part that changes
is :math:`f_i^2-2f_i x_i+2\sigma^2 h_{ii}`. It scores the estimated
**step level**. The slope is taken from the chosen local fit. The explicit
LOWESS/SURE preset and its noise settings are described in :ref:`step_estimators`.

* Define a reasonable interval :math:`L\in[L_{-},L_{+}]`.
* Pick an initial :math:`L_0` at the first grid point :math:`z'_0`, or find an optimal :math:`L_0` by
  minimising :math:`\widehat{\mathcal{R}}_0` over :math:`L`.
* At each subsequent regularised position :math:`z'_i`

  * evaluate the risk for :math:`L-\Delta L,\;L,\;L+\Delta L`,
  * move :math:`L` towards the lowest-risk candidate.

This *greedy* update avoids erratic jumps and accelerates computation.
Because a uniform :math:`z'`-grid is created on the fly, the data are
resampled, smoothed, and differentiated **in a single pass**—perfectly
suited for the fast Fourier and Bayesian steps that follow.

LASSO Deconvolution
======================

Each candidate time constant supplies a curve of known shape. We want
to choose how much of each curve to include so that their sum follows
the measured step. A height of zero drops a candidate from the network.
LASSO makes zero a possible optimum even when a very small positive
height would reduce the prediction error.

**How can the best height be zero?** Consider a single column of predicted
samples, :math:`a`, scaled so that :math:`\sum_i a_i^2=1`, and a single
nonnegative height :math:`r`. Write :math:`y_i` for the data left to fit
after subtracting any other candidate curves. In this example the cost is

.. math::

   \frac{1}{2n}\sum_i(y_i-a_i r)^2+\alpha r.

The first term decreases if the column explains part of the remaining
signal. Every extra unit of height also adds :math:`\alpha` to the cost.
Expand the square and differentiate with respect to :math:`r`. The slope
of the cost is :math:`(r-\sum_i a_i y_i)/n+\alpha`. Equating it to zero
gives the unconstrained height. Enforcing the lower bound gives

.. math::

   r=\max\left(0,\ \sum_i a_i y_i-n\alpha\right).

For instance, if :math:`n\alpha=0.10`, a column with a score
:math:`\sum_i a_i y_i=0.08` receives zero height. A score of 0.30 gives
a height of 0.20 in these normalized units. A larger penalty can therefore
remove weak time scales completely.

**How do several branches share the signal?** Hold all coefficients except
one fixed. Subtract the other branches' current predictions from the
measured step to get the residual :math:`e^{(-j)}` still available to
branch :math:`j`. Let :math:`a_j` be its column as supplied to the
solver and :math:`c_j` its coefficient. The same differentiation now
gives

.. math::

   c_j \leftarrow
     \frac{\max(0,a_j^\top e^{(-j)}-n\alpha)}{a_j^\top a_j}.

For a unit-length column the denominator is one, as in the example.
The denominator also covers columns rescaled by the adaptive penalty
below. After updating this branch, recompute the available signal for
the next one. Repeated passes of this *coordinate descent* let two
similar branches compete for the same rise. The fitted coefficients
are converted back to K/W.

.. _mathematical-formulation:

How the positive LASSO penalty selects branch resistances
---------------------------------------------------------

Choose a fixed grid of trial time-constants
:math:`\tau_j` (logarithmically spaced is typical).
The predicted step response built from a
discrete spectrum :math:`R(\tau_j)` is

.. math::

   Z_\text{model}(t_i)
      \;=\;
   \sum_{j} R(\tau_j)\,\bigl(1-e^{-t_i/\tau_j}\bigr).

Plain LASSO finds :math:`R(\tau_j)` by minimising

.. math::

   \frac{1}{2n}
   \sum_{i}
   \Bigl[
     Z_\text{meas}(t_i)
     -
     Z_\text{model}(t_i)
   \Bigr]^2
   \;+\;
   \alpha\sum_{j}\lVert\Phi_{:j}\rVert_2\,\lvert R(\tau_j)\rvert,

with :math:`n` measurements, :math:`\Phi_{ij}=1-\exp(-t_i/\tau_j)`
and nonnegative branch resistances :math:`R_j=R(\tau_j)` in K/W.
To see where the column norm comes from, call it
:math:`q_j=\sqrt{\sum_i\Phi_{ij}^2}`. Dividing a column by :math:`q_j`
gives it length one. To make the same prediction, its coefficient must
grow by that factor: :math:`(\Phi_{:j}/q_j)c_j=\Phi_{:j}R_j` when
:math:`c_j=q_jR_j`. The solver penalizes the normalized coefficient
:math:`c_j`, which gives the term :math:`\alpha q_j R_j` in physical
coordinates. For example, a fitted coefficient of 0.20 on a column with
:math:`q_j=2` gives a resistance of 0.10 K/W. The physical heights go
straight into ``time_spec``. There is no density integration here.

**Plain and adaptive LASSO**

With ``deconv_mode="lasso"``, the positive fit uses the supplied step
levels with no intercept. Its grid extends from half the smallest time
spacing to the final measured time. The reported log-time slope evaluates
:math:`\sum_j R_j(t/\tau_j)e^{-t/\tau_j}` on that same grid.

With ``deconv_mode="adaptive_lasso"``, PyRth first estimates the
log-time slope with :ref:`LOWESS/SURE <nid_lowess>`
by default and uses it to estimate a spectrum by
:ref:`Bayesian deconvolution <nid_bayes_deconv>`. It then fits the
**measured step again** on those same candidate time constants. The
Bayesian resistance in bin :math:`j`, called :math:`B_j` here, sets that
bin's penalty weight:

.. math::

   w_j=\min\!\left(20,\max\!\left(0.05,(|B_j|+10^{-6})^{-0.8}\right)\right).

Where the initial spectrum is weak, the second fit charges more for
putting resistance there. For a unit-length column its one-column
threshold becomes :math:`n\alpha w_j`. The bounds limit how much the
first pass can influence the second. PyRth fits columns scaled by
:math:`1/(q_j w_j)` and divides their fitted coefficients by :math:`q_j w_j`
to recover the final K/W.

**Cross-Validation**

With ``lasso_cv_folds > 1``, the solver holds out portions of the
record, fits on the remaining readings, and selects the penalty with
the lowest average validation squared error. The final fit uses the
whole trace at the chosen penalty. In the adaptive route the initial
Bayesian pass uses the whole trace once. Every fold therefore inherits
penalty weights that already depend on its held-out readings. This
score chooses the penalty for the second fit with those weights fixed.
To measure prediction error of the complete two-pass procedure, set
aside the test readings before estimating the initial spectrum or
choosing the penalty. With a fixed penalty, the value
comes directly from ``lasso_alpha``.

**Practical Considerations**

A finer grid gives the fit more candidate time scales. Two nearby
candidates can still produce almost indistinguishable steps over the
observed window. A nonzero coefficient is a time scale selected by the
penalized fit.

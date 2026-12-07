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
remove weak time scales completely. The full problem fits all columns
together and converts the surviving heights back to K/W.

Mathematical Formulation
----------------------------

**Formulation**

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
and :math:`R(\tau_j)\ge 0`. The column norm appears because the solver
fits unit-norm columns. Adaptive LASSO multiplies each term in the penalty sum
by its column weight :math:`w_j`.
Here

* the first term enforces fidelity to the measured impedance,
* the :math:`\ell_1` penalty (weight :math:`\alpha`) promotes sparsity.


Comments
----------------------------

**Implementation Details**

In PyRth, the LASSO deconvolution is implemented using scikit-learn's ``Lasso``
with fixed alpha by default, or ``LassoCV`` when ``lasso_cv_folds > 1``. The process involves defining a grid of time constants (:math:`\tau`),
constructing a design matrix where each column represents the contribution of a specific
time constant, solving the LASSO regression problem with non-negativity constraints, and
finally extracting the rescaled coefficients which represent the time constant spectrum.

**Cross-Validation**

When enabled, cross-validation automatically determines the
optimal regularization parameter :math:`\alpha`. This involves dividing the data
into training and validation sets, fitting models with different :math:`\alpha`
values on the training data, evaluating their performance on the validation sets,
and selecting the :math:`\alpha` that yields the best average performance. This
automated approach eliminates the need for manual parameter tuning.

**Practical Considerations**

When applying LASSO deconvolution, consider that the resolution of the
time constant grid directly impacts the final spectrum resolution. Using
an excessive number of time constants can significantly slow down computation.
Sparse peaks identify time constants of the impedance response.
While cross-validation helps prevent overfitting, it does add to the
overall computation time.
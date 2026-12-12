.. _direct_cauer:

Fitting a Cauer ladder to the measured step
===========================================

Imagine moving along a heat path until its accumulated thermal resistance
increases by 0.1 K/W. If that stretch adds 0.3 J/K of heat capacity, its
average capacity per resistance is :math:`0.3/0.1=3` in the corresponding
units. A second stretch of equal resistance that adds 0.6 J/K has twice
that density. This factor of two is an increase of :math:`\ln 2` on a
natural-log scale.

The cumulative structure function plots accumulated capacity :math:`C_\Sigma`
against accumulated resistance :math:`R_\Sigma`. Its slope is the density
:math:`dC_\Sigma/dR_\Sigma`. The two direct methods fit a positive ladder
by varying that density and the total resistance until the predicted
thermal impedance agrees with the measured step.

* Use ``deconv_mode="smooth_cauer"`` for a gradually changing density.
* The experimental ``deconv_mode="generalized_cauer"`` also allows up to two
  abrupt changes at locations chosen from the data. A selected change is
  a model feature. Its physical location, size and even existence can be
  ambiguous.
* The standard default remains ``ridge``. These options impose different
  assumptions about the unknown heat path.

Building the ladder
-------------------

Let :math:`T` be the final observation time and :math:`S` the median of
the last :math:`\max(4,\lfloor n/25\rfloor)` impedance readings. Divide
the times by :math:`T` and the readings by :math:`S`. Both scales must be
positive. The fit requires at least eight finite measurements at strictly
increasing positive times. It keeps the original step origin, even after
early measurements are removed. A reading at the first retained time can
already contain part of the rise.

The ladder has 48 rungs. On a resistance axis running from zero to one,
set the edges to :math:`x_j=(j/48)^{1.65}` for :math:`j=0,\ldots,48`.
The small intervals near the heat source give that region finer resolution.
Write :math:`r_j=x_j-x_{j-1}`. The parameter :math:`a` sets the physical
total resistance :math:`R=S e^a`. The dimensionless log density
:math:`h_j` sets each rung's share of capacity,

.. math::

   R_j = R r_j, \qquad c_j = r_j e^{h_j}, \qquad
   C_j = \frac{T}{R} c_j.

Thus :math:`C_j/R_j=(T/R^2)e^{h_j}` stays positive, and changing :math:`a`
alone rescales the step height while preserving all time constants.

The smooth model places ten adjustable log densities :math:`b_k` at
equally spaced points from zero to one. A natural cubic spline through
them gives :math:`h_j` at each interval midpoint. Its second derivative
vanishes at both ends. The 48 rungs therefore represent ten independent
shape controls. A jump of size :math:`d` after rung :math:`m` adds
:math:`d` to :math:`h_j` for every :math:`j>m`. It multiplies the density
on the far side of the boundary by :math:`e^d`.

Predicting the impedance
------------------------

Each node stores heat in its capacity and loses heat through its links
to other nodes or the sink. For a unit power step into the first node,
the dimensionless temperatures :math:`u` obey

.. math::

   D_c\,\frac{du}{dq}+E^T D_r^{-1} E u=e_1,\qquad
   q=t/T,\qquad u(0)=0.

Here :math:`D_c,D_r` are diagonal matrices of :math:`c_j,r_j`.
The vector :math:`Eu` contains each node's temperature minus that of
the next node, ending with the last node's temperature above the sink.
The vector :math:`e_1` has a one at the heated node and zeros elsewhere.

To evaluate the step, decompose
:math:`D_r^{-1/2} E D_c^{-1/2}=U\,\mathrm{diag}(s_i) V^T` by singular
value decomposition. The squared singular values :math:`s_i^2` are
decay rates on the scaled clock. Because
:math:`E^T\boldsymbol{1}=e_1`, the source projects onto mode :math:`i`
with amplitude :math:`s_i w_i`, where :math:`w=U^T\sqrt{r}`. Integrating
each exponential gives its contribution to the step,

.. math::

   \widehat Z(t)=R\sum_i w_i^2(1-e^{-s_i^2 t/T}).

For one rung this gives the familiar :math:`R(1-e^{-t/(RC)})`. For
many rungs, the equivalent Foster resistances are :math:`R w_i^2` and
the time constants are :math:`T/s_i^2`. Orthogonality gives
:math:`\sum_i w_i^2=\sum_j r_j=1`, so both forms have the same total
resistance. PyRth keeps the fitted ladder itself for the structure
function and uses its Foster modes to predict steps and derivatives.

Choosing a smooth shape and testing a jump
------------------------------------------

The fit minimizes the following dimensionless cost. Here :math:`Z_i`
is the supplied impedance at time :math:`t_i`, and :math:`\Delta b`
and :math:`\Delta^2 b` are consecutive first and second differences
of the ten controls.

.. math::

   M &= \frac{1}{n}\sum_i
       \left(\frac{\widehat Z(t_i)-Z_i}{S}\right)^2,\\
   L &= M + (0.00015)^2 \|\Delta b\|^2
          + (0.0007)^2 \|\Delta^2 b\|^2
          + (0.0007)^2 \sum_m d_m^2.

The first penalty discourages steep slopes and the second discourages
rapid changes in slope. The last term charges for the magnitude of any
jumps. The solver starts at :math:`R=S` with uniform log density
estimated from the time at half height. It bounds :math:`R/S` between
0.2 and 8, the spline controls between -18 and 6, and each jump between
-3 and 3. These are numerical limits on what the model can represent.

The generalized solver starts from the smooth result. At each unused
interior edge it calculates how a small jump would change the predicted
step. It removes the part that the current controls can already explain
by projecting the new derivative column off their Jacobian, including
the penalty rows. It ranks the edges by the resulting predicted reduction
in cost, allowing either sign within the jump bounds. It then refits
all controls with the highest ranked edge included.

The new fit is retained only if **both** :math:`M` and :math:`L` decrease
by more than

.. math::

   \max\left((0.00015)^2,\ \frac{2\ln(47n)}{n} M_{\mathrm{old}}\right).

This experimental rule charges for searching 47 possible boundaries.
Its floor suppresses tiny changes on nearly exact data. It is a heuristic
for limiting complexity and gives no statistical confidence level. The
search stops at the first rejection or after two accepted jumps. The
greedy search can miss a weak second change, particularly near the sink.
Even an excellent fit to the measured impedance can leave the density
poorly determined.

Inspect ``step_fit_choice`` to see whether the selected result was
``smooth_cauer`` or ``generalized_cauer``. Each bounded least-squares solve
allows 44 residual evaluations. ``step_fit_evaluations`` includes rejected
trials. ``step_fit_converged`` describes the selected solve. A finite result
at its evaluation limit can still be returned with this flag set to false.

For the definitions of cumulative and differential structure functions
and the two network representations, see N. J. Ziegeler, *Thermal
Equivalence Networks for Analysis of Transient Thermography* (2022),
equations (1.51)--(1.52) and (1.63)--(1.64).

.. _direct_cauer:

Fitting a Cauer ladder to the measured step
===========================================

Switch on a heater at one watt. The temperature rise in kelvin at the
heater then has the same numerical value as the thermal impedance in K/W.
How much heat could each part of the path to the sink store and still
produce the rise you measured?

A **Cauer ladder** divides that path into short stretches called rungs.
Each has a heat capacity :math:`C_j` in J/K at its entrance and a thermal
resistance :math:`R_j` in K/W leading to the next stretch. Capacity tells
us how much energy raises the temperature by one kelvin. Resistance
tells us the temperature difference needed to carry one watt.

Add up both quantities as you walk from the heater toward the sink.
Plot the running capacity :math:`C_\Sigma` against the running resistance
:math:`R_\Sigma` to get the cumulative structure function. Suppose the
first two rungs give the following readings.

.. list-table::
   :header-rows: 1

   * - After rung
     - Added resistance (K/W)
     - Added capacity (J/K)
     - Point on the plot :math:`(R_\Sigma,C_\Sigma)`
   * - 1
     - 0.1
     - 0.3
     - (0.1, 0.3)
   * - 2
     - 0.1
     - 0.6
     - (0.2, 0.9)

Starting at (0, 0), the first segment climbs :math:`0.3/0.1=3` units of
capacity per unit of resistance. The next climbs :math:`0.6/0.1=6`.
We call this slope the **capacity density**. In the limit of very short
stretches it is :math:`dC_\Sigma/dR_\Sigma`. The two direct methods adjust
this density and the total resistance to match the measured rise.

* Use ``deconv_mode="smooth_cauer"`` for a gradually changing density.
* The experimental ``deconv_mode="generalized_cauer"`` also allows up to two
  abrupt changes at locations chosen from the data. A selected change is
  a model feature. Its physical location, size and even existence can be
  ambiguous.
* The standard default remains ``ridge``. These options impose different
  assumptions about the unknown heat path.

Building the ladder
-------------------

For :math:`n` readings, let :math:`T` be the last time and :math:`S` the median of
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
total resistance :math:`R=S e^a`. Thus :math:`a=0` gives :math:`R=S` and
:math:`a=\ln 2` gives :math:`R=2S`. The last readings set a convenient
scale even if the temperature is still rising. In the same way, the
logarithm :math:`h_j` sets a positive density through :math:`e^{h_j}`.
Write :math:`c_j` for capacity in units of :math:`T/R`. Then

.. math::

   R_j = R r_j, \qquad c_j = r_j e^{h_j}, \qquad
   C_j = \frac{T}{R} c_j.

Thus :math:`C_j/R_j=(T/R^2)e^{h_j}` stays positive, and changing :math:`a`
alone rescales the step height while preserving all time constants.

The smooth model places ten adjustable log densities :math:`b_k` at
equally spaced points from zero to one. It joins them with a smooth curve
made of cubic pieces (a natural cubic spline) and reads off :math:`h_j`
at each interval midpoint. The curve has zero curvature at both ends.
The 48 rungs therefore share ten shape controls. A jump of size :math:`d`
after rung :math:`m` adds
:math:`d` to :math:`h_j` for every :math:`j>m`. It multiplies the density
on the far side by :math:`e^d`. The doubling in the table corresponds
to :math:`d=\ln 2` on an otherwise constant profile.

How the ladder heats up
-----------------------

Consider just two rungs. Write :math:`\theta_1,\theta_2` for the temperature
rises at their entrances. The sink stays at zero rise. The heat flow
between the two points is their temperature difference divided by
:math:`R_1`. The rate of energy storage at each point is the incoming
power minus the outgoing power.
For a one-watt step this gives

.. math::

   C_1\frac{d\theta_1}{dt} &= 1-\frac{\theta_1-\theta_2}{R_1},\\
   C_2\frac{d\theta_2}{dt} &= \frac{\theta_1-\theta_2}{R_1}-\frac{\theta_2}{R_2}.

Here :math:`d\theta_1/dt` means how fast the first point warms in K/s.
At switch-on both temperatures are equal, so all the power warms the
first point. Eventually both rates fall to zero, one watt flows through
both resistances and the heater has warmed by :math:`R_1+R_2` kelvin
when the resistances are expressed in K/W.

For example, take resistances :math:`(2,1)` K/W and capacities :math:`(1,2)` J/K.
Solving the two balances gives, with :math:`t` in seconds,

.. math::

   Z(t)=\tfrac13(1-e^{-t})+\tfrac83(1-e^{-t/4})\quad\text{K/W}.

Check the initial slope :math:`1/3+(8/3)/4=1` and the final height
:math:`1/3+8/3=3`. Both individual products :math:`R_j C_j` equal 2 s,
yet the observed time constants are 1 s and 4 s. Each describes a way
the **whole ladder** warms. These two contributions are the equivalent
Foster branches.

From two balances to 48
-----------------------

For the full ladder, put the temperature rises per watt divided by :math:`R`
in a column :math:`u` and use the scaled time :math:`q=t/T`. The following
matrix equation collects one heat balance per row. You can skip to the
next section if you only need to understand how the fit chooses a shape.

.. math::

   D_c\,\frac{du}{dq}+E^T D_r^{-1} E u=e_1,\qquad
   q=t/T,\qquad u(0)=0.

Here :math:`D_c,D_r` are diagonal matrices of :math:`c_j,r_j`.
The vector :math:`Eu` contains the scaled temperature differences between
neighboring points, ending with the difference across the last link to
the sink.
The vector :math:`e_1` has a one at the heated node and zeros elsewhere.

To separate the rates of warming, decompose
:math:`D_r^{-1/2} E D_c^{-1/2}=U\,\mathrm{diag}(s_i) V^T` by singular
value decomposition. The columns of :math:`V` give independent patterns of
warming in the scaled coordinates :math:`D_c^{1/2}u`. Write
:math:`y=V^T D_c^{1/2}u` for their strengths and :math:`w=U^T\sqrt{r}`.
Since :math:`E^T\boldsymbol{1}=e_1`, each balance becomes
:math:`dy_i/dq+s_i^2y_i=s_i w_i`. Each pattern therefore has one decay
rate :math:`s_i^2` and approaches :math:`w_i/s_i` from zero. At the heater its
contribution is :math:`s_i w_i y_i`. Adding these and restoring units gives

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

The fit first measures disagreement with the data. At each time :math:`t_i`
subtract the observed :math:`Z_i` from the prediction, divide by :math:`S`
and square so that errors of opposite sign cannot cancel. Their mean
is :math:`M`. The cost :math:`L` also charges for complexity. For neighboring
controls, :math:`\Delta b_k=b_{k+1}-b_k` measures a change and
:math:`\Delta^2 b_k=\Delta b_{k+1}-\Delta b_k` measures a change in slope.
The notation :math:`\|\Delta b\|^2` means to square each change and add.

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

The generalized solver starts from the smooth result. Would a jump
improve the prediction in a way that moving the existing controls cannot?
At each unused interior edge it estimates how a small jump would change
every predicted reading. It subtracts the part that small adjustments
of the existing controls could imitate. This calculation uses the table
of rates of change with respect to the controls (the Jacobian), including
the penalties. The solver ranks the edges by the predicted reduction in
cost, allowing either sign within the jump bounds. It then refits
all controls with the most promising edge included.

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

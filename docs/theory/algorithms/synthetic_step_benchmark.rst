.. _synthetic_step_scores:

How a known thermal network becomes a benchmark
===============================================

On a measured device we can withhold readings and test the predicted
step. To check how much resistance a fit assigns to each time scale,
we also need an example with a known answer. The
:ref:`ridge benchmark <adaptive_ridge_evaluation>` starts with specified
resistances and capacities, calculates their clean response, adds noise
and asks the estimator to work back from the noisy samples.

Finding the time scales of a known ladder
-----------------------------------------

The lumped, weak-interface and graded families each have five Cauer
rungs. Write :math:`C` for the diagonal matrix of node capacities and
:math:`G` for the conductance matrix. Each link has conductance
:math:`g_i=1/R_i`. For example, the heat leaving node 1 for node 2 is
:math:`g_1(T_1-T_2)`. This puts :math:`+g_1` on the first diagonal
and :math:`-g_1` on the adjacent off-diagonal of :math:`G`. At an
interior node the two neighboring conductances add on the diagonal.

Power :math:`P` enters the first node. Write :math:`e_1=(1,0,\ldots)^\top`
to select it. With zero initial temperature rise, the heat balances and
their Laplace transform are

.. math::

   C\dot T+GT=e_1 P,\qquad (sC+G)T(s)=e_1 P(s).

We also *measure* at node 1, so the impedance is the first component of
:math:`T(s)` divided by the input power. As in the
:ref:`Lanczos derivation <nid_lanczos>`, factor out the square roots of
the capacities. Write :math:`A=C^{-1/2}GC^{-1/2}` and
:math:`q=C^{-1/2}e_1`. The impedance becomes

.. math::

   Z(s)=e_1^\top(sC+G)^{-1}e_1=q^\top(sI+A)^{-1}q.

The symmetric matrix :math:`A` has perpendicular, unit-length mode
vectors :math:`v_j`. Along one such vector, multiplication by :math:`A`
multiplies by the decay rate :math:`\lambda_j`. The inverse in the last
equation therefore divides by :math:`s+\lambda_j` along that direction.
The source excites the mode by :math:`q^\top v_j=v_{1j}/\sqrt{C_1}`.
Reading back at the same node supplies that factor a second time.
The mode contributes

.. math::

   Z_j(s)=\frac{v_{1j}^2}{C_1(s+\lambda_j)}
         =\frac{R_j^\mathrm{F}}{1+s\tau_j},\qquad
   \tau_j=\frac{1}{\lambda_j},\quad
   R_j^\mathrm{F}=\frac{v_{1j}^2}{C_1\lambda_j}.

For a single 2 K/W link with capacity 0.5 J/K, the conductance is
0.5 W/K, the decay rate is :math:`0.5/0.5=1` per second and the sole
eigenvector is 1. This gives a 1 s time constant and a 2 K/W Foster
branch. At 1 s the clean step reaches :math:`2(1-e^{-1})=1.264` K/W.
For several modes the generator adds their steps in the same way.

The distributed family uses two uniform RC-line sections with the same
product :math:`h=R_1 C_1=R_2 C_2`. This gives both sections the same
:math:`\gamma=\sqrt{sh}`. In the :ref:`loaded-line equation
<theoretical_rc_line>` insert the impedance of the second, sink-terminated
section, :math:`(R_2/\gamma)\tanh\gamma`, as the load on the first.
Collecting terms gives

.. math::

   Z(s)=\frac{R_1(R_1+R_2)}{\gamma}
        \frac{\tanh\gamma}{R_1+R_2\tanh^2\gamma}.

On the negative real axis write :math:`\gamma=\mathrm{i}x`.
Since :math:`\tanh(\mathrm{i}x)=\mathrm{i}\tan x`, the denominator
vanishes where :math:`\tan^2 x=R_1/R_2`. Each positive root gives a
pole at :math:`s_j=-x^2/h` and a time constant :math:`h/x^2`. How large
is its branch? Near a simple pole, divide the numerator by the derivative
of the denominator with respect to :math:`s` to get the coefficient of
:math:`1/(s-s_j)`. Using :math:`d\gamma/ds=h/(2\gamma)` and
:math:`d\tanh\gamma/d\gamma=1-\tanh^2\gamma` gives that coefficient
as

.. math::

   \frac{R_1(R_1+R_2)}
        {h R_2[1-\tanh^2\gamma_j]}=\frac{R_1}{h}.

The equality uses the pole condition :math:`\tanh^2\gamma_j=-R_1/R_2`.
A Foster branch has the form :math:`(R_j^\mathrm{F}/\tau_j)/(s-s_j)`,
so multiplying this coefficient by the time constant gives the Foster
resistance :math:`R_1/x^2`. The generator keeps 1,199 modes and assigns
the remaining known DC resistance to a branch with one quarter of the
shortest retained time constant. That last branch represents the omitted
tail of the series.

How the same noisy input is shared between fits
------------------------------------------------

The regular grid has 225 log-spaced times from 5 microseconds to 15 times
the largest time constant. At each time the runner adds an independent
Gaussian error. A noise setting of 0.50% on a 4 K/W network gives a
standard deviation of 0.02 K/W. The thin grid takes every seventh
reading from that same noisy trace. All three ridge settings receive
the same input within a comparison. The 512 inputs reuse 64 reference
networks across two sampling densities and four noise levels.

What the error scores count
---------------------------

* **Time-constant error** (:math:`m_R`). Form a staircase from each
  Foster spectrum, adding the full resistance at each branch's log time
  constant. Between two successive jumps the difference :math:`d` between
  the staircases is constant. Add :math:`d^2` times the interval width
  from :math:`\ln(\tau/1\,\mathrm{s})=-20` to 10, then take the square
  root. Moving a single 1 K/W branch from 1 to 4 s gives an error of
  :math:`\sqrt{\ln 4}=1.177` K/W. Here the benchmark knows the individual
  reference branches. The package :ref:`comparison workflow
  <comparison_metrics>` interpolates cumulative sampled curves over
  their common domain.
* **Structure error** (:math:`m_S`). Use the :ref:`log-capacitance area
  <comparison_metrics>` between the reference and recovered cumulative
  structures. The reference here includes the origin. The integration
  range depends on where the recovered structure ends.
* **Fixed-range structure error** (``fixed_cauer``). Sample 321
  resistances from 5% to 90% of the *known* total and linearly interpolate
  both capacities there. A fitted capacity twice the reference contributes
  :math:`|\ln 2|=0.693` at that point. Cap the error at :math:`\ln 100`
  and assign that same cost where the recovered ladder has already ended.
  The score averages these costs. ``coverage`` is the fraction of these
  points the ladder reaches. The signed terminal error reports the
  percentage by which the fitted total resistance exceeds or falls short
  of the reference.
* **Conversion check.** Evaluate both representations of the *fitted*
  network at DC and 64 angular frequencies spanning its Foster rates.
  The largest absolute complex-impedance difference divided by the fitted
  total resistance must be at most :math:`10^{-10}`. This checks that the
  conversion preserved the fitted response. The structure scores above
  compare that fit with the independent reference.

For a paired result the reported difference is the automatic penalty's
score minus the fixed penalty's score on the same input. A negative
difference favors the automatic penalty for that error measure. For the
pooled interval, average the available paired differences for each
reference network across its conditions. Resample whole networks with
replacement within each family 20,000 times and take the 2.5th and
97.5th percentiles of the resulting means. The independent units in
this calculation are the reference networks.

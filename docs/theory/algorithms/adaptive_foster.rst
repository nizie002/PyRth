.. _adaptive_foster:

Choosing between Foster branches and diffusion
===============================================

Suppose the temperature rises quickly at first and then takes much longer
to settle. Can a few time scales explain the rise? Or does the shape
suggest that heat spreads continuously along a path to the sink?

Set ``deconv_mode="adaptive_foster"`` to compare three descriptions of
the same measured thermal impedance. The first adds up simple rises
called **Foster branches**. The second models heat spreading by diffusion
along a uniform path (an **RC line**). The third allows one change in how
much heat the path stores per unit of thermal resistance. The method
weighs the improvement in fit against the number of adjustable quantities.

Each candidate starts at zero at the step origin. Use at least 16 finite
levels at strictly increasing positive timestamps. If you have removed
early samples, keep the original timestamps and levels. The final group
of samples must have a positive median. No offset is fitted. The estimated
step and its :ref:`analytic log-time derivative <step_estimators>` come from
one fitted network. Only the step enters the fit.

What one time constant tells you
--------------------------------

Each branch adds an eventual height :math:`R` in K/W and a time constant
:math:`\tau` in seconds. Its contribution at time :math:`t` is

.. math::

   Z_{\rm branch}(t)=R(1-e^{-t/\tau}).

At :math:`t=\tau` the branch has reached :math:`1-e^{-1}`, about 63% of
its final height. For example, take a fast branch of 0.4 K/W with a
time constant of 0.006 s and a slow one of 1.2 K/W with a time constant
of 0.5 s. At 0.006 s their contributions are

.. math::

   0.4(1-e^{-1})+1.2(1-e^{-0.006/0.5})
   \simeq 0.253+0.014=0.267\ \mathrm{K/W}.

Eventually they add to 1.6 K/W. The fast branch supplies most of the
early rise and only a quarter of the final height. With the early readings
missing, many fast time constants could explain nearly the same height.
Even with complete data a branch describes a time scale of the whole
network. See the :ref:`two-rung example <direct_cauer>`.

When is another branch worth adding?
------------------------------------

The fit alternates two questions. Given the time constants, which
nonnegative heights best fit all readings? With those heights recalculated
at every trial, where should the time constants move? This separation is
called :ref:`variable projection <compact_foster_fit>`. The search tries up
to eight branches. It proposes starting points at 97 locations equally
spaced on a logarithmic time axis. Each time constant can move continuously
between :math:`e^{-0.7}t_1` and :math:`e^{0.7}t_n`, roughly half the first
observed time to twice the last.

Adding a branch can improve the fit simply by following noise. To check
this, PyRth sets aside some readings and asks whether the extra branch
also predicts those readings better. During this search it divides all
levels by the largest absolute measured level.

#. **Reserve samples.** Hold out one short interior block per group of
   consecutive measurements using a fixed seed. For 8,000 samples this
   reserves 16 of every 80 and retains both endpoints. The remaining
   readings are the training samples. Estimate the noise scale :math:`\sigma`
   from how far each interior training level lies from the straight line
   joining its neighbors in ordinary time. Normalize each deviation by its
   expected standard deviation for independent unit noise and take the
   median absolute deviation divided by 0.67449. The search downweights
   spikes more than :math:`6\sigma` outside the range of their neighbors.
#. **Try one more branch.** The current residual is the fitted step minus
   the measured step. Try adding a positive branch where the residual
   most favors one, allowing existing heights to adjust. Also try splitting
   the most promising existing branch into two. Refit all locations and
   heights for each proposal. For :math:`m` training samples the weighted
   sum of squared errors must fall by more than
   :math:`2\sigma^2(\ln m+\ln 97)`. The mean improvement across held
   blocks must also exceed one estimated standard error, calculated from
   the variation in improvement between blocks. For the reserved readings
   the cost grows as the error squared up to :math:`4\sigma` and then
   grows linearly to limit the influence of large errors.
   Keep the qualifying proposal with the smallest training error and
   repeat. The fit fails if even the first branch lacks support.
#. **Remove redundant branches.** Refit on all samples, first with the spike
   weights and then with equal weights. Try deleting each branch in turn
   and refitting the others. Accept the best deletion while its increase
   in squared error is at most :math:`(q\sigma)^2`. Here :math:`q\approx4.21`
   is chosen so that a standard normal random variable exceeds it with
   probability :math:`0.01/(97\cdot8)`. The noise estimate now uses all
   samples. Its minimum is :math:`10^{-8}` in scaled units, compared with
   :math:`10^{-10}` in the initial search.

If fewer than eight branches remain, try one last addition. For each
proposed time constant, list the rise a unit-height branch would produce at
every reading. Subtract the part that small changes in the fitted heights
and log time constants could already explain. Call the remaining values
:math:`v_i` and the residuals :math:`e_i`. The score is

.. math::

   -\frac{\sum_i e_i v_i}{\sigma\sqrt{\sum_i v_i^2}}.

A positive score means the proposed branch could fill a shortfall.
Try the highest score above :math:`q` and require the refitted squared
error to fall by more than :math:`(q\sigma)^2`. These tests guide
the search. They do not give calibrated detection probabilities,
particularly with drift or correlated noise.

Fitting one or two line sections
--------------------------------

A uniform line has infinitely many time scales. The physics of diffusion
links them, so the fit needs only the total resistance :math:`R` and
capacity :math:`C`. PyRth uses the
:ref:`loaded-line equation <theoretical_rc_line>` with a fixed temperature
at the far end.

For two sections let :math:`p` be the fraction of total resistance before
the boundary. The second section gets the remaining fraction :math:`1-p`.
If the second section stores three times as much heat as the first
per kelvin per unit resistance, their capacity shares are in the ratio
:math:`p:3(1-p)`. Divide each share by their sum to preserve the total
capacity. In general write :math:`d` for the natural logarithm of this
density multiplier, so the factor three becomes :math:`e^d`.

.. math::

   (R_1,R_2)=R(p,1-p),\qquad
   (C_1,C_2)=C\frac{(p,(1-p)e^d)}{p+(1-p)e^d}.

For example, with :math:`p=1/2` and :math:`d=\ln 3`, the first half
of the resistance holds one quarter of the capacity. At :math:`d=0`
any split reproduces the uniform line. The measurements then cannot
locate a boundary. To start the fit, try density changes
at five positions from 0.13 to 0.87 and choose the most promising one
after accounting for changes in total resistance and capacity. Then
optimize all four parameters together, with :math:`0.06\le p\le0.94`
and :math:`-4\le d\le4`.

For :math:`n` readings the line fit uses the last timestamp as the time unit
and the median of the last :math:`\max(4,\lfloor n/25\rfloor)` levels as the
resistance unit. Dividing the time unit by the resistance unit gives the
capacity unit.
In these units the bounds are :math:`-2\le\ln R\le2.5` and
:math:`-17\le\ln C\le4`. The solver computes the line response and
how it changes with each parameter at 161 points spaced equally in log
time. Cubic interpolation between these points supplies
predictions at every original sample, including both endpoints.

Reading the result
------------------

For the final comparison all three candidates use the same :math:`n`
readings, including the ones reserved earlier. Divide each prediction
error by the line fit's resistance unit, square it and add the results
to obtain :math:`S`. With :math:`k` adjustable quantities the score is

.. math::

   n\ln\!\left(\max(S/n,10^{-30})\right)+k\ln n.

The smaller score wins. The first term rewards a lower mean squared error,
with a tiny floor to keep the logarithm defined at zero. The second term
charges for complexity. Each movable branch costs two parameters. A uniform
line costs two in total and a two-section line costs four. Above the floor,
adding two parameters pays off when
:math:`S_{\rm new}/S_{\rm old}<\exp(-2\ln n/n)`. With 8,000 observations
the two-section line must reduce the uniform line's squared error by about
0.22 percent to cover the difference. Any line that beats the
movable candidate or trails it by less than :math:`\ln n` is rescored
by evaluating the line equation directly at the original timestamps
(Talbot inversion). This removes interpolation error from close decisions.

Read ``step_fit_choice`` on the returned module. For ``movable`` the usual
Foster-to-Cauer conversion supplies the structure. For ``uniform`` and
``two_section``, the fitted line supplies a 500-cell Cauer ladder, refined
near the heat source. Each cell shares its capacity equally between its
two end nodes. The fixed-temperature sink stores no heat, so the sum of
the returned capacities excludes half of the last cell's capacity. The exported
Foster spectrum describes this finite ladder. Its 500 cells are a
numerical approximation to a line with only two or four fitted parameters.

``step_fit_evaluations`` sums nonlinear solver evaluations across the
search. ``step_fit_converged`` describes the selected candidate's final
solve. A finite solution can remain available at an evaluation limit.

The score measures step agreement with a penalty for model size. A good
score can still miss a weak interface or misrepresent a smoothly graded
heat path. A time constant at a search bound can summarize unresolved
resistance outside the measurement window. Check total thermal resistance
and structure accuracy separately when physical references are available.

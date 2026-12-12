.. _adaptive_foster:

Choosing between Foster branches and diffusion
===============================================

Set ``deconv_mode="adaptive_foster"`` to fit a supplied impedance step when
you do not know how many relaxation times to include. A handful of discrete
time scales can describe a short thermal ladder. A uniform slab conducts
heat by diffusion and has infinitely many relaxation times, yet just two
numbers describe its response. The method fits both descriptions and also
tries a line with a single change in material properties.

Each candidate starts at zero at the step origin. Use at least 16 finite
levels at strictly increasing positive timestamps. If you have removed
early samples, keep the original timestamps and levels. The final group
of samples must have a positive median. No offset is fitted. The estimated
step and its :ref:`analytic log-time derivative <step_estimators>` come from
one fitted network. Only the step enters the fit.

Adding and removing Foster branches
-----------------------------------

The search tries up to eight branches. For each set of time constants
it solves for the nonnegative resistances by :ref:`variable projection
<compact_foster_fit>`. A branch can move anywhere from
:math:`e^{-0.7}t_1` to :math:`e^{0.7}t_n`, where :math:`t_1` and
:math:`t_n` are the first and last observed times. The 97 evenly spaced
log-time locations used to propose branches are starting points.

#. **Reserve samples.** Hold out one short interior block per group of
   consecutive measurements using a fixed seed. For 8,000 samples this
   reserves 16 of every 80 and retains both endpoints. Estimate the noise
   scale :math:`\sigma` from how far each training level lies from the
   straight line joining its neighbors. Normalize each deviation by its
   expected standard deviation for independent unit noise and take the
   median absolute deviation divided by 0.67449. The search downweights
   isolated spikes beyond six estimated noise scales.
#. **Try one more mode.** The current residual is the fitted step minus
   the measured step. Try adding a positive mode where the residual
   most favors one, allowing existing heights to adjust. Also try splitting
   the most promising existing branch into two. Refit all locations and
   heights for each proposal. For :math:`m` training samples the weighted
   sum of squared errors must fall by more than
   :math:`2\sigma^2(\ln m+\ln 97)`. The mean improvement across held
   blocks must also exceed one estimated standard error. The held loss
   grows quadratically up to :math:`4\sigma` and linearly beyond it.
   Keep the qualifying proposal with the smallest training error and
   repeat. The fit fails if even the first branch lacks support.
#. **Recheck the order.** Refit on all samples, first with the spike
   weights and then with equal weights. Try deleting each branch in turn
   and refitting the others. Accept the best deletion while its increase
   in squared error is at most :math:`(q\sigma)^2`. Here :math:`q` is the
   upper standard normal quantile with tail area :math:`0.01/(97\cdot8)`
   and the noise estimate now uses all samples.

For one final addition, remove the part of each candidate step column
that can already be explained by changing the fitted heights and
log time constants. For the remaining column :math:`v` and residual
:math:`e`, the score is :math:`-e^T v/(\sigma\lVert v\rVert_2)`.
A positive score means the proposed branch could fill a shortfall.
Try the highest score above :math:`q` and require the refitted squared
error to fall by more than :math:`(q\sigma)^2`. These tests guide
the search. They do not give calibrated detection probabilities,
particularly with drift or correlated noise.

Fitting one or two line sections
--------------------------------

For a uniform line, fit total resistance :math:`R` and capacity :math:`C`
using the :ref:`loaded-line equation <theoretical_rc_line>` with a fixed
temperature at the far end. For two sections let :math:`p` be the fraction
of total resistance before the boundary. Let :math:`d` be the log ratio
of capacity per unit resistance after and before it. The sections are

.. math::

   (R_1,R_2)=R(p,1-p),\qquad
   (C_1,C_2)=C\frac{(p,(1-p)e^d)}{p+(1-p)e^d}.

For example, at :math:`p=1/2` and :math:`d=\ln 3`, the first half
of the resistance holds one quarter of the capacity. At :math:`d=0`
any split reproduces the uniform line. To start the fit, try contrasts
at five positions from 0.13 to 0.87 and choose the most promising one
after accounting for changes in total resistance and capacity. Then
optimize all four parameters together, with :math:`0.06\le p\le0.94`
and :math:`-4\le d\le4`.

The fit uses the last timestamp as the time unit and the median of the
last :math:`\max(4,\lfloor n/25\rfloor)` levels as the resistance unit.
In these units the bounds are :math:`-2\le\ln R\le2.5` and
:math:`-17\le\ln C\le4`. The solver computes the line response and
its sensitivities at 161 log-time knots. Cubic interpolation supplies
predictions at every original sample, including both endpoints.

Reading the result
------------------

For :math:`n` samples, sum the squared differences between prediction and
measurement in the same scaled units for all candidates. Call this sum
:math:`S`. Choose the smallest score

.. math::

   n\ln\!\left(\max(S/n,10^{-30})\right)+k\ln n.

Each movable mode costs two parameters. A uniform line costs two in total
and a two-section line costs four. For example, with 8,000 observations
a two-section line must reduce the uniform line's squared error by about
0.22 percent to cover the extra two parameters. Any line that beats the
movable candidate or trails it by less than :math:`\ln n` is rescored
by direct Talbot inversion at the original timestamps before selection.

Read ``step_fit_choice`` on the returned module. For ``movable`` the usual
Foster-to-Cauer conversion supplies the structure. For ``uniform`` and
``two_section``, the fitted line supplies a 500-cell Cauer ladder, refined
near the heat source. Each cell shares its capacity equally between its
two end nodes. The fixed-temperature sink stores no heat. The exported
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

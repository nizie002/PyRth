Choosing a method by the quantity you need
==========================================

For a supplied thermal step, start with the question the result must answer.
A circuit with three branches can predict a temperature trace accurately while
placing an interface at the wrong cumulative resistance. Conversely, an
accurate Foster-to-Cauer conversion will faithfully reproduce an inaccurate
identified network.

Model choice in version 2.0
---------------------------

For a few distinct modes or an abrupt transition, try
:ref:`the poles or line comparison <poles_or_line>`. Its internal comparison includes uniform and
two-section diffusion lines and a :ref:`tapered line <tapered_line>`
for gradual widening or narrowing across the full path. For a graded path, try :ref:`smooth Cauer fitting
<direct_cauer>`. These choices express different physical assumptions.
A few movable poles can reproduce a distributed step with large errors
in the intervening structure. A smooth profile can smear a real jump.
The experimental generalized ladder tests whether adding jumps helps.
It has no general accuracy guarantee.

The :ref:`six-case benchmark <six_case_benchmark>` includes discrete
modes and simple lines close to the candidates in ``poles_or_line``. Check the
graded, device-shaped and spreading panels separately to see how the
methods transfer. All four panels use simulated truth. The device panel
borrows scales from measurements. Its internal structure is synthetic.
Use the quick tier for implementation checks. The comparisons below
predate these three new fits.

Full-resolution structure and total resistance
----------------------------------------------

Use **bounded free-total refit** when the primary result is a structure
function from a well-observed step. It fits the native impedance. Ridge first
places nonnegative resistance on a grid. The refit moves occupied bands and
changes their resistances, including the total. Both stages bound time
constants by the final sample time. Use **ridge** as the fast reference and
for the package default. A truncated late record is a particular reason to
compare the two. A pole bound is an assumption about the unseen tail.

The strongest matched development comparison used eight independent
backgrounds, seven nonzero noise levels and 4,752 distinct fits per method
including clean controls. On noisy inputs, refit had the lowest mean
published Cauer error in 41 of 42 family/noise cells among ridge, refit and
the two long Bayesian runs. Ridge won on diffusion-line interfaces at 3.2%
noise (1.627 versus 1.715 K/W). The 350-evaluation refit replay gave
family-balanced means of 1.617 K/W for Cauer error, 0.447 K/W for cumulative
Foster error and 0.032% for absolute terminal resistance error. These were
synthetic development results. See the :doc:`score definitions, comparators
and iteration counts <algorithms/six_case_benchmark>`.

**Ridge penalty and weighting.** The default picks between two penalties
from the trace. Setting a fixed penalty gives a reproducible reference and
can improve an individual score. In the 512-input penalty comparison,
fixed 0.002, adaptive and fixed 0.006 gave mean Cauer errors of 2.665,
2.758 and 2.848 K/W respectively. Observability weighting penalizes
columns whose shape is difficult to identify within the supplied window.
A fast mode that has already settled can still contribute real resistance.
Compare weighting on both resolved-fast and early-cut records before using
it routinely. See :doc:`step estimators <algorithms/step_estimators>` and the
:doc:`known-network comparison <algorithms/synthetic_step_benchmark>`.

**Close modes.** Moving poles can recover a knee lost when two nearby modes
occupy one grid cell. Forcing a split can also invent a second mode. On an
earlier 96-structure panel, testing a split before refitting improved the
noisy close-pair knee on 43 inputs, worsened it on 56 and left 237 tied.
Two single-mode inputs acquired a false maximum. Compressing occupied bands
to one or two positive Gaussian quadrature nodes preserves selected rate
moments and often improved mean Cauer error. Cumulative Foster error rose,
and a fresh close-pair knee could disappear. A useful next test would compare
the recovery of both sides of the matched single/pair contrast on independent
backgrounds. Neither a finer grid nor a lower native step residual settles
that question.

Step prediction, differentiation and compact circuits
-----------------------------------------------------

* **Step level or analytic derivative.** Ridge fits the supplied levels at
  the original times. Its derivative is the analytic slope of that same model.
  The :doc:`measured benchmark <algorithms/standard_step_benchmark>` evaluates
  held step prediction on 84 folds from 14 devices and two acquisition
  sources. These measurements provide no reference structure or derivative.
* **A local slope for inversion.** LOWESS/SURE selects a local span against
  estimated noise. Covariance-aware LOWESS accounts for correlated noise and
  can taper the endpoint slopes. An integrated monotone spline constrains the
  slope through its integral. For an endpoint comparison inspect the actual
  first and last query as well as weak interior peaks. The spline improved
  thin-log structure recovery in an earlier comparison with the same
  downstream inversion. Its routine-log loss exceeded that study's allowed
  deterioration. That was a fixed-domain structure score, distinct from
  published Cauer error. See :doc:`LOWESS and SURE <algorithms/differentiation>`.
* **A small exportable circuit.** Compact Foster fits a requested order with
  movable time constants. Plain positive LASSO selects active grid cells.
  Adaptive LASSO uses a Bayesian spectrum to set the penalties for the final
  step fit. A proposed automatic compact order met its held-prediction
  tolerance on 154 of 192 fresh synthetic curves, below its 90% target.
  Compare order, held prediction and runtime when compactness is the purpose.
  Use :doc:`LASSO <algorithms/lasso_deconvolution>` for the grid and penalty
  conventions.

Slope inversion and alternative objectives
------------------------------------------

The :doc:`Bayesian iteration <algorithms/bayesian_deconvolution>` fits a
blurred log-time slope. Dense, SciPy FFT and native FFTW are numerical
implementations of the same update under the uniform-grid assumptions.
On the eight development backgrounds, moving from 1,000 to 100,000 updates
lowered mean noisy Cauer error from 3.284 to 2.933 K/W. At 500,000 it fell
to 2.814 K/W while mean absolute total resistance error stayed near 0.421%.
The package default for a call to ``deconv_mode="bayesian"`` is 1,000.
Use ``bay_steps=100_000`` to reproduce the longer setting.
Iteration count matters for structural resolution even when total R hardly
moves. A small change in the objective or in two successive structure curves
did not reliably predict small later changes in the iteration sweep.

Two other updates have narrower evidence. Restricting the multiplicative
update to exactly nonzero observations and their active seed bins can speed
up a nearly empty problem. The Gong and Hu examples each had 250 active
bins out of 254 and favored FFTW. Dividing each update by its column
sensitivity can recover a noiseless edge pole whose slope area was only
partially observed. The same division amplifies uncertainty when that
sensitivity is small. A noisy early-cut comparison would test whether
improved terminal resistance survives conversion to a structure.

:doc:`Filtered Fourier inversion <algorithms/fourier_deconvolution>` is a
separate, single-pass inverse. The FFT kernel uses log-time differences. Comparing its window and cutoff is meaningful
on the same derivative, grid and converter. A Hann result alone cannot rank
the Gaussian, Fermi, rectangular or cosine-sum windows. For a finite record,
also inspect sensitivity to the first and last samples.

Using the native levels in a multiplicative generalized-KL update gives
settled fast modes a contribution to the residual. In a separate basic and
five-time-constant experiment, none of 130 eligible fits had converged at
1,000 updates. Negative noisy inputs were ineligible. A projected iterative
solver for the regularized squared level residual instead targets the ridge
objective when it uses the same matrix, penalty and constraints. Its advantage
would need to be computational. An additive offset can hide excess physical
resistance on an early-cut step. For supplied impedance, retain the physical
zero, the retained levels and the original clock.

Conversion and physical model fitting
-------------------------------------

* **Foster to Cauer.** Lanczos is the default. Polynomial division, Sobhy,
  Khatwani and de Boor-Golub remain available for reproducing published
  methods. Check DC resistance and complex impedance on the same fitted
  network before attributing a knee error to conversion. A small impedance
  discrepancy alone cannot verify the individual physical rungs. See the
  :doc:`converter accuracy and precision study <algorithms/foster_to_cauer_benchmark>`.
* **A known distributed topology.** Direct trust-region fitting uses a
  uniform RC-line forward model and analytic sensitivities. Powell and COBYLA
  support the spectrum-based fitting workflow. Compare prediction and runtime
  at the same section count and initialization. A synthetic taper experiment
  recovered a sufficiently strong real taper, but the measured section location
  varied with order and one device fit reverted to uniform. A 250/500-rung
  directly optimized Cauer ladder could lower step error while worsening
  structure error on a known close pair. Both ideas need additional physical
  evidence before choosing them for device interpretation. See the
  :doc:`distributed fit and objectives <optimization_techniques>`.
* **Using a fitted model.** The theoretical workflow predicts a response
  from given physical sections. Temperature prediction applies an identified
  response to a supplied power history. Bootstrap repeats a fit under an
  assumed noise process. Compare these with a known forward solution,
  measured temperatures or empirical interval coverage, respectively.
  Their outputs answer different questions from standard-step identification.

Experiments worth distinguishing
--------------------------------

**Refitting the amplitude after Bayesian inversion.** Let :math:`p_i` be
the recovered network's step at native time :math:`t_i`, and :math:`y_i`
the supplied level. Holding every time constant fixed gives the nonnegative
least-squares amplitude

.. math::

   a = \max\left(0, \frac{\sum_i p_i y_i}{\sum_i p_i^2}\right).

For a nonzero prediction, multiplying every Foster resistance by :math:`a`
gives the closest scaled step in squared error. The log-time slope scales by
the same factor. The Cauer resistances scale by :math:`a` and capacitances by
:math:`1/a` for positive :math:`a`. Even a better step fit can therefore move
an interface away from its true cumulative resistance. In the matched quick
screen (216 distinct inputs, including clean controls), scaling the
100,000-update result lowered noisy mean absolute total resistance error from
0.453% to 0.111%. Mean Cauer error rose from 2.737 to 2.781 K/W. This trade-off
matters if total resistance is the requested result.

**Changing the derivative before the same inverse.** On that same quick
background, covariance-aware LOWESS followed by 100,000 updates scored
2.051 K/W on Cauer error, versus 2.737 for LOWESS/SURE and 2.661 for the
integrated monotone spline. Their median fit and conversion times were
3.09, 0.59 and 1.07 seconds. Bounded refit scored 1.744 K/W in 0.16 seconds.
These are noisy family-balanced means and host-specific times. A follow-up
used eight different development backgrounds, the ordinary case and both
sides of the 3 mK/W split and line-interface contrasts at 0.05% and 3.2%
noise. Changing only the front end from LOWESS/SURE to covariance LOWESS
lowered mean Cauer error from 2.382 to 1.963 K/W. All eight background means
improved. Bounded refit scored 1.518 K/W on those 80 inputs. The 3.2%
line-interface group showed a trade-off. Covariance LOWESS gave lower
Cauer error than bounded refit (1.781 versus 1.905 K/W) but higher Foster
error (1.214 versus 0.842 K/W) and absolute total resistance error (0.459%
versus 0.249%). To reproduce
the covariance route in the package, select ``deconv_mode="bayesian"``,
``derivative_method="covariance_lowess"`` and ``bay_steps=100_000``.

**Polishing sparse poles off the grid.** A positive LASSO fit can select a
small group of neighboring bins for one true time constant. Locally refitting
those poles improved the sparse three-pole control in a 48-observation pilot.
On the diffusion-line cases, its mean fixed-range Cauer loss was 0.516
versus 0.171 for plain LASSO and 0.099 for bounded refit. This loss uses a
truth-defined resistance interval and differs from published :math:`m_S`.
Compact circuit export and distributed structure recovery would require
different evidence to adopt this refinement.

**The Fourier clock check.** Multiplying all physical time constants and
all measurement times by the same factor preserves every ratio
:math:`t_i/\tau_j`. It must preserve branch resistances. Sampling the
thermal kernel at absolute log timestamps violated this property.
Using signed periodic log-time lags restored it. With the same Hann window
and LOWESS/SURE derivative on the quick roster, noisy mean absolute total
resistance error fell from 58.75% to 1.17% and published Cauer error from
7.881 to 4.898 K/W. The independent fixed-domain structure loss worsened on
84 of 216 distinct inputs. The physical clock check establishes why the
sampling convention matters even on cases where a structure score rises.
A separate clock check covered all seven windows, three grids (63, 250 and
511 requested bins), full and shortened synthetic steps, and one measured
trace each from Gong and Hu. It used the same monotone-spline front end
throughout to isolate the inverse. Across the 84 comparisons, the corrected
terminal resistance changed by less than :math:`3 \times 10^{-13}` percent
when time was scaled by :math:`10^{-4}`. This checks numerical consistency
on measurements without assuming a known device structure.

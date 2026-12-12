.. _six_case_benchmark:

Six physical cases for comparing standard-step fits
===================================================

Can an estimator recover the heat path when quite different networks
produce similar thermal steps? Each generation background contains an
ordinary positive ladder and five controlled physical changes. Fit each
step independently on its own 8,000 native log timestamps. The observations
are supplied impedance with a physical zero at the step origin. Retain the
analytic step, derivative, positive Foster spectrum and physical Cauer curve
for scoring after the fit.

.. list-table::
   :header-rows: 1
   :widths: 23 45 32

   * - Case
     - What changes
     - What can go wrong
   * - Ordinary full step
     - A physical ladder with positive resistances and capacities.
     - Incorrect Cauer knees or overall resistance.
   * - One versus two fast modes
     - Two close rates replace one, preserving resistance and initial slope.
     - Missing the split or introducing a split on the single-mode side.
   * - Relocated fast modes
     - Both sides have two fast modes. Their locations change while total
       resistance, initial slope and initial curvature match.
     - Recovering the right number of poles at the wrong rates.
   * - Weak middle mode
     - A small intermediate contribution competes with a two-mode model.
     - Missing the weak mode or assigning mass to it on both sides.
   * - Diffusion-line interface
     - A uniform and a two-section line share total resistance and capacity.
       The section properties redistribute storage along resistance.
     - Smoothing the interface away or creating an interface on uniform truth.
   * - Terminal resistance
     - Only the resistance of the slow branch changes.
     - Fitting both observed steps closely while missing the change in total.

Matching the size of the physical change
----------------------------------------

For a pair of clean steps on the common acquisition clock, choose the
physical parameter giving the requested separation

.. math::

   d_Z = \sqrt{\frac{1}{n}\sum_i
              [Z_1(t_i)-Z_0(t_i)]^2}.

The three targets are 0.001, 0.003 and 0.009 K/W. For example, a 0.003
K/W change against a 4 K/W total remains a 0.003 K/W change on both clean
and noisy trials. A 0.50 percent noise setting adds Gaussian noise of
standard deviation 0.020 K/W to that trace. These two numbers describe
different features of the experiment. The ordinary ladder has no pair.
All methods receive the same noisy realization. The method receives only
the original timestamps and the supplied impedance.

Scoring the fit and the recovered change
----------------------------------------

* **Cauer structure.** Published :math:`m_S` integrates
  :math:`|\ln C_{\rm fit}(R)-\ln C_{\rm truth}(R)|` over the resistance
  interval defined by the published implementation and its recovered
  endpoint, using the :math:`10^6` J/K cap. Report the signed percentage
  error in the uncapped total resistance and its absolute value alongside it.
  The secondary 5--90 percent truth-range score counts uncovered resistance
  explicitly. A complex-impedance check compares the two representations
  of the *fitted* network.
* **Foster spectrum.** Form the cumulative resistance staircase for each
  spectrum. :math:`m_R` is the square root of the integral of the squared
  difference between the two staircases on :math:`-20\leq\ln(\tau/1\,
  \mathrm{s})\leq10`. Separately compare the fitted impedance and its
  log-time derivative to their analytic references.
* **Physical change.** Use the true difference :math:`d=f_1-f_0` and the
  recovered difference :math:`h=\hat f_1-\hat f_0` on the same axis.
  Score the fraction recovered :math:`g=\langle h,d\rangle/\langle d,d\rangle`
  and relative error :math:`e=\|h-d\|/\|d\|`. Perfect recovery gives
  :math:`g=1, e=0`. Half the true change with exactly the correct shape gives
  :math:`g=e=0.5`. For fast and weak modes the comparison uses cumulative
  Foster resistance in the band of interest. For lines it uses log cumulative
  capacitance on 5--95 percent of the common truth resistance. The terminal
  case has a scalar change in K/W.

The runner compares ridge with a noise-selected penalty, bounded free-total
refit and LOWESS/SURE on 250 requested log bins. Quick runs use 1,000
Bayesian updates for regression checks. Development and qualification use
100,000 updates for structure comparisons. Set ``--bay-steps`` to compare a
different fixed count on identical inputs. The design lock, fit rows and
figure captions record the count. The Bayesian front end uses
``lowess_minimum_support=12``. It estimates the noise standard deviation
from the native step with the :ref:`same noise estimate used by ridge
<ridge_penalty_selection>` and passes it in K/W as ``expected_var``. All
methods use the same Lanczos converter. The 100,000- and 500,000-update rows below
come from a separate matched iteration-length study.

The quick and development rosters use independent backgrounds. Each
background requests 31 curve labels (one ordinary plus two sides at three
strengths for each of five paired cases). Each gets one clean control and
seven noise levels from 0.05 to 3.20 percent. The matched quick run uses
one background and one noisy draw per level. Development uses eight
backgrounds and three draws. Identical control inputs can occur at several
strengths. Consequently 5,456 development requests per method correspond
to 4,752 distinct fits. For comparisons across families, give each family
equal weight, show the ordinary case separately, and keep noise draws
within their generation background when estimating uncertainty.

Development reference
---------------------

A prior development run on this roster gave the following means across
the six noisy families. All methods used Lanczos conversion.
The first refit used a limit of 35 function evaluations. Extending its 162
distinct limited returns to 350 changed the overall mean Cauer error from
1.619 to 1.617 K/W and left mean absolute resistance error near 0.032
percent. Median evaluation count on those 162 inputs was 45.

.. list-table::
   :header-rows: 1

   * - Method
     - Cauer :math:`m_S` (K/W)
     - Foster :math:`m_R` (K/W)
     - Mean absolute total resistance error
   * - Zero-origin ridge with a noise-selected penalty
     - 2.447
     - 1.000
     - 0.124 percent
   * - Bounded free-total refit (350-evaluation replay)
     - 1.617
     - 0.447
     - 0.032 percent
   * - LOWESS/SURE and 1,000 Bayesian updates
     - 3.284
     - 1.012
     - 0.421 percent
   * - LOWESS/SURE and 100,000 Bayesian updates
     - 2.933
     - 0.830
     - 0.421 percent
   * - LOWESS/SURE and 500,000 Bayesian updates
     - 2.814
     - 0.832
     - 0.421 percent

Run the quick comparison from the repository root with one numerical
thread per worker. The review includes family-by-noise results and scored
examples showing impedance, derivative, spectrum and Cauer structure.

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.standard_step.six_case \
       --tier quick --out output/six-case-quick

To compare the three slope estimators with the same long Bayesian inversion,
and Fourier with its Hann window at 0.60, select the arms explicitly:

.. code-block:: bash

   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.standard_step.six_case \
       --tier quick --bay-steps 100000 --methods lowess_sure covariance_lowess monotone_spline fourier \
       --out output/six-case-inverses

The covariance and spline arms use their own native level fits. Both
LOWESS/SURE arms receive the same estimated noise standard deviation.
The Fourier arm uses its window in a single inverse transform.

For development use ``--tier development``. Reserve ``--tier qualification``
for the final frozen methods and fresh backgrounds. Choose a new seed and
the number of backgrounds in advance. Use ``--prepare-only`` to write the
input manifest and ``design.json``. Qualification scoring takes the same
settings, ``--lock`` pointing to that file, and a new output directory.
Each method fits 85 observations per distinct physical curve at that tier
(one clean control plus twelve draws at each of seven noise levels).
The runner's ``--help`` lists the seed, worker and output options.

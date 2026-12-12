.. _six_case_benchmark:

Six physical cases for comparing standard-step fits
===================================================

Two devices can heat up almost identically even if they store heat
in different places. Can a method recover the difference? Start with
one ordinary ladder. Then study five pairs. Within each pair, change
one physical feature and fit each step separately.

A *background* is one complete set of these examples, with its own
physical parameters. Every input contains 8,000 impedance readings at
times spaced evenly on a log axis. Time and impedance share their
physical zero at the step origin. Only the scorer sees the true step,
slope, Foster spectrum and Cauer ladder.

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
  Calculate the signed gain :math:`g=\langle h,d\rangle/\langle d,d\rangle`
  and the relative error :math:`e=\|h-d\|/\|d\|`. Perfect recovery gives
  :math:`g=1, e=0`. Half the true change with exactly the correct shape gives
  :math:`g=e=0.5`. Gain can be negative or greater than one. For example,
  reversing the true change exactly gives :math:`g=-1` and :math:`e=2`.
  Even a gain of one can hide a shape error, so read the relative error
  first. For fast and weak modes the comparison uses cumulative
  Foster resistance in the band of interest. For lines it uses log cumulative
  capacitance on 5--95 percent of the common truth resistance. The terminal
  case has a scalar change in K/W.

By default the runner compares ridge with a noise-selected penalty, bounded free-total
refit and LOWESS/SURE on 250 requested log bins. Quick runs use 1,000
Bayesian updates for regression checks. Development and qualification use
100,000 updates for structure comparisons. Set ``--bay-steps`` to compare a
different fixed count on identical inputs. The design lock, fit rows and
figure captions record the count. The slope estimate for Bayesian inversion uses
``lowess_minimum_support=12``. It estimates the noise standard deviation
from the native step with the :ref:`same noise estimate used by ridge
<ridge_penalty_selection>` and passes it in K/W as ``expected_var``. All
three use the same Lanczos converter. The 100,000- and 500,000-update rows below
come from a separate matched iteration-length study.

The quick and development rosters use independent backgrounds. Each
background requests 31 curve labels (one ordinary plus two sides at three
strengths for each of five paired cases). Each gets one clean control and
seven noise levels from 0.05 to 3.20 percent. The matched quick run uses
one background and one noisy draw per level. Its 248 requests per
method require 216 distinct fits. Development uses eight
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

Read a comparison
~~~~~~~~~~~~~~~~~

Start with ``structure-examples.pdf``. Follow one case from the noisy synthetic
step to the structure function. A small step error can coexist with a
large error in the shape of the ladder. Check the signed total resistance
error below the plots as well. A negative value means the recovered
ladder ends too soon. The vertical scale shows the region around the
reference capacities. A fitted curve can continue outside this view.

- **Where did the resistance go?** The same pages in
  ``individual-resistances.pdf`` show each contribution separately.
  Adjacent time constants can share the resistance of a single process.
  Compare their sum in the cumulative spectrum before counting peaks.
- **How often does this happen?** Open ``focus-scores.pdf`` for a page per
  family. Read the number of fits and failures alongside the errors.
  The percentiles describe the spread of individual results. With only
  one background in a quick run they cannot establish robustness on new
  devices. These plots compare medians on distinct inputs where every
  method supplied all five errors. The family plots in ``family-noise.pdf``
  instead average each available error across the requested cases. A shared
  control counts once per strength in those averages. Both reports time
  distinct fits, including failed attempts.
- **Did the fit recover the physical change?** In ``paired-changes.pdf``,
  compare two independently fitted steps. An error of zero reproduces
  the change exactly. One is the error from predicting no change at
  all. Larger errors are possible. A missing comparison has no score.
  The ordinary ladder has no partner.
- **How long did it take?** The last page of ``family-noise.pdf`` plots
  fit time against structure error. The run times in ``receipt.json``
  also account for scoring and generating the figures.

The ``focus`` folder contains shareable PNGs. Match a case identifier,
noise level and draw to ``scores.csv``. Read ``design.json`` for solver
settings. The detailed pair results are in ``paired_scores.csv``.

To study just one or two questions, add ``--focus`` on a quick or
development run. This example keeps the same backgrounds, noise draws
and strength levels as the corresponding families of the full run.

.. code-block:: bash

   python -m benchmarks.standard_step.six_case --tier quick \
       --focus weak line_interface --out output/weak-and-interface

The other family names are ``ordinary``, ``split``, ``relocate`` and
``terminal``. A subset average describes only the families selected.
An ordinary-only run has no pair reports. Qualification uses the full
set of families.

Compare inversion settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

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

Comparing direct structure fits
-------------------------------

The three additional methods use the same public standard workflow. Run
each panel in a new directory so the six-case average keeps its original
family weights.

.. code-block:: bash

   for panel in six_case graded device spreading
   do
       OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.standard_step.six_case \
           --tier quick --panel "$panel" --out "output/quick-$panel" \
           --methods poles_or_line smooth_cauer generalized_cauer bounded_refit ridge lowess_sure
   done

* ``poles_or_line`` compares movable poles with uniform, two-section
  and :ref:`tapered <tapered_line>` diffusion lines. The pole solution
  uses Lanczos. A winning line supplies its own discretized ladder.
  For ``step_fit_choice=tapered_diffusion_line``, ``taper_radius_ratio`` in ``scores.csv``
  records the fitted outlet radius divided by the inlet radius.
  Other rows leave this field empty.
* ``smooth_cauer`` fits a positive ladder with smooth log capacity density.
  ``generalized_cauer`` also tests localized jumps in that density. Both
  return their fitted ladders directly.

Read ``step_fit_choice`` and ``structure_source`` in ``scores.csv`` to see
which model and structure were actually used. The 250 requested log points
do not fix the number of poles or rungs. Each fit must pass the same
complex-port check. An explicit false ``step_fit_converged`` marks a
returned fit at its iteration limit. Its scores remain available, while
``fixed_cauer_strict`` charges the full missing penalty of :math:`\ln 100`
as it does for a failed fit. A blank flag means no convergence flag was
reported. Check counts in ``receipt.json`` for distinct fits.

Supplementary development panels
---------------------------------

These are synthetic stress tests. Each quick run uses a subset of the
development structures with separate noise draws. Keep the two tiers
together as development evidence. The supplementary panels have no
qualification tier. Each physical curve gets a clean control and the same
seven noise levels as the six-case roster, with one draw per level for
quick and three for development.

.. list-table::
   :header-rows: 1

   * - Panel
     - Curves per background
     - Quick backgrounds / fits per method
     - Development backgrounds / fits per method
   * - Graded
     - 19
     - 1 / 152
     - 6 / 2,508
   * - Device-shaped stacks
     - 8
     - 2 / 128
     - 14 / 2,464
   * - Heat-spreading controls
     - 4
     - 2 / 64
     - 14 / 1,232

**Graded ladders.** Starting with 32, 40, 48, 56, 64 or 80 rungs, plant an
upward or downward change in :math:`dC/dR` at 20, 50 or 75 percent of
total resistance. Localize the jump with a Gaussian envelope and rescale
to preserve total capacitance. Every link resistance stays fixed. Tune
the amplitude for 1, 3 or 9 mK/W clean-step RMS against the shared smooth
control. The control is scored once. Within a site and direction the same
standardized noise is used across strengths.

**Device-shaped stacks.** Fit a synthetic background of two to five
uniform distributed sections to one trace per device in the v2.0.0
measured corpus. Alternate conditions in manifest order within each
source. Fit the original impedance levels by bounded least squares with
zero offset. Prefer a shorter cascade by charging 0.035 percentage points
of relative RMS for each section beyond two. The frozen inputs in
``benchmarks/standard_step/six_case_devices.json`` list the trace, clock
limits, section pairs (K/W, J/K), slab capacity and three radius ratios.
The quick subset uses Gong Ga2O3 B and Hu F2. These fits provide plausible
shapes. The internals of the measured devices remain unknown.

For fractional distance :math:`u` through a section, let the radius
relative to the inlet be :math:`1+(g-1)u`. Resistance per length is
inversely proportional to area and capacity per length is proportional
to area. Compare the straight stack with widening at the source, widening
in the most resistive deeper section and widening followed by constriction.
Widening uses :math:`g=2` and constriction uses :math:`g=0.6`. Preserve
section totals except for the fixed-material variant, where widening the
deeper section halves its resistance and multiplies its capacity by
:math:`7/3`. Three further variants taper the most resistive section to
produce the 1, 3 and 9 mK/W continuum contrasts.

**Heat-spreading controls.** Use ``--panel spreading`` to check whether
the fit recognizes widening and narrowing, and whether it incorrectly
chooses a taper on a uniform line or an abrupt change. These controls
represent a single slab. Use ``--panel device`` to see what happens when
only part of a longer stack changes shape. The fitted taper always spans
the entire path.

Match only the stack resistance and half-rise
time with a uniform slab. Compare that slab with widening, constriction
and an abrupt two-section control with equal resistances and a 20/80
capacity split. Both device-based panels use a 720-cell heat balance with
an isothermal sink. Integrate inverse area on each link and area on the
adjacent half cells at each node. Extend only the synthetic clock to the
terminal plateau. The scored truth is the finite ladder. Discretization
changes the matched contrasts by less than 0.00025 mK/W.

Each supplementary panel reports per-fit errors, examples and a separate
equal-family mean. In ``strengths.csv``, compare each changed case to its
control on the common native clock. Zero in the nominal strength column
denotes a case without an RMS target. Only the original six-case panel
computes the feature-specific recovery scores in ``paired_scores.csv``.

The section parameters derive from the measured data of
`Hehe Gong, Xin Yang and coauthors <https://doi.org/10.6084/m9.figshare.31374319.v1>`_
(`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_) and
`Dong Hu <https://doi.org/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1>`_
(`CC0 <https://creativecommons.org/publicdomain/zero/1.0/>`_).
See ``benchmarks/measured_transients/INVENTORY.md`` for the source records,
authors and preprocessing.

Theory
================

.. _two_branch_step:

How a power step becomes a curve
--------------------------------

Imagine applying a constant extra watt to a device and recording its junction
temperature. At each time :math:`t`, divide the temperature rise by the added
power. The result is the thermal step impedance :math:`Z(t)`, in kelvins per
watt (K/W). We will build a small example for which we know the answer, then
work backwards as we would with a measurement.

Start with one thermal resistance :math:`R` and one heat capacity :math:`C`.
Let :math:`\theta` be the temperature rise above a sink held at a fixed
temperature. With an applied power :math:`P`, heat leaves through the
resistance at :math:`\theta/R` watts. The power left over warms the capacity:

.. math::

   C\,\frac{d\theta}{dt}=P-\frac{\theta}{R}.

At the start, :math:`\theta=0` and all the added power warms the capacity.
Eventually all the power leaves through the resistance. Setting the rate of
warming to zero gives the final rise :math:`\theta=PR`. To find the rise
*in between*, call the remaining distance to that final temperature
:math:`u=PR-\theta`. Substitution gives
:math:`du/dt=-u/(RC)`. In words, the larger the remaining gap, the faster
it closes. Divide by :math:`u` and collect time on the right. Integrating
adds up the change from the starting gap :math:`u(0)` to the remaining gap
:math:`u(t)`:

.. math::

   \int_{u(0)}^{u(t)}\frac{dv}{v}
     =-\int_0^t\frac{dt'}{RC}
   \quad\Longrightarrow\quad
   \ln\!\frac{u(t)}{u(0)}=-\frac{t}{RC}.

Taking the exponential undoes the logarithm. Since :math:`u(0)=PR`,

.. math::

   u(t)=PR\,e^{-t/(RC)}, \qquad
   Z(t)=\frac{\theta(t)}{P}=R\left(1-e^{-t/(RC)}\right).

The product :math:`\tau=RC` is the **time constant**, in seconds. After one
time constant, :math:`e^{-1}\approx0.368` of the gap remains, so the response
has reached about 63% of its final height. :math:`R` sets that height.

What can we recover from the curve?
-----------------------------------

Suppose a device's response is the sum of two such contributions. This is
a two-branch **Foster model**. Give each branch a final height of 1 K/W.
Let the fast branch have a time constant of 1 s and the slow branch 3 s.
At 1 s the fast branch contributes :math:`1-e^{-1}=0.632` K/W. The slow
one has had only a third of its time constant, so it contributes
:math:`1-e^{-1/3}=0.283` K/W. Their sum, before rounding, is 0.916 K/W.

.. figure:: /_static/two-branch-step.png
   :alt: Fast and slow branches sum to 0.916 K/W at one second. Assigning all resistance to the fast branch gives 1.264 K/W there. Both models approach 2 K/W.

   The left panel adds two known branches to predict a step. In the right
   panel the circles are two samples generated from that sum. Both candidate models reach
   the same final height. The samples during the rise distinguish them.

In a measurement we know the elapsed times and the combined response.
Suppose for now that we also know the two time constants. How much
resistance belongs to each? Call the unknown heights :math:`R_1` and
:math:`R_2`. Writing out the sum at two times gives two equations:

.. math::

   0.632\,R_1 + 0.283\,R_2 &\approx 0.916 \quad (t=1~\mathrm{s}),\\
   0.950\,R_1 + 0.632\,R_2 &\approx 1.582 \quad (t=3~\mathrm{s}).

Try assigning both K/W to the fast branch. The first prediction is
:math:`0.632\times2=1.264` K/W, about 0.35 K/W above the sample.
We can also solve for the heights without guessing. Multiply the first
equation by :math:`0.950/0.632\approx1.50` to make its fast-branch
coefficient match the second. Subtract it from the second equation.
The fast branch cancels, leaving approximately :math:`0.206 R_2=0.206`.
Thus the slow branch has :math:`R_2\approx1` K/W. Substituting it into
the first row gives :math:`R_1\approx(0.916-0.283)/0.632\approx1` K/W.
Rounding accounts for the last digit.

This is the distinction between the **forward problem** (predict sample values
from branches) and the **inverse problem** (infer branches from samples).
What if we also have to infer the time constants? Try 1 and **5 s**.
Solving those same two equations with the new coefficients gives heights
of approximately 1.118 and 1.153 K/W. Both models reproduce both readings
before rounding. At 10 s the original predicts **1.964 K/W** and the
alternative **2.115 K/W**. A third reading there could distinguish them.
This is why a good fit at the measured times can leave individual branch
parameters uncertain.

Where the algorithms enter
--------------------------

Follow a measured step from left to right in the table below. There are
two routes to a Foster spectrum. One fits the step heights directly.
The other estimates the slope against log time and then inverts the
blurring caused by the thermal kernel. Once either route has assigned a
resistance in K/W to each time scale, the same converters can build a
ladder and its structure function.

.. list-table:: From readings to an equivalent network
   :header-rows: 1
   :widths: 23 43 34

   * - Starting quantity
     - Calculation
     - Result
   * - Supplied impedance, temperature, voltage or T3Ster readings
     - :ref:`Input calibration <nid_input_calibration>` and
       :ref:`log-time coordinates <nid_logarithmic_time>`
     - Elapsed time in seconds and a step in K/W
   * - Measured step
     - :ref:`Dense ridge <dense_ridge_fit>` fits passive heights.
       Fix its penalty, use :ref:`automatic selection <ridge_penalty_selection>`,
       or weight poorly resolved branches. :ref:`Compact Foster <compact_foster_fit>`
       also moves the time constants. :doc:`Positive LASSO
       <theory/algorithms/lasso_deconvolution>` can set heights to zero.
     - Branch resistances and time constants, which predict the level and slope
   * - Measured step, for an inverse that uses the slope
     - :ref:`Legacy or tuned LOWESS/SURE <nid_lowess>` fits local lines.
       :ref:`Covariance-aware LOWESS <covariance_lowess_fit>` estimates
       correlated noise. :ref:`Integrated splines <monotone_spline_fit>`
       fit a nonnegative slope through its integral.
     - Smoothed level and slope per unit of natural-log time
   * - Log-time slope
     - :ref:`Bayesian inversion <nid_bayes_deconv>` predicts the slope and
       redistributes the observed signal. The :ref:`FFT Bayesian update
       <bayesian_fft_update>` accelerates that iteration.
       :ref:`Fourier inversion <nid_fft_deconv>` divides by the kernel and
       applies a frequency window.
     - Spectrum on the log-time-constant grid. Bayesian-weighted
       :doc:`adaptive LASSO <theory/algorithms/lasso_deconvolution>` can
       use this Bayesian spectrum to weight a final fit to the measured step.
   * - :ref:`Foster resistances and capacitances <nid_foster_network>`
     - :ref:`Polynomial division <worked_cauer_conversion>`,
       :ref:`Lanczos <nid_lanczos>`, :ref:`de Boor-Golub <nid_boor_golub>`,
       :ref:`Khatwani <nid_khatwani>` or :ref:`Sobhy <nid_sobhy>`.
       The last two share a :ref:`continued-fraction conversion <J-fraction>`.
     - Cauer rungs with the same terminal impedance. Their running totals
       give the :ref:`structure functions <structure_functions>`.

.. list-table:: Using or checking the resulting model
   :header-rows: 1
   :widths: 26 74

   * - Question
     - Calculation
   * - What step would a known heat path produce?
     - :ref:`Simulate uniform RC-line sections <theoretical_rc_line>` from their resistances and capacitances.
   * - Can a shorter distributed model reproduce a measured step?
     - :ref:`Powell or COBYLA <impedance_fit_optimizers>` evaluates trial
       models through their spectra. :ref:`Trust-region fitting <direct_step_fit>`
       predicts the step and its sensitivities directly.
   * - How sensitive is the result to the assumed noise?
     - :ref:`Bootstrap <bootstrap_uncertainty>` generates and refits replica
       steps. :ref:`Comparison metrics <comparison_metrics>` measure errors
       against a known reference, and the :ref:`measured benchmark
       <public_standard_step_benchmark>` checks held-out step readings.
   * - How much will the temperature rise under another power history?
     - :ref:`Temperature prediction <nid_power_prediction>` combines power
       in W with the fitted impulse response per second.

For the physical background, sections 1.4 and 1.5 of Nils J. Ziegeler's
2022 dissertation connect lumped RC networks to thermal measurements.
Section 1.6 derives the classical inverse methods and Foster-to-Cauer
conversion. Sections 2.1.2--2.1.5 cover window selection, deconvolution
and reconstruction on a finite record, and section 2.2 develops the
optimization objectives. The worked examples here also cover the newer
positive ridge fits, derivative estimators and FFT Bayesian backend.
`Thermal Equivalence Networks for Analysis of Transient Thermography
<https://doi.org/10.25819/ubsi/10172>`_

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   theory/nid_overview
   
   
   theory/algorithms/differentiation
   theory/algorithms/step_estimators
   theory/algorithms/fourier_deconvolution
   theory/algorithms/bayesian_deconvolution
   theory/algorithms/lasso_deconvolution
   
   theory/structure_functions

   theory/algorithms/foster_network
   theory/algorithms/polynomial_long_division
   theory/algorithms/J-fraction
   theory/algorithms/khatwani_method
   theory/algorithms/sobhy_method
   theory/algorithms/de_boor_golub
   theory/algorithms/lanczos
   theory/algorithms/foster_to_cauer_benchmark
   theory/algorithms/standard_step_benchmark
      
   theory/optimization_techniques
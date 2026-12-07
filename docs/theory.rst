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

* :ref:`step_estimators` starts from equations like these and shows how the
  standard ridge fit chooses branch heights when many time constants are
  possible. Compact Foster fitting also adjusts the time constants.
* :ref:`nid_logarithmic_time` shows why a slope measured per second changes
  when you plot it against log time. It follows one 3 s branch from that
  slope to its time-constant spectrum.
* :ref:`nid_derivation` explains how to estimate the local slope of a trace.
  :ref:`nid_bayes_deconv` and :ref:`nid_fft_deconv` use that slope to infer
  which time scales contributed. :doc:`theory/algorithms/lasso_deconvolution`
  works directly with the step and encourages a sparse set of branches.
* :ref:`worked_cauer_conversion` follows the same two branches through a
  change of network representation. :ref:`structure_functions` shows how to
  read the resulting resistance and capacity along an equivalent heat path.

For the physical background, sections 1.4 and 1.5 of Nils J. Ziegeler's
2022 dissertation connect lumped RC networks to thermal measurements.
Section 1.6 develops the classical identification algorithms.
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
.. _J-fraction:

J-fraction Route to the Cauer Ladder
=======================================

Khatwani's and Sobhy's methods compute the same intermediate continued
fraction from the rational Foster impedance. Its coefficients describe
an impedance but have no direct circuit interpretation. Normalizing
each denominator gives the **J-fraction**, whose coefficients then give
the resistances and capacities of the **Stieltjes (S-) fraction**.
See the `2022 J-fraction paper <https://doi.org/10.1109/THERMINIC57263.2022.9950656>`_.

.. _starting-point-rational-impedance:

Writing the Foster impedance as a ratio of polynomials
------------------------------------------------------
Combining the Foster branches over a common denominator gives the
driving-point impedance in rational form.

.. math::
   :label: eq:rational_impedance

   Z(s)=
   \frac{\alpha_0+\alpha_1s+\dots+\alpha_{N-1}s^{N-1}}
        {\beta_0+\beta_1s+\dots+\beta_{N-1}s^{N-1}+\beta_Ns^{N}} .

The goal is to rewrite :eq:`eq:rational_impedance` as the Cauer (S-) fraction of length *2 N*
whose coefficients are the **thermal resistances** and
**thermal capacitances**.

J-fraction representation
-----------------------------
Both Khatwani's and Sobhy's schemes build the continued fraction

.. math::
   :label: eq:j_fraction

   Z(s)=
   \cfrac{a_1^{2}}{s-b_1-\cfrac{a_2^{2}}{s-b_2-\ddots-
   \cfrac{a_N^{2}}{s-b_N}}}\!,

known as a **J-fraction**.  
The *auxiliary* parameters :math:`a_i^2` and :math:`b_i` come from
normalizing the denominators of the following fraction

.. math::
   :label: eq:simpler_form

   Z(s)=
   \cfrac{1}{
     H_1 s+h_1+
     \cfrac{1}{
       H_2 s+h_2+\ddots+
       \cfrac{1}{H_N s+h_N}}}

with :math:`H_i , h_i` computed either from the **Markov parameters**
(Khatwani) or by Sobhy's direct iteration. This is referred to as the :math:`H`–:math:`h` continued fraction.

Write :math:`F_i=H_i s+h_i+1/F_{i+1}` for the denominator beginning
at rung :math:`i`, with :math:`F_N=H_Ns+h_N` and :math:`Z=1/F_1`.
Dividing by :math:`H_i` makes the coefficient of :math:`s` equal to one.
In the last term, replacing :math:`F_{i+1}` by
:math:`H_{i+1}(F_{i+1}/H_{i+1})` gives

.. math::

   \frac{F_i}{H_i}=s+\frac{h_i}{H_i}
        +\frac{1/(H_i H_{i+1})}{F_{i+1}/H_{i+1}}.

Read off the coefficients of :eq:`eq:j_fraction`, including the
factor :math:`1/H_1` in its numerator.

.. math::
   :label: eq:j_conversion

   \begin{aligned}
   a_1^{2}&=\frac{1}{H_1},
   &\;
   a_i^{2}&=-\frac{1}{H_i H_{i-1}},\\
   b_1&=-\frac{h_1}{H_1},
   &\;
   b_i&=-\frac{h_i}{H_i}.
   \end{aligned}

.. _from-j-to-s-fraction:

Turning J-fraction coefficients into physical ladder elements
-------------------------------------------------------------
The J-fraction :eq:`eq:j_fraction` must be rearranged into the *Stieltjes* or
**S-fraction**

.. math::
   :label: eq:s_fraction

   Z(s)=\cfrac{1}{
          c_1 s+\cfrac{1}{
          c_2+\cfrac{1}{
          c_3 s+\ddots+\cfrac{1}{c_{2N}}}}}\!,

with :math:`c_{2k-1}=C'_k` and :math:`c_{2k}=R'_k`. To see why the
conversion works, let :math:`Z_k` be the impedance looking into Cauer
rung :math:`k`, and let :math:`g_k=1/R'_k` be its series conductance.
Set :math:`g_0=0` because there is no preceding resistor at the input.
The parallel capacity and the series path give

.. math::

   \frac{1}{Z_k}=sC'_k+\frac{1}{R'_k+Z_{k+1}}
                =sC'_k+g_k-\frac{g_k^2}{1/Z_{k+1}+g_k}.

The second equality follows by putting the last two terms over their
common denominator. At the final rung the correction vanishes because
:math:`Z_{N+1}=0`. Define :math:`D_k=(1/Z_k+g_{k-1})/C'_k` to give
all denominators the same leading coefficient. Then

.. math::

   D_k=s+\frac{g_{k-1}+g_k}{C'_k}
       -\frac{g_k^2/(C'_k C'_{k+1})}{D_{k+1}},\qquad
   Z_1=\frac{1/C'_1}{D_1}.

For :math:`k=N`, :math:`D_N` contains only the first two terms. Matching
this form to :eq:`eq:j_fraction` gives the coefficient identities

.. math::
   :label: eq:j_cauer_coefficients

   a_1^2=\frac{1}{C'_1},\qquad
   b_k=-\frac{g_{k-1}+g_k}{C'_k},\qquad
   a_{k+1}^2=\frac{g_k^2}{C'_k C'_{k+1}}\quad(k<N).

These identities determine the rungs in order. Obtain the first capacity
from :math:`a_1^2` and the first conductance from :math:`b_1`. For each
later pair, solve for the next capacity from :math:`a_{k+1}^2`, then for
the next conductance from :math:`b_{k+1}`. In terms of the alternating
:math:`c_k`, the resulting formulas are as follows.

Initial step

.. math::
   :label: eq:initial_step

   c_1=\frac{1}{a_1^{2}},\qquad
   c_2=-\frac{a_1^{2}}{b_1}.

Recursive update for :math:`i>0`

.. math::
   :label: eq:recursive_update

   \begin{aligned}
   c_{2i+1}&=
     \frac{1}{c_{2i-1}c_{2i}^{\,2}a_{i+1}^{2}},\\[4pt]
   c_{2i+2}&=
     -\frac{c_{2i}}{1+c_{2i+1}c_{2i}b_{i+1}} .
   \end{aligned}

Iterate until :math:`i=N-1` to obtain all :math:`2N` coefficients.

Worked two-branch conversion
----------------------------

For :ref:`the two-branch impedance <worked_cauer_conversion>`, either
:ref:`Khatwani's table <khatwani_example>` or
:ref:`Sobhy's table <sobhy_example>` gives

.. math::

   (H_1,h_1)=(3/4,5/8),\qquad (H_2,h_2)=(-16,-8).

The negative coefficients belong to the intermediate fraction. Normalizing
its denominators gives

.. math::

   a_1^2=\frac{4}{3},\qquad a_2^2=-\frac{1}{(3/4)(-16)}=\frac{1}{12},
   \qquad b_1=-\frac{5}{6},\qquad b_2=-\frac{1}{2}.

Equation :eq:`eq:j_cauer_coefficients` first gives :math:`C'_1=3/4`
J/K and :math:`g_1=(5/6)(3/4)=5/8` W/K. The second rung then gives
:math:`C'_2=(5/8)^2/[(1/12)(3/4)]=25/4` J/K and
:math:`g_2=(1/2)(25/4)-5/8=5/2` W/K. Inverting the two
conductances yields :math:`R'_1=8/5` and :math:`R'_2=2/5` K/W. This
is the same ladder obtained by long division, with a DC resistance of
:math:`8/5+2/5=2` K/W.

.. _algorithm-outline:

The conversion steps in order
-----------------------------

.. admonition:: J-fraction Algorithm for Foster-to-Cauer Conversion

    **Input:** :math:`\{\alpha_k\}`, :math:`\{\beta_k\}` (numerator / denominator of :math:`Z(s)`)

    **Output:** :math:`\{R'_k, C'_k\}` for :math:`k = 1 \ldots N` (Cauer ladder)

    #. Compute :math:`\{H_k, h_k\}`  (using Khatwani or Sobhy formulae)
    #. Convert :math:`(H, h) \rightarrow (a^2, b)` using :eq:`eq:j_conversion`
    #. Initialize :math:`c_1, c_2` using :eq:`eq:initial_step`
    #. **for** :math:`i = 1 \ldots N-1` **do**
        #. Compute :math:`c_{2i+1}, c_{2i+2}` using :eq:`eq:recursive_update`
    #. **end for**
    #. Map :math:`c_1, c_2, c_3, \ldots` to :math:`C'_1, R'_1, C'_2, R'_2, \ldots`

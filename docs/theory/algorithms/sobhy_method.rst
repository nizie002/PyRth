.. _nid_sobhy:

Sobhy's Method
==============
**Sobhy's algorithm** also converts the rational impedance
:math:`Z(s)` (Equation :eq:`sobhy_zs`) to the :math:`H`–:math:`h` continued fraction of Equation :eq:`sobhy_h_h_frac`,
using the original numerator and denominator coefficients. It builds
interlaced rows :math:`A` and :math:`B` whose first columns give
:math:`H_i` and :math:`h_i`.

Sobhy's method is faster than Khatwani's, but requires the same arbitrary-precision as polynomial long division.

.. _initialisation:

Starting the table with the impedance polynomials
-------------------------------------------------
Write again

.. math:: 
   :label: sobhy_zs

   Z(s)=
   \frac{\alpha_0+\alpha_1s+\dots+\alpha_{N-1}s^{N-1}}
        {\beta_0+\beta_1s+\dots+\beta_{N-1}s^{N-1}+\beta_N s^{N}} .

The :math:`H`–:math:`h` continued fraction for this is:

.. math::
   :label: sobhy_h_h_frac

   Z(s)=
   \cfrac{1}{
     H_1 s+h_1+
     \cfrac{1}{
       H_2 s+h_2+\ddots+
       \cfrac{1}{H_N s+h_N}}}


Create the calculation table (un-labelled positions are zero)

.. math::
   :label: sobhy_calc_table

   \begin{pmatrix}
   A_{0,1}&A_{0,2}&A_{0,3}&\dots&\dots&A_{0,N+1}\\
   B_{0,1}&B_{0,2}&B_{0,3}&\dots&\dots&B_{0,N+1}\\[2pt]
   A_{1,1}&A_{1,2}&A_{1,3}&\dots&A_{1,N}&\\
   B_{1,1}&B_{1,2}&B_{1,3}&\dots&B_{1,N}&\\
   \vdots &\vdots & &    &  &\\
   A_{N,1}\\
   B_{N,1}
   \end{pmatrix}\!.

Seed rows

.. math::
   :label: sobhy_seed_rows

   A_{0,j}=B_{0,j}= \beta_{N+1-j},\qquad
   A_{1,j}= \alpha_{N-j}.

.. _iterative-filling-rule:

How two rows determine the next row
-----------------------------------

Read each row as a polynomial with coefficients in descending order.
When the current fraction is :math:`A_i(s)/A_{i-1}(s)`, its reciprocal
has a linear quotient because the degrees differ by one. Remove the
leading term and then the constant term of that quotient.

.. math::

   B_i(s)=A_{i-1}(s)-H_i s A_i(s),\qquad
   A_{i+1}(s)=B_i(s)-h_i A_i(s).

The two steps yield :math:`A_{i-1}/A_i=H_i s+h_i+A_{i+1}/A_i`.
Inverting gives one level of the :math:`H`–:math:`h` fraction.
The ratio of leading coefficients at each subtraction is the unique
multiplier that cancels the highest remaining power of :math:`s`.

First form :math:`B_1` from the two known rows. Scale the numerator
row by :math:`A_{0,1}/A_{1,1}` so its first entry matches that of the
denominator row. Subtract the rows. The leading entry cancels; drop that
entry and keep the rest:

.. math::

   B_{1,j}=A_{0,j+1}-(A_{0,1}/A_{1,1})A_{1,j+1},\qquad 1\le j\le N.

For the :ref:`worked example <worked_cauer_conversion>` the denominator
coefficients in descending order are (3, 4, 1) and the numerator
coefficients, padded with zero, are (4, 2, 0). The multiplier is
:math:`3/4`, so the first subtraction gives (0, 2.5, 1). The first
:math:`B` row is (2.5, 1). Scaling both input rows by the same factor,
as the implementation does, leaves the coefficient ratios unchanged.

For :math:`i=2,\ldots,N` and :math:`j=1,\ldots,N+1-i`, repeat this
cancellation with the most recent rows:

.. math::
   :label: sobhy_iterative_a

   A_{i,j}=B_{\,i-1,j+1}-\frac{B_{\,i-1,1}}{A_{\,i-1,1}}\;A_{\,i-1,j+1},

.. math::
   :label: sobhy_iterative_b

   B_{i,j}=A_{\,i-1,j+1}-\frac{A_{\,i-1,1}}{A_{\,i,1}}\;A_{\,i,j+1}.

Proceed until every element needed for the first columns
:math:`A_{i,1},\,B_{i,1}` (*i* = 1…*N*) has been computed.

.. _extracting-h-and-h:

Reading the continued-fraction coefficients from the table
----------------------------------------------------------
Simply

.. math::
   :label: sobhy_h_h_coef

   H_i=\frac{A_{i-1,1}}{A_{i,1}},\qquad
   h_i=\frac{B_{i,1}}  {A_{i,1}},\qquad i=1,\dots,N.

These coefficients give the :math:`H`–:math:`h` continued fraction (Equation :eq:`sobhy_h_h_frac`); convert
to J- and S-fractions with the formulas collected on the
:ref:`J-fraction` page to obtain the Cauer ladder.

.. _sobhy_example:

Completing the two-branch calculation
-------------------------------------

Continue from the unnormalized rows :math:`A_0=(3,4,1)`,
:math:`A_1=(4,2)`, and :math:`B_1=(5/2,1)`. The first ratios are
:math:`H_1=3/4` and :math:`h_1=(5/2)/4=5/8`. Subtracting
:math:`h_1 A_1` from :math:`B_1` leaves the constant
:math:`A_2=1-(5/8)(2)=-1/4`.
Now :math:`H_2=4/(-1/4)=-16`, so subtracting :math:`H_2s A_2` from
:math:`A_1` leaves :math:`B_2=2`. It follows that
:math:`h_2=2/(-1/4)=-8`. Subtracting :math:`h_2 A_2` leaves zero,
which ends the fraction. Continue from these coefficients in the
:ref:`J-fraction calculation <J-fraction>`.

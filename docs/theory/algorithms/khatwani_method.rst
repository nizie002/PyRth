.. _nid_khatwani:

Khatwani's Method
===================

**Khatwani's algorithm** converts the rational driving-point impedance
straight into the :math:`H_k,h_k` continued fraction (Equation :eq:`eq:simpler_form` of the
:ref:`J-fraction` page).  The scheme relies only on

1. The first :math:`2N` high-frequency expansion coefficients of :math:`Z(s)`, called
   **Markov parameters**,
2. A fast **polynomial inverse** built by Newton doubling,
3. A triangular **calculation table** that yields :math:`H_i, h_i`.

Khatwani's method requires arbitrary-precision floating-point arithmetic and for very large systems,
precision limitations can become even more severe than in polynomial long division.

.. _prerequisites:

Which impedance polynomials enter the calculation?
--------------------------------------------------

Start from the rational form (same as Equation :eq:`eq:rational_impedance` earlier)

.. math::
   :label: eq:khatwani_rational

   Z(s)=
   \frac{\alpha_0+\alpha_1s+\dots+\alpha_{N-1}s^{N-1}}
        {\beta_0+\beta_1s+\dots+\beta_{N-1}s^{N-1}+\beta_N s^{N}} .

.. _markov-parameters:

Getting the Markov parameters from the impedance at high frequency
------------------------------------------------------------------

Introduce a reciprocal variable :math:`u=1/s`. Large positive :math:`s`
now corresponds to :math:`u` close to zero. The Markov parameters
:math:`y_i` are the coefficients in the power series

.. math::
   :label: eq:markov_expansion

   Z(1/u)=y_1u+y_2u^2+\cdots.

To obtain these coefficients, substitute :math:`s=1/u` in the rational
impedance. Multiply top and bottom by :math:`u^N/\beta_N` to clear all
negative powers and make the constant denominator term one. For the
:ref:`two-branch example <worked_cauer_conversion>` this changes
:math:`(2+4s)/(1+4s+3s^2)` into
:math:`[(4/3)u+(2/3)u^2]/[1+(4/3)u+(1/3)u^2]`. Comparing the
coefficients of :math:`u` gives :math:`y_1=4/3`. For a general network,

.. math::
   :label: eq:zt_expanded

   Z(1/u)=\frac{\gamma_1 u+\gamma_2 u^2+\cdots+\gamma_N u^N}
                {1+\delta_1 u+\delta_2 u^2+\cdots+\delta_N u^N},

where the new coefficients are

.. math::
   :label: eq:gamma_delta

   \gamma_i=\alpha_{N-i}/\beta_N ,
   \qquad
   \delta_i=\beta_{N-i}/\beta_N .


The strategy to obtain the Markov parameters is to invert the denominator of :eq:`eq:zt_expanded` and multiply
it with the numerator. In the following, an algorithm for polynomial inversion is described.

Polynomial inverse by Newton doubling
-------------------------------------

Let

.. math::
   :label: eq:poly_p

   P(u)=1+\delta_1 u+\dots+\delta_N u^N .

We need :math:`Q(u)=P(u)^{-1}` through degree :math:`2N-1` so that
:math:`Z(1/u)=Q(u)\,(\gamma_1 u+\dots+\gamma_N u^N)` reproduces the first
:math:`2N` Markov parameters.

For any integer :math:`i` we call
:math:`Q_i(u)` an inverse accurate through power :math:`i-1` if

.. math::
   :label: eq:i_degree_inverse

   P(u)\,Q_i(u)=1+\mathcal O\!\bigl(u^{\,i}\bigr) .

Set :math:`Q_1(u)=1`. With

.. math::
   :label: eq:error_term

   E_i(u)=\frac{P(u)\,Q_i(u)-1}{u^{\,i}}

the product error is :math:`P Q_i-1=u^i E_i`. Multiply the old inverse
by :math:`1-u^i E_i`. The two opposite linear error terms cancel because
:math:`(1+u^i E_i)(1-u^i E_i)=1-u^{2i}E_i^2`. The error now starts at
twice the previous power. This gives the **doubling update**

.. math::
   :label: eq:doubling_update

   \begin{aligned}
   Q_{2i}(u)&=Q_i(u)-u^{\,i}\,E_i(u)\,Q_i(u) ,\\
   E_{2i}(u)&=-\bigl[E_i(u)\bigr]^{2} .
   \end{aligned}

Double the index :math:`i` until :math:`i\ge 2N`. Multiply that
:math:`Q_i(u)` by the numerator and keep the coefficients of :math:`u`
through :math:`u^{2N}`. These are the required Markov parameters.
The numerator starts with :math:`u`, so an inverse error starting at
:math:`u^i` first affects the product at :math:`u^{i+1}`.

.. _triangular-calculation-table:

Building the table that produces the fraction coefficients
----------------------------------------------------------

Each table row represents a power series
:math:`P_i(u)=\sum_{j\ge 1}A_{i,j}u^{j-1}`. Start with
:math:`P_1=1` and :math:`P_2=Z(1/u)/u`. The impedance at the start of
fraction level :math:`i` is :math:`uP_{i+1}/P_i`. Its reciprocal must
be :math:`H_i/u+h_i`, plus the next level :math:`uP_{i+2}/P_{i+1}`.
Multiplying by :math:`uP_{i+1}` gives

.. math::

   u^2P_{i+2}(u)=P_i(u)-(H_i+h_i u)P_{i+1}(u).

Choose :math:`H_i` and :math:`h_i` so that the constant and linear
coefficients on the right vanish. This gives the two ratios below.
Dividing what remains by :math:`u^2` shifts the coefficient index by
two and gives the next table row.

The table shows the needed columns with indices starting at one. Unfilled entries are zero.
PyRth carries two extra columns because it seeds the second row with :math:`2N+2` Markov parameters.

.. math::
   :label: eq:triangular_matrix

   \begin{pmatrix}
     A_{1,1} \\[2pt]
     A_{2,1} & A_{2,2} & \dots & A_{2,j} & \dots & \dots & A_{2,2N}\\
     A_{3,1} & A_{3,2} & \dots & A_{3,j} & \dots  & A_{3,2N-2} &\\
     A_{4,1} & A_{4,2} & \dots & \dots & A_{4,2N-4} & & \\[-2pt]
     \vdots  & \vdots  & \vdots &  &  &  & \\
     A_{N+1,1}&A_{N+1,2}& & & & & \\
   \end{pmatrix}

* initialise :math:`A_{1,1}=1` , :math:`A_{2,j}=y_j` ;
* fill rows :math:`i=3,\ldots,N+1` over the column range shown
  :math:`j = 1\ldots 2N-2(i-2)` , with

  .. math::
     :label: eq:fill_rows

     A_{i,j}=A_{i-2,j+2}-H_{i-2}\,A_{i-1,j+2}-h_{i-2}\,A_{i-1,j+1} .

Row by row the first two entries give

.. math::
   :label: eq:hi_hi_coefs

   H_i=\frac{A_{i,1}}{A_{i+1,1}} ,\qquad
   h_i=\frac{A_{i,2}-H_i\,A_{i+1,2}}{A_{i+1,1}} ,
   \qquad i=1,\dots,N .

These :math:`H_i , h_i` coefficients complete the **H–h fraction**
(Equation :eq:`eq:simpler_form`) .  Convert to the J-fraction via Equation :eq:`eq:j_conversion` and finally
to the Cauer S-fraction with the recurrence :eq:`eq:recursive_update` described in
:ref:`J-fraction` .

.. _khatwani_example:

Two-branch calculation
----------------------

For a short example, obtain the Markov parameters by multiplying the
series by :math:`P(u)` and matching individual coefficients. This gives

.. math::

   y_m=\gamma_m-\sum_{j=1}^{m-1}\delta_j y_{m-j},\qquad
   \gamma_m=\delta_m=0\quad(m>N).

In :ref:`the two-branch example <worked_cauer_conversion>`,
:math:`y_1=4/3` and :math:`y_2=2/3-(4/3)y_1=-10/9`.
The next two coefficients complete the first two table rows.

.. math::

   A_{1,:}=(1,0,0,0),\qquad
   A_{2,:}=(4/3,-10/9,28/27,-82/81).

The first ratios give :math:`H_1=3/4` and
:math:`h_1=[0-(3/4)(-10/9)]/(4/3)=5/8`. After cancellation the
next row starts with :math:`A_{3,1}=-(3/4)(28/27)-(5/8)(-10/9)=-1/12`
and :math:`A_{3,2}=-(3/4)(-82/81)-(5/8)(28/27)=1/9`.
Thus :math:`H_2=(4/3)/(-1/12)=-16` and
:math:`h_2=[-10/9-(-16)(1/9)]/(-1/12)=-8`. The
:ref:`J-fraction calculation <J-fraction>` uses these four values to
extract the two RC pairs.

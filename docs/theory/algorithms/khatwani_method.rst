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

Prerequisites
----------------

Start from the rational form (same as Equation :eq:`eq:rational_impedance` earlier)

.. math::
   :label: eq:khatwani_rational

   Z(s)=
   \frac{\alpha_0+\alpha_1s+\dots+\alpha_{N-1}s^{N-1}}
        {\beta_0+\beta_1s+\dots+\beta_{N-1}s^{N-1}+\beta_N s^{N}} .

Markov parameters
-------------------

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

We need :math:`Q(u)=P(u)^{-1}` accurate up to degree :math:`2N` so that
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

Triangular calculation table
----------------------------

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

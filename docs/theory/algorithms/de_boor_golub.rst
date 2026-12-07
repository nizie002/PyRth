.. _nid_boor_golub:

de Boor–Golub Algorithm
=======================

The **de Boor–Golub algorithm** builds the Cauer ladder from the poles
and weights of the Foster impedance. Each step constructs a polynomial
that is orthogonal to the preceding ones when evaluated at the poles.
The resulting three-term recurrence gives the same tridiagonal
coefficients as the :ref:`J-fraction <J-fraction>`. This presentation
follows the Parthasarathy and Feldman formulation for RC networks.
See `Tridiagonal Approaches for Network Identification by Deconvolution
<https://doi.org/10.1109/THERMINIC60375.2023.10325879>`_.

Foster poles and weights
------------------------

Write each Foster branch in partial-fraction form. With :math:`N`
distinct branches, write the pole locations as :math:`x_k` and the
positive weights as :math:`w_k`.

.. math::

   Z(s)=\sum_{k=1}^{N}\frac{w_k}{s-x_k},\qquad
   x_k=-\frac{1}{R_k C_k},\qquad w_k=\frac{1}{C_k}.

Use the weights to define a dot product of two polynomials evaluated
at those poles. For a polynomial :math:`B_j`, call its squared length
:math:`n_j`.

.. math::

   \langle f,g\rangle=\sum_{k=1}^{N} w_k f(x_k)g(x_k),\qquad
   n_j=\langle B_j,B_j\rangle.

A polynomial of degree less than :math:`N` cannot vanish on all
:math:`N` distinct poles unless it is zero, so its squared length is
positive. PyRth combines exactly repeated time constants before
constructing this basis. A single distinct pole gives one RC pair.

Deriving the three-term recurrence
----------------------------------

Start with :math:`B_0(s)=1`. To construct :math:`B_{j+1}`, multiply
:math:`B_j` by :math:`s` and subtract its projections onto the preceding
polynomials. The result is **monic**, meaning that the coefficient of
its highest power is one. Multiplying by :math:`s` is symmetric under
the weighted product, since :math:`\langle sf,g\rangle=\langle f,sg\rangle`.
For :math:`i\le j-2`, the polynomial :math:`sB_i` has degree below
:math:`j`, so :math:`\langle s B_j,B_i\rangle=0`. Only the projections
onto :math:`B_j` and :math:`B_{j-1}` can survive.

The first projection has coefficient :math:`\langle sB_j,B_j\rangle/n_j`.
For the second, :math:`sB_{j-1}` is monic of degree :math:`j`, so its
projection onto :math:`B_j` is exactly :math:`B_j` itself. Therefore
:math:`\langle sB_j,B_{j-1}\rangle=\langle B_j,sB_{j-1}\rangle=n_j`.
The update is

.. math::

   \begin{aligned}
   d_j &=-\frac{\langle sB_j,B_j\rangle}{n_j}, &
   e_j &=\frac{n_j}{n_{j-1}}\quad(j\ge 1),\\
   B_1(s)&=s+d_0, &
   B_{j+1}(s)&=(s+d_j)B_j(s)-e_jB_{j-1}(s)\quad(j\ge 1).
   \end{aligned}

Why these coefficients preserve the impedance
----------------------------------------------

In coordinates indexed by the poles, multiplication by the negative
pole location is the diagonal matrix :math:`\operatorname{diag}(-x_k)`.
The initial source in these coordinates is :math:`q_k=\sqrt{w_k}`.
A normalized polynomial :math:`B_j/\sqrt{n_j}` corresponds to the
vector with entries :math:`\sqrt{w_k}B_j(x_k)/\sqrt{n_j}`. These
vectors form an orthonormal basis, and the first one is
:math:`\mathbf q/\sqrt{n_0}`.

The recurrence expresses multiplication by the negative pole location
in that basis as a tridiagonal matrix :math:`T` with diagonal
:math:`d_0,\ldots,d_{N-1}` and off-diagonal entries
:math:`-\sqrt{e_1},\ldots,-\sqrt{e_{N-1}}`. The same sum of weighted
reciprocals now reads

.. math::

   Z(s)=\mathbf q^\top(sI+\operatorname{diag}(-x_k))^{-1}\mathbf q
       =n_0\,\mathbf e_1^\top(sI+T)^{-1}\mathbf e_1,

where :math:`\mathbf e_1=(1,0,\ldots,0)^\top` selects the first
basis coordinate. Eliminating
later coordinates from this tridiagonal system gives the J-fraction
with :math:`a_1^2=n_0`, :math:`b_{j+1}=-d_j`, and
:math:`a_{j+1}^2=e_j` for :math:`j\ge 1`.

Recovering the Cauer elements
-----------------------------

Divide the conductances entering and leaving node :math:`j+1` by
that node's capacity :math:`C'_{j+1}`. Call the resulting rates
:math:`\mu_j` and :math:`\lambda_j`, respectively. Equation
:eq:`eq:j_cauer_coefficients` gives the relations

.. math::

   \mu_0=0,\qquad \lambda_0=d_0,\qquad
   \mu_j=\frac{e_j}{\lambda_{j-1}},\qquad \lambda_j=d_j-\mu_j.

Indeed, :math:`d_j=\lambda_j+\mu_j` and
:math:`e_j=\lambda_{j-1}\mu_j`: both rates in the product use the
same conductance, divided by the capacities on either side of that
resistor. Recover the elements in order with

.. math::

   C'_1=\frac{1}{n_0},\qquad
   R'_j=\frac{1}{\lambda_{j-1} C'_j},\qquad
   C'_{j+1}=\frac{1}{\mu_j R'_j}\quad(1\le j<N).

PyRth forms the polynomials and evaluates the weighted products in
MPFR arithmetic. After computing :math:`C'_N`, it obtains the last
resistance by subtracting the earlier Cauer resistances from the
Foster total :math:`Z(0)=\sum_k R_k`. This lets the implementation stop
before calculating :math:`d_{N-1}` and :math:`\lambda_{N-1}`.

Two-branch calculation
----------------------

For :ref:`the two-branch example <worked_cauer_conversion>`, the poles
are :math:`-1` and :math:`-1/3` and the weights are :math:`1` and
:math:`1/3`. Thus :math:`n_0=4/3` and
:math:`d_0=[1+(1/3)(1/3)]/(4/3)=5/6`.
The polynomial :math:`B_1(s)=s+5/6` gives the two values
:math:`B_1(-1)=-1/6` and :math:`B_1(-1/3)=1/2`. Hence

.. math::

   n_1=1/36+(1/3)(1/4)=1/9,\qquad
   e_1=(1/9)/(4/3)=1/12,\qquad
   \mu_1=(1/12)/(5/6)=1/10.

The first capacity is :math:`C'_1=3/4` J/K and its resistance is
:math:`R'_1=1/[(5/6)(3/4)]=8/5` K/W. The second capacity is
:math:`C'_2=1/[(1/10)(8/5)]=25/4` J/K. The DC constraint supplies
:math:`R'_2=2-8/5=2/5` K/W.

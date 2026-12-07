.. _nid_lanczos:

Lanczos Method
===============================

The Foster-to-Cauer methods of the previous chapters yield exact Cauer
coefficients but can be slow and prone to round-off once the ladder grows
long. The **Lanczos iteration** builds the equivalent ladder directly
from the Foster elements.

The Foster ladder that comes straight from the time-constant spectrum is a
series connection of parallel RC cells whose cell voltages obey a *first-order differential
equation*. The **Lanczos iteration** turns that differential-equation view into a
numerically efficient recipe for building the equivalent **series** Cauer
ladder, one resistor–capacitor pair at a time.


.. figure:: /_static/foster_network.png
   :alt: Foster network
   :width: 600px
   :align: center

   Foster network with parallel RC cells connected in series.

Why the first Cauer capacity has this value
-------------------------------------------

Consider the instant a 1 W step begins, with every node at the sink
temperature. In a Foster branch, the initial temperature slope per watt
is :math:`R_i/\tau_i=1/C_i`. The branch contributions add. In a Cauer
ladder, heat has just reached the first node. The temperature difference
across the first resistor is still zero, so initially the input power
goes entirely into the first capacity. Its temperature slope per watt
is :math:`1/C'_1`. The two representations must have the same initial
slope, which gives

.. math::

   \frac{1}{C'_1}=\sum_i\frac{1}{C_i}.

In the :ref:`two-branch example <two_branch_step>` the Foster capacities
are 1 and 3 J/K. Thus :math:`C'_1=1/(1+1/3)=0.75` J/K. This is the
same first element that :ref:`worked_cauer_conversion` obtains by division.
In the general iteration below, :math:`\beta_0^2` is that sum of reciprocal
capacities. Subsequent steps rearrange the network equations so that each
new node couples only to its neighbors.

Foster Network as Differential-Equation
-------------------------------------------------

For a Foster network with branch capacitances :math:`C_i` and resistances
:math:`R_i` the node voltages collected in
:math:`\mathbf u(t)=[u_1,\dots,u_N]^{\!\top}` satisfy

.. math::

   \mathbf C\,\dot{\mathbf u}(t)+\mathbf K\,\mathbf u(t)=\mathbf g\,I(t),

where :math:`I(t)` is the input current and 

.. math::
    
   \begin{aligned}
   \mathbf C&=\operatorname{diag}(C_i)\\[1ex]
   \mathbf K&=\operatorname{diag}\!\bigl(1/R_i\bigr)\\[1ex]
   \mathbf g&=\mathbf 1
    \end{aligned}\quad .

This is the *thermal analogue* of the semi-discrete heat equation
(without sources).  
After Laplace transformation we recover the driving-point impedance

.. math::

   Z(s)=\mathbf g^{\!\top}\bigl(s\mathbf C+\mathbf K\bigr)^{-1}\mathbf g,

exactly the quantity that network identification by deconvolution supplies.
Lanczos operates **directly** on the matrix pencil
:math:`(s\mathbf C+\mathbf K)` to recast it into the tridiagonal
continued-fraction form of a Cauer ladder, compare the equations in the section on :ref:`polynomial_long_division`.


Lanczos in a Nutshell
-------------------------
* Project the diagonal pair :math:`(\mathbf C,\mathbf K)` onto a Krylov
  sub-space that is orthogonal with respect to the
  :math:`\mathbf C`-weighted inner product.
* The projection produces recurrence coefficients for a *tridiagonal*
  matrix :math:`\mathbf T`. A separate extraction recurrence maps them to
  the Cauer resistances and capacitances.
* One Lanczos iteration = one extra rung in the ladder.


During the iteration two scalars are produced at every step:

.. math::

   \begin{aligned}
   \alpha_k &= -\,\mathbf u_k^{\!\top}\mathbf K\,\mathbf u_k \\[1ex]
   \beta_k  &= \|\mathbf r_k\|_{\mathbf C} \\[1ex]
            &= \sqrt{\mathbf r_k^{\!\top}\mathbf C\,\mathbf r_k}
   \end{aligned}

where

* :math:`\mathbf u_k` – the *k*-th Lanczos vector (C-orthonormal),
* :math:`\mathbf r_k` – the residual used to build the next vector.

Algorithm
----------------------

.. admonition:: Lanczos Iteration for Foster-to-Cauer Conversion

    **Input:** :math:`\mathbf{C} = \text{diag}(C_1\ldots C_N)`, :math:`\mathbf{K} = \text{diag}(1/R_1\ldots 1/R_N)`

    **Output:** :math:`\{R'_k, C'_k\}` for :math:`k = 1 \ldots \nu` (Cauer ladder)

    #. Solve :math:`\mathbf{C}\,\mathbf{r} = \mathbf{1}_N`  (initial residual :math:`\mathbf{r}_0`)
    #. :math:`\beta_0 = \sqrt{\mathbf{r}^\top \mathbf{C}\,\mathbf{r}}`
    #. :math:`\mathbf{v} = \mathbf{0}`  ("previous" Lanczos vector)
    #. :math:`k = 0`
    #. **while** :math:`\beta_k \neq 0` **do**

        #. :math:`\mathbf{u} = \mathbf{r}/\beta_k`  (new Lanczos vector :math:`\mathbf{u}_k`)
        #. :math:`k = k + 1`
        #. :math:`\alpha_k = -\,\mathbf{u}^\top \mathbf{K}\,\mathbf{u}`
        #. Solve :math:`\mathbf{C}\,\mathbf{r} = -(\mathbf{K} + \alpha_k\mathbf{C})\,\mathbf{u} - \beta_{k-1}\,\mathbf{C}\,\mathbf{v}`
        #. :math:`\beta_k = \sqrt{\mathbf{r}^\top \mathbf{C}\,\mathbf{r}}`
        #. :math:`\mathbf{v} = \mathbf{u}`

    #. **end while**

Mapping to Cauer Elements
-----------------------------
Let :math:`r_k = 1/R'_k` and :math:`c_k = C'_k`.

First pair

.. math::

   C'_1 = \frac{1}{\beta_0^{2}},\qquad
   R'_1 = -\frac{1}{\alpha_1\,C'_1}.

Subsequent pairs  (:math:`k \ge 2`)

.. math::

   C'_k = \frac{r_{k-1}^{2}}{\beta_{k-1}^{2}\,c_{k-1}},\qquad
   R'_k = -\frac{1}{\alpha_k c_k + r_{k-1}}.

PyRth computes this tridiagonal reduction in square-root form. In
capacitance-normalized coordinates the Foster rate matrix is
:math:`D D^\top`, where :math:`D_{ii}=1/\sqrt{R_i C_i}` and the source
entries are :math:`1/\sqrt{C_i}`. PyRth adds distinct poles from slowest
to fastest, using plane rotations to keep the source aligned with the
first node and reduce :math:`D` to a bidiagonal matrix. Its diagonal entries are
:math:`1/\sqrt{C'_i R'_i}` and its subdiagonal entries are
:math:`1/\sqrt{R'_i C'_{i+1}}`. These give the same Cauer coefficients
without subtracting nearly equal conductances. For :math:`N` distinct
poles the reduction takes :math:`O(N^2)` work and :math:`O(N)` storage.

The ladder has one rung per distinct Foster time constant in exact
arithmetic. A large capacitance alone is no reason to stop: its rung can
still carry substantial resistance. If a coupling rounds to zero or a
component or cumulative capacitance exceeds floating-point range, PyRth
may return a shorter ladder when its DC resistance matches the Foster
total within a tolerance for accumulated roundoff.
If the shortened ladder loses resolvable resistance, the conversion raises
a numerical error.

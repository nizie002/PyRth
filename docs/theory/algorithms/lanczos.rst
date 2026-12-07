.. _nid_lanczos:

.. _lanczos-method:

Building a Cauer ladder with Lanczos
====================================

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

.. _foster-network-as-differential-equation:

Writing the heat balance for each Foster branch
-----------------------------------------------

Use the electrical analogy: current :math:`I(t)` stands for heating power,
and the voltage drop :math:`u_i(t)` across a branch stands for its
contribution to the temperature rise. Series branches carry the same
current. The heat balance from the :ref:`first example <two_branch_step>`
therefore gives one equation per branch,
:math:`C_i\,du_i/dt+u_i/R_i=I(t)`. Stack the branch drops in a column
:math:`\mathbf u(t)`. The following single equation lists all those
scalar balances:

.. math::

   \mathbf C\,\dot{\mathbf u}(t)+\mathbf K\,\mathbf u(t)=\mathbf g\,I(t),

where :math:`I(t)` is the input current and 

.. math::
    
   \begin{aligned}
   \mathbf C&=\operatorname{diag}(C_i)\\[1ex]
   \mathbf K&=\operatorname{diag}\!\bigl(1/R_i\bigr)\\[1ex]
   \mathbf g&=\mathbf 1
    \end{aligned}\quad .

Each diagonal entry multiplies its own branch. With zero initial
temperature rise, the Laplace transform replaces :math:`du_i/dt` by
:math:`sU_i(s)`. The terminal drop is the sum of the branch drops.
The column :math:`\mathbf g` applies the same input to every branch and
its transpose :math:`\mathbf g^\top` adds the resulting drops. Dividing
that sum by the applied current gives

.. math::

   Z(s)=\mathbf g^\top(s\mathbf C+\mathbf K)^{-1}\mathbf g.

The two matrices act together in the inverse. Factor out
:math:`\mathbf C^{1/2}` on both sides to put the coefficient of :math:`s`
in identity form. Define

.. math::

   A=\mathbf C^{-1/2}\mathbf K\mathbf C^{-1/2}
     =\operatorname{diag}(1/(R_iC_i)),\qquad
   \mathbf q=\mathbf C^{-1/2}\mathbf g,\qquad
   Z(s)=\mathbf q^\top(sI+A)^{-1}\mathbf q.

The first Lanczos vector in these coordinates is
:math:`\mathbf q/\|\mathbf q\|`. Applying the symmetric matrix
:math:`-A` to each basis vector and subtracting the projections onto
the current and preceding vectors leaves the next residual. All earlier
projections vanish in exact arithmetic. By symmetry, each is the inner
product of the current vector with the matrix applied to an earlier
vector. That result belongs to the preceding basis.
The diagonal coefficients of the representation of :math:`-A` are
:math:`\alpha_k` and the neighboring couplings are :math:`\beta_k`.
Multiplying normalized basis vectors by :math:`\mathbf C^{-1/2}`
recovers the weighted-coordinate iteration below. See the
`2024 Lanczos paper <https://doi.org/10.1109/THERMINIC62015.2024.10732055>`_
for this recurrence.


.. _lanczos-in-a-nutshell:

How each new direction gives two Lanczos coefficients
-----------------------------------------------------
* Project the diagonal pair :math:`(\mathbf C,\mathbf K)` onto a Krylov
  subspace using basis vectors that are mutually orthogonal under the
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

* :math:`\mathbf u_k` is a basis vector used to change coordinates.
  Its subscript labels an iteration. The earlier :math:`\mathbf u(t)`
  contains the physical branch drops at time :math:`t`.
* :math:`\mathbf r_k` – the residual used to build the next vector.

.. _algorithm:

Computing the next direction in the classical recurrence
--------------------------------------------------------

.. admonition:: Lanczos Iteration for Foster-to-Cauer Conversion

    **Input:** :math:`\mathbf{C} = \text{diag}(C_1\ldots C_N)`, :math:`\mathbf{K} = \text{diag}(1/R_1\ldots 1/R_N)`

    **Output:** :math:`\{R'_k, C'_k\}` for :math:`k = 1 \ldots \nu` (Cauer ladder)

    #. Solve :math:`\mathbf{C}\,\mathbf{r} = \mathbf{1}_N`  (initial residual :math:`\mathbf{r}_0`)
    #. :math:`\beta_0 = \sqrt{\mathbf{r}^\top \mathbf{C}\,\mathbf{r}}`
    #. :math:`\mathbf{v} = \mathbf{0}`  ("previous" Lanczos vector)
    #. :math:`k = 0`
    #. **while** :math:`\beta_k \neq 0` **do**

        #. :math:`\mathbf{u} = \mathbf{r}/\beta_k`  (new Lanczos vector :math:`\mathbf{u}_{k+1}`)
        #. :math:`k = k + 1`
        #. :math:`\alpha_k = -\,\mathbf{u}^\top \mathbf{K}\,\mathbf{u}`
        #. Solve :math:`\mathbf{C}\,\mathbf{r} = -(\mathbf{K} + \alpha_k\mathbf{C})\,\mathbf{u} - \beta_{k-1}\,\mathbf{C}\,\mathbf{v}`
        #. :math:`\beta_k = \sqrt{\mathbf{r}^\top \mathbf{C}\,\mathbf{r}}`
        #. :math:`\mathbf{v} = \mathbf{u}`

    #. **end while**

.. _mapping-to-cauer-elements:

How the coefficients give ladder resistances and capacitances
-------------------------------------------------------------
Let :math:`r_k = 1/R'_k` and :math:`c_k = C'_k`.

First pair

.. math::

   C'_1 = \frac{1}{\beta_0^{2}},\qquad
   R'_1 = -\frac{1}{\alpha_1\,C'_1}.

For the two branches with capacities 1 and 3 J/K and resistances
1 K/W each, solving :math:`\mathbf C\mathbf r=\mathbf 1` gives
:math:`\mathbf r=(1,1/3)^\top`. Its squared weighted length is
:math:`\beta_0^2=1^2+3(1/3)^2=4/3`. Divide by :math:`\beta_0` to get
:math:`\mathbf u_1=(\sqrt{3}/2,\sqrt{3}/6)^\top`. The conductances
are both one in these units, so :math:`\alpha_1=-(3/4+3/36)=-5/6`.
The formulas above now give :math:`C'_1=3/4` J/K and
:math:`R'_1=-1/[(-5/6)(3/4)]=1.6` K/W, the same first pair as
:ref:`long division <worked_cauer_conversion>`.

Subsequent pairs (:math:`k \ge 2`)

.. math::

   C'_k = \frac{r_{k-1}^{2}}{\beta_{k-1}^{2}\,c_{k-1}},\qquad
   R'_k = -\frac{1}{\alpha_k c_k + r_{k-1}}.

In the two-branch example the residual after the first step is
:math:`\mathbf r_1=(-\sqrt{3}/12,\sqrt{3}/12)^\top`, so
:math:`\beta_1^2=1/12`. Normalizing gives
:math:`\mathbf u_2=(-1/2,1/2)^\top` and :math:`\alpha_2=-1/2`.
The second capacity is :math:`(5/8)^2/[(1/12)(3/4)]=25/4` J/K.
The final conductance is :math:`-(-1/2)(25/4)-5/8=5/2` W/K,
so the final resistance is :math:`2/5` K/W. These recurrences are
:ref:`the J-fraction identities <J-fraction>` with
:math:`a_1^2=\beta_0^2`, :math:`b_k=\alpha_k`, and
:math:`a_{k+1}^2=\beta_k^2`.

.. _lanczos_reorthogonalization:

What does reorthogonalization correct?
--------------------------------------

In the classical recurrence, each new basis vector should point in a
direction the previous vectors do not cover. Here two directions are
orthogonal when their capacitance-weighted dot product is zero:

.. math::

   \langle u,v\rangle_C=u^\top C v=\sum_i C_i u_i v_i.

Take the two vectors from the worked ladder above. Their overlap is
:math:`(\sqrt{3}/2)(-1/2)+3(\sqrt{3}/6)(1/2)=0`. Suppose a computed
second vector contains a little of the first,
:math:`w=u_2+0.01u_1`. The 0.01 is deliberately large enough to see.
Since :math:`\langle u_1,u_1\rangle_C=1`, its overlap with the first
vector is exactly 0.01. Subtract that much of the first vector and the
unwanted component disappears:

.. math::

   w-\langle u_1,w\rangle_C\,u_1=(u_2+0.01u_1)-0.01u_1=u_2.

Why repeat this subtraction in a longer calculation? Roundoff can leave
a component along an older vector that the three-term recurrence no
longer visits. Dividing a small residual by its length can magnify that
component. In **full reorthogonalization**, keep all previous basis
vectors. For each one, subtract its weighted overlap with the current
residual. At the end of the sweep compute :math:`\beta_k` as the
weighted length of the corrected residual. If that length is positive,
divide by it to get the next unit vector. Revisiting an old
direction can otherwise make an already resolved rate appear again.
A full sweep requires access to the saved vectors. For the numerical
analysis, see Horst Simon's `analysis of Lanczos reorthogonalization
<https://doi.org/10.1016/0024-3795(84)90025-9>`_.

What does PyRth do when you select ``struc_method="lanczos"``? It
rotates a square-root factor as each Foster pole is added. Only the
entries on two adjacent diagonals need to be kept. The following
derivation shows why these rotations preserve the terminal impedance.
The production converter has no explicit basis to reorthogonalize and no
reorthogonalization setting.

Why the square-root backend gives the same ladder
-------------------------------------------------

PyRth reduces a factor of the Foster rate matrix instead of forming
that matrix explicitly. Write :math:`A=DD^\top`, with
:math:`D_{ii}=1/\sqrt{R_i C_i}`. The implementation adds distinct poles
from slowest to fastest. Plane rotations combine the old and new source
directions and reduce the resulting chain of couplings. In matrix terms
this gives a bidiagonal factor :math:`L=Q^\top D P`, where :math:`Q`
and :math:`P` are orthogonal and :math:`Q^\top\mathbf q=\|\mathbf q\|\mathbf e_1`.
The right rotations cancel out in the product.

.. math::

   LL^\top=Q^\top D P P^\top D^\top Q=Q^\top A Q,\qquad
   Z(s)=\|\mathbf q\|^2\mathbf e_1^\top(sI+LL^\top)^{-1}\mathbf e_1.

This explains why the process preserves the impedance, including the
source at the input node. The magnitudes of the diagonal and
subdiagonal entries of :math:`L` are

.. math::

   d_i=\sqrt{\frac{g_i}{C'_i}},\qquad
   \ell_i=\sqrt{\frac{g_i}{C'_{i+1}}},\qquad g_i=1/R'_i.

To verify the factor, the diagonal of :math:`LL^\top` is
:math:`d_i^2+\ell_{i-1}^2=(g_i+g_{i-1})/C'_i`, with
:math:`\ell_0=0`. Each off-diagonal magnitude is
:math:`d_i\ell_i=g_i/\sqrt{C'_i C'_{i+1}}`. These are the diagonal
and coupling magnitudes of the tridiagonal Cauer system. The signs of
neighboring couplings can be reversed by changing the signs of alternate
basis vectors, which fixes the input and preserves its impedance.

The implementation reads the components directly from the factors. From
:math:`C'_1=1/\|\mathbf q\|^2`, it gets
:math:`R'_i=1/(C'_i d_i^2)` and then
:math:`C'_{i+1}=1/(R'_i\ell_i^2)`. This extraction uses only positive
factors and avoids subtracting nearly equal conductances. For :math:`N`
distinct poles the reduction takes :math:`O(N^2)` work and :math:`O(N)`
storage.

For the two-branch example, put the slow pole first. This gives
:math:`D=\operatorname{diag}(1/\sqrt{3},1)` and
:math:`\mathbf q=(1/\sqrt{3},1)^\top`. Align the first column of
:math:`Q` with :math:`\mathbf q/\|\mathbf q\|=(1/2,\sqrt{3}/2)^\top`.
The two rows after the source rotation are

.. math::

   Q^\top D=\begin{pmatrix}1/(2\sqrt{3}) & \sqrt{3}/2 \\ -1/2 & 1/2\end{pmatrix}.

A column rotation makes the first row :math:`(d_1,0)` with
:math:`d_1^2=1/12+3/4=5/6`. The first entry of the second row is
its dot product with the normalized old first row, so
:math:`\ell_1^2=[1/(2\sqrt{3})]^2/d_1^2=1/10`. The second row's
squared norm remains :math:`1/2` under the rotation, giving
:math:`d_2^2=1/2-1/10=2/5`. Reading the RC pairs from these factors
gives the same ladder as the weighted recurrence.

The ladder has one rung per distinct Foster time constant in exact
arithmetic. A rung with large capacitance can still carry substantial
resistance. If a coupling rounds to zero or a
component or cumulative capacitance exceeds floating-point range, PyRth
may return a shorter ladder when its DC resistance matches the Foster
total within a tolerance for accumulated roundoff.
If the shortened ladder loses resolvable resistance, the conversion raises
a numerical error.

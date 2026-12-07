
.. _structure_functions:

Structure Functions
==========================

A cumulative structure function plots two running totals from a Cauer
ladder. Starting at the heated end, walk one rung towards the sink. Add
that rung's resistance to the horizontal coordinate and its heat capacity
to the vertical coordinate. Both quantities come from the fitted network.

For the :ref:`worked two-rung ladder <worked_cauer_conversion>` the first
point is (1.6 K/W, 0.75 J/K). Adding the next rung gives
:math:`1.6+0.4=2` K/W and :math:`0.75+6.25=7` J/K. These are the
coordinates in ``int_cau_res`` and ``int_cau_cap``. The *differential*
structure function asks how much capacity was added per unit of added
resistance. Between these two points its value is
:math:`(7-0.75)/(2-1.6)=15.625` (J/K)/(K/W). This is the slope of that
segment. A peak therefore means the equivalent model adds considerable
capacity over a small resistance interval. Assigning it to a particular
material requires other evidence.

**Which rung is plotted?** For :math:`N` fitted rungs the stored
cumulative arrays begin after the first rung. Differencing successive
stored points therefore gives :math:`N-1` slopes. The example's single
differential point is plotted at the left endpoint, 1.6 K/W. A one-rung
ladder gives an empty differential curve. When two consecutive cumulative
resistances are numerically equal, PyRth stores zero in that slope entry
to avoid division by zero. Its value then carries no slope information.

The *local resistance* and *local gradient* plots use cumulative
**capacitance** on the horizontal axis. At each rung the local resistance
is its individual :math:`R_i` and the local gradient is :math:`R_i/C_i`.
At the second rung above, both points have horizontal coordinate 7 J/K.
Their vertical values are 0.4 K/W and :math:`0.4/6.25=0.064`
(K/W)/(J/K), respectively. The gradient here is the reciprocal of the
differential slope 15.625 for that same segment.

In a distributed model the rungs become arbitrarily short. Running sums
become integrals and the ratio of successive increments becomes a
derivative. The derivation below connects those operations to the resistance
and capacitance densities along a one-dimensional heat path.

.. contents::
   :local:
   :depth: 1


Transmission-Line Basics
------------------------
A transmission line is a *distributed two-port*: its series impedance density
:math:`z(x)` and shunt admittance density :math:`y(x)` are smeared
continuously along the spatial coordinate :math:`x`.

.. figure:: /_static/transmission_line.png
   :width: 35 %
   :align: center

   Infinitesimal element of a general transmission line.

For an electrical wire

.. math::

   z(x)=r+l\,s,
   \qquad
   y(x)=g+c\,s,

with :math:`s` the complex Laplace variable. For a section with spatially
uniform coefficients, the telegrapher equation

.. math::

   \frac{\mathrm{d}^2 V}{\mathrm{d}x^2}-z\,y\,V=0

has the general solution

.. math::

   V(x)=V_1e^{-\gamma x}+V_2e^{\gamma x},
   \qquad
   \gamma=\sqrt{zy}=\alpha+\mathrm{i}\beta.

Here :math:`\alpha` describes attenuation, :math:`\beta` the phase shift,
and

.. math::

   Z_0=\sqrt{\frac{z}{y}}

is the *characteristic impedance*.  
Driving a load :math:`Z_L` through a length :math:`\Delta x` gives

.. math::

   Z_\text{in}=
   Z_0\;
   \frac{Z_L\cosh(\gamma\Delta x)+Z_0\sinh(\gamma\Delta x)}
        {Z_0\cosh(\gamma\Delta x)+Z_L\sinh(\gamma\Delta x)}.


Uniform RC Line
---------------
For purely diffusive heat flow the electrical analogue keeps *resistance*
in series and *capacitance* in shunt:

.. math::

   z=r,\qquad y=s\,c
   \;\;\Longrightarrow\;\;
   \gamma=\sqrt{s\,r\,c},
   \quad
   Z_0=\sqrt{\frac{r}{s\,c}}.

Here :math:`x` is distance in metres, :math:`V` is temperature rise in K
and :math:`I` is heat flow in W towards the sink. A slice of length
:math:`dx` has thermal resistance :math:`r\,dx` in K/W and heat capacity
:math:`c\,dx` in J/K. Heat flow :math:`I` produces a temperature drop
:math:`I\,r\,dx` across the slice. The difference between incoming and
outgoing heat flow warms the slice. Both changes therefore have a minus
sign when written in the direction of heat flow:

.. math::

   \mathrm{d}V=-\,r\,I\,\mathrm{d}x,
   \qquad
   \mathrm{d}I=-\,c\,\frac{\partial V}{\partial t}\,\mathrm{d}x,

Divide each relation by :math:`dx`. Differentiate the first one again
in space. For constant :math:`r`, this gives
:math:`\partial^2 V/\partial x^2=-r\,\partial I/\partial x`. Substituting
the second relation gives :math:`\partial^2 V/\partial x^2
=rc\,\partial V/\partial t`. Rearranging yields the *heat equation*

.. math::

   \frac{\partial V}{\partial t}=
   \frac{1}{r\,c}\,
   \frac{\partial^2 V}{\partial x^2}.

For an infinite line, injecting a total charge :math:`Q` at :math:`x=0` gives

.. math::

   V(x,t)=\frac{Q/c}{
           2\,\sqrt{\pi t/(r\,c)}
          }\,
          \exp\!\Bigl[-x^2/(4t/(r\,c))\Bigr],

identical in shape to a thermal **Green’s function**.


.. _non-uniform-rc-line-structure-function:

Reading a change in the heat path from the structure function
-------------------------------------------------------------
Real devices do *not* possess constant material properties; both resistance
density :math:`r(x)` and capacitance density :math:`c(x)` vary along the
heat path.  Define the *cumulative* quantities

.. math::

   R_\Sigma(x)=\int_0^x r(\xi)\,\mathrm{d}\xi,
   \qquad
   C_\Sigma(x)=\int_0^x c(\xi)\,\mathrm{d}\xi.

These are exactly the axes of the **cumulative structure function**
obtained from the Cauer ladder in network identification by deconvolution.

Differential and cumulative forms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
* **Differential structure function**

  .. math::

     \sigma\!\bigl(R_\Sigma(x)\bigr)=
     \frac{c(x)}{r(x)}.

  Over a short distance :math:`dx`, capacity increases by :math:`c(x)\,dx`
  and resistance by :math:`r(x)\,dx`. Dividing the two increments gives the
  slope :math:`dC_\Sigma/dR_\Sigma=c/r` for a path with positive resistance
  density.

* **Cumulative structure function**  
  Also called the *Protonotarios–Wing* function,

  .. math::

     C_\Sigma(R_\Sigma)=
     \int_{0}^{R_\Sigma}\sigma(R'_\Sigma)\,\mathrm{d}R'_\Sigma
     \;=\;
     \int_{0}^{x(R_\Sigma)} c(x)\,\mathrm{d}x.

Voltage (temperature) evolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With spatially varying densities the local balance becomes

.. math::

   \frac{\partial V}{\partial t}=
   \frac{1}{c(x)}
   \frac{\partial}{\partial x}
   \Bigl[\frac{1}{r(x)}\,
         \frac{\partial V}{\partial x}\Bigr].

Follow the *same* temperature field, using accumulated resistance instead
of distance to locate each point on the line. Since :math:`dR_\Sigma/dx=r`,
the chain rule gives :math:`\partial V/\partial x
=r\,\partial V/\partial R_\Sigma`. Inside the square brackets the factor
:math:`r` cancels. The outer spatial derivative introduces one more factor
of :math:`r`, so the prefactor is :math:`r/c=1/\sigma`. Thus

.. math::

   \frac{\partial V}{\partial t}=
   \frac{1}{\sigma(R_\Sigma)}
   \frac{\partial^2 V}{\partial R_\Sigma^2}.

A closed-form solution is known only for special profiles
(:math:`\sigma=\text{const.}` recovers the uniform line),
but the equation underlies **structure-function analysis**:
the reconstructed pair :math:`(R_\Sigma,C_\Sigma)` describes an
equivalent one-dimensional path in resistance coordinates. To assign a
distance in millimeters to a point on that curve, one would also need
the map :math:`R_\Sigma(x)`.

Relation to NID workflow
^^^^^^^^^^^^^^^^^^^^^^^^
1. NID converts the step response to a **Foster ladder** (time-constant
   spectrum).
2. Foster → Cauer transformation produces a *series* RC ladder whose
   running sums reproduce :math:`R_\Sigma` and :math:`C_\Sigma`.
3. Plotting :math:`C_\Sigma(R_\Sigma)` yields the **cumulative structure
   function**; its slope is the differential structure function
   :math:`\sigma`.

PyRth as a Foster-to-Cauer Reference
--------------------------------------
PyRth serves as an open-source reference implementation of the
Foster-to-Cauer transformation used in thermal transient analysis. The
high-precision conversion routines live in
``PyRth/transient_mpfr_utils.py``, and the transformation is invoked as
part of the structure-function pipeline in
``PyRth/transient_core.py`` and ``PyRth/transient_engine.py``. This makes
PyRth a practical source for validating Foster-to-Cauer conversions and
their downstream structure functions in research or tooling workflows.

See the :ref:`foster_to_cauer_benchmark` for measured runtimes, MPFR
precision settings, and differential structure functions for the
MOSFET and LED fixtures.

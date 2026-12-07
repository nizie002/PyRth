.. _nid_overview:

Overview of Network Identification by Deconvolution
====================================================================

.. _nid_introduction:

Introduction
-----------------------------------------------
When a device suddenly receives **constant extra heating or cooling power** (a *power step*), its
temperature does **not** jump immediately.  
Instead it follows a characteristic curve that reveals the device’s thermal
properties.  *Network identification by deconvolution* (NID) reconstructs those
properties from the measured curve and expresses them as an **equivalent
electric RC network** (thermal resistance ↔ electrical resistance, thermal
capacity ↔ electrical capacitance).

The main ideas are sketched below.

.. _nid_step_and_impulse:

Step- and impulse-response
-----------------------------------------------
* **Step response**  
  The *thermal impedance*

  .. math::

     Z_\mathrm{th}(t) = \frac{T(t) - T_0}{P}

  is the temperature rise (relative to the starting temperature :math:`T_0`)
  divided by the change :math:`P` in applied power. For a cooling step the
  power change and temperature change are both negative. We use a linear, time-invariant thermal model:
  the response scales with applied power and a step under the same boundary
  conditions gives the same rise however late it starts.

* **Impulse response in seconds**

  Call the slope of the step :math:`h_t(t)=dZ_\mathrm{th}/dt`. Its units are
  K/(W s). To see how it predicts temperature, imagine a short pulse of
  power :math:`P` lasting :math:`\Delta t`. A pulse is a step up followed
  by an equal step down. At a later time their combined temperature rise is
  :math:`P[Z_\mathrm{th}(t)-Z_\mathrm{th}(t-\Delta t)]`, approximately
  :math:`P\,\Delta t\,h_t(t)`. Add the effects of successive short pulses
  in a linear system initially at equilibrium. In the limit this gives

  .. math::

     T(t)-T_0 = \int_0^t P(t')\,h_t(t-t')\,dt'.

  Here :math:`t'` is when power was applied and :math:`t-t'` is how long
  that pulse has been spreading heat. Watts times K/(W s) times seconds
  gives a temperature rise in K.

* **Transfer function**

  :math:`Z(s)` expresses the same system in the Laplace domain. The variable
  :math:`s` has units of inverse seconds. For one branch, the step
  :math:`R(1-e^{-t/\tau})` has slope :math:`h_t(t)=(R/\tau)e^{-t/\tau}`.
  Its Laplace transform weights this slope by :math:`e^{-st}` and adds it
  over time:

  .. math::

     Z(s)=\int_0^\infty e^{-st}h_t(t)\,dt
         =\frac{R/\tau}{s+1/\tau}=\frac{R}{1+s\tau}.

  The network conversion pages work with this :math:`Z(s)`. The measured
  step :math:`Z_\mathrm{th}(t)` is the curve called :math:`Z(t)` in the
  :ref:`two-branch example <two_branch_step>`.

.. _nid_logarithmic_time:

Logarithmic time axis
-----------------------------------------------
Thermal transients span microseconds to hours. Choose a reference time
:math:`t_0=1\,\mathrm{s}`. We use two coordinates on a natural-log axis:

.. math::

   z=\ln(t/t_0), \qquad \zeta=\ln(\tau/t_0).

:math:`z` tells us **when we took a reading**. :math:`\zeta` tells us
**which branch we are considering**. Taking the exponential converts each
back to seconds: :math:`t=t_0e^z` and :math:`\tau=t_0e^\zeta`. The measured
level is the same on either axis: :math:`a(z)=Z_\mathrm{th}(t_0e^z)`.
Its slope changes because :math:`dt/dz=t`. By the chain rule,

.. math::

   g(z)=\frac{da}{dz}=\frac{dZ_\mathrm{th}}{dt}\frac{dt}{dz}=t\,h_t(t).

:math:`g` is measured in K/W per unit of natural-log time. The
:ref:`step estimators <step_estimators>` write the same quantity as
:math:`g(x)` with :math:`x=z`. The Bayesian and Fourier pages use the
traditional :math:`h(z)` for this log-time slope. To predict temperature
from power, use the slope per second :math:`h_t(t)=g(z)/t`.

.. _nid_time_constant_spectrum:

Time-constant spectrum
-----------------------------------------------
Take the 1 K/W branch with :math:`\tau=3` s. At :math:`t=3` s its
slope per second is :math:`e^{-1}/3` K/(W s) and its log-time slope is
:math:`e^{-1}` K/W. At twice that elapsed time its log-time slope is
:math:`2e^{-2}` K/W. In general the shape depends only on the ratio
:math:`t/\tau=e^{z-\zeta}`. Write :math:`u=z-\zeta`. For any one branch,

.. math::

   g_\mathrm{branch}(z)
   =R\,\frac{t}{\tau}\exp(-t/\tau)
   =R\,e^u\exp(-e^u)=R\,w_z(u).

Each branch contributes a copy of this **kernel** :math:`w_z`. Changing
the time constant shifts the copy along the log axis. Doubling the
resistance doubles its height. Adding the copies gives the observed slope.

.. figure:: /_static/foster_network.png
   :alt: Foster network
   :width: 600px
   :align: center

   Foster network with parallel RC branches connected in series.

The **spectrum** records how much resistance belongs at each log time
constant. For distinct branches, a Dirac peak :math:`\delta` places the
whole resistance :math:`R_i` at :math:`\zeta_i=\ln(\tau_i/t_0)`. Its
*area* is the branch resistance. Write this as
:math:`R(\zeta)=\sum_i R_i\delta(\zeta-\zeta_i)`. Integrating a function
against this spectrum simply evaluates the function at each branch and
adds the results with weights :math:`R_i`:

.. math::

   a(z)&=\int R(\zeta)\bigl(1-\exp[-e^{z-\zeta}]\bigr)\,d\zeta,\\
   g(z)&=\int R(\zeta)w_z(z-\zeta)\,d\zeta
        =\sum_i R_i w_z(z-\zeta_i).

Both integrals run over all log time constants. The shifted sum in the
second line is called a **convolution**. Working backwards from the
measured slope to estimate the resistances is **deconvolution**. Nearby
time constants produce overlapping copies of the kernel.

.. _nid_spectrum_to_rc:

From spectrum to RC network
-----------------------------------------------
1. **Find the resistance in each bin.** If the estimate is a smooth
   density, its integral over the bin gives the resistance. Approximating
   the density in bin :math:`i` by a constant :math:`r_i` gives
   :math:`R_i \approx r_i\,\Delta\zeta_i`. For example, 5 K/W per unit of
   log time constant across a bin of width 0.2 gives 1 K/W. A fitted
   branch that already carries 1 K/W supplies that resistance directly.

2. **Form a Foster branch.** Use the bin center for the time constant
   :math:`\tau_i=t_0 e^{\zeta_i}`. Each bin with positive resistance gives
   one parallel RC branch with :math:`C_i=\tau_i/R_i`.

3. **Cauer network**  
   Transform the Foster ladder to a Cauer (series) ladder iteratively
   (see standard Foster-↔-Cauer formulas).  
   The cumulative heat capacitance versus cumulative thermal resistance
   obtained from the Cauer ladder is the *structure function*.

.. figure:: /_static/cauer_network.png
    :alt: Cauer network
    :width: 600px
    :align: center

    Cauer network with series resistances and shunt capacitances.

.. _nid_alternative_route:

Inverse route starting from :math:`Z(s)`
-----------------------------------------------
Suppose the starting point is a known network impedance. For one branch,
:math:`Z(s)=R/(1+s\tau)` has a pole where :math:`s=-1/\tau`. We would
like to sweep a range of rates and see a peak at that location. Directly
on the real axis the imaginary part is zero away from a pole and the
value at a pole is undefined.

Instead evaluate just **below** that axis. For a small positive angle
:math:`\delta` in radians and :math:`q=e^{-\zeta}/t_0`, set

.. math::

   s_\delta=-q(\cos\delta+\mathrm{i}\sin\delta),\qquad
   R_\delta(\zeta)=\frac{1}{\pi}\operatorname{Im} Z(s_\delta).

Here :math:`\mathrm{i}^2=-1` and :math:`\operatorname{Im}` picks out
the imaginary part. At the branch's own rate :math:`q=1/\tau` the
denominator is :math:`1-\cos\delta-\mathrm{i}\sin\delta`. Its reciprocal
has a positive imaginary part, giving a peak. A smaller angle makes this
peak taller and narrower. As :math:`\delta` tends to zero, its *area*
over any fixed log-time-constant interval containing the pole in its
interior tends to :math:`R`. This is the sense in which the spectrum of
an ideal branch is a Dirac peak. For a finite angle the sweep gives a
broadened spectrum.

.. _nid_structure_functions:

Thermal Structure Functions
--------------------------------------
The structure function is a **strictly one-dimensional** representation.
Whenever lateral or parasitic heat flows grow significant, assigning its
resistances and capacitances to real device layers becomes ambiguous.  
Typical causes are:

* asymmetric cooling conditions,
* strong neighbouring heat sources,
* inadequate insulation,
* three-dimensional spreading (cylindrical, conical, spherical).

Even then the *spectrum*, *impulse response* and *thermal impedance* remain
well defined, because the Foster elements are **mathematical** and need not
match physical layers.

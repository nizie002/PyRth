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

.. _nid_input_calibration:

From a measurement to thermal impedance
-----------------------------------------------
The normalization by power assumes a known, abrupt change in heat delivered
at the source, with the device initially at equilibrium under the starting
power. The cooling and heating responses have the same normalized shape if
the operating range is approximately linear and the thermal boundary
conditions stay fixed during the test. For a cooling test, use the
difference between the heating power and the power that remains after
the switch. The sensing current can contribute to the remaining power.
Times are positive seconds elapsed since the switch.

For ``input_mode="temp"`` and ``"volt"``, ``data`` contains time and a
reading. Voltage input first converts the reading to temperature. Given
``calib`` rows ``[temperature, voltage]``, PyRth fits a polynomial
:math:`T(V)` of degree ``kfac_fit_deg``. For example, 1.00 V at 20 degrees C
and 0.90 V at 70 degrees C give :math:`T(V)=20+500(1.00-V)` in degrees C
for a linear calibration. A reading of 0.94 V gives 50 degrees C. The
calibration should cover the measurement range and use the same electrical
sensing conditions. Legacy ``"t3ster"`` input converts digitizer counts to
volts using the instrument scaling, then inverts the companion calibration's
:math:`V(T)` fit and reads the power step from the power file. With
digitizer count :math:`d`, volts per count :math:`V_\mathrm{LSB}` and
the reference voltage :math:`V_\mathrm{ref}`, the conversion is
:math:`V=V_\mathrm{ref}+(d-4095/2)V_\mathrm{LSB}`. For a linear
calibration :math:`V=a+bT`, the result is :math:`T=(V-a)/b`.
For a quadratic, PyRth tabulates :math:`V(T)` and looks up the
temperature by interpolation in voltage. This assumes a decreasing
calibration over the lookup range. The legacy reader takes the first
``Power`` or ``POWERSTEP`` entry in the supplied power file. Use the
power file that corresponds to the measured channel.

Let :math:`T_\mathrm{ref}` be the temperature just before the switch.
PyRth forms the effective heat step magnitude

.. math::

   P_\mathrm{heat}=\bigl(|\texttt{power\_step}|-\texttt{optical\_power}\bigr)
                     \texttt{power\_scale\_factor}.

Use a positive :math:`P_\mathrm{heat}`. The optical term accounts for
power leaving as light, and the scale factor can give the effective step
per component in a series measurement. PyRth divides
:math:`T_\mathrm{ref}-T(t)` by :math:`P_\mathrm{heat}` for cooling, and
:math:`T(t)-T_\mathrm{ref}` for ``is_heating=True``. A device cooling
from 50 to 46 degrees C after removal of 2 W gives 2 K/W at that sample.
Entering 4 W for that same trace instead gives 1 K/W. A power error
scales the entire impedance curve and therefore the inferred thermal
resistance. An error in the starting temperature shifts the curve: if
the cooling reference were 0.2 K too high for the 2 W step, every level
would be 0.1 K/W too high.

When switching artifacts hide the early part of a temperature trace,
``extrapolate=True`` fits :math:`T(t)=T_\mathrm{ref}+b\sqrt{t}` over the
interval selected by ``lower_fit_limit`` and ``upper_fit_limit``. The
intercept estimates the starting temperature. PyRth replaces the readings
before the first sample in the fit interval with a log-spaced extrapolation
of that line, starting four decades before the first raw time. It keeps
the raw readings from the start of the fit interval onward. The chosen
window must follow the electrical switching artifact and still exhibit the early
:ref:`square-root behavior of the RC line <theoretical_rc_line>`. For
temperature or voltage arrays with extrapolation disabled,
``temp_0_avg_range`` selects the raw samples to average for
:math:`T_\mathrm{ref}`. A nonzero
``data_cut_lower`` in this path takes the preceding sample as time zero.

With ``input_mode="impedance"``, the two columns already hold the original
elapsed times and the calibrated K/W values. If early samples were removed,
keep both columns as measured so the model's time zero still refers to the
original power step.

.. _nid_early_normalization:

Matching an early impedance between evaluations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``normalize_impedance_to_previous=True`` lets standard evaluations on
the same ``Evaluation`` share an early impedance reference. The first
enabled standard run stores the reference from its ingested impedance
curve. Later enabled runs calculate the same statistic on their current
curve before fitting and multiply each level by the ratio

.. math::

   Z_\mathrm{scaled}(t)=Z_\mathrm{current}(t)
                         \frac{Z_\mathrm{ref}}{Z_\mathrm{early,current}}.

If the stored value is 0.50 K/W and the current value is 0.40 K/W,
this multiplies every level by 1.25. For the default
``early_zth_time=0.0001``, PyRth interpolates at 100 microseconds
on the log-time axis. A pair of times gives the arithmetic mean of the
samples inside that inclusive interval. Choose a positive time within
each recorded span or an interval containing samples, and use the same
reference definition across runs. A zero current reference cannot serve
as a scale.

Standard bootstrap evaluations use the same reference on their replicas
when normalization is enabled. In a measured bootstrap, the base
standard run can establish the reference. In a theoretical bootstrap
with no stored reference, the first standard replica establishes it.
Use this scaling when the traces should agree at the reference time.
It can also scale away real differences in early thermal response.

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

.. _nid_power_prediction:

Predicting temperature from power
-----------------------------------------------
A completed identification supplies :math:`g(\ln(t/t_0))`. For a known
power history, divide by the elapsed time in seconds to obtain
:math:`h_t(t)=g(\ln(t/t_0))/t`. Then convolve with power on the **linear**
time axis using the causal integral in :ref:`nid_step_and_impulse`.
The division converts the logarithmic slope to K/(W s) and the convolution
sums contributions over equal intervals in seconds.

``Evaluation.temperature_prediction_module`` takes ``power_data`` rows
``[time, power]`` in seconds and watts. It interpolates power and
:math:`h_t` onto a uniform grid controlled by ``lin_sampling_period``. The
FFT evaluates the discrete convolution. If :math:`P_j` and :math:`h_k`
are uniform samples of power and impulse response, the predicted change
is approximately

.. math::

   \Delta T_i\approx \Delta t\sum_j P_j h_{i-j}.

PyRth uses the actual grid spacing :math:`\Delta t`, in seconds. Power is
zero before the first input sample and holds its final value after the last
sample. Include a final zero-power sample if the excitation turns off. The
impulse response is zero outside the supplied model window. Use a fine
linear grid and a response window that covers the relevant delays,
especially when the impulse is concentrated near the first sample.

For the 1 K/W branch with :math:`\tau=3` s, applying a 2 W step gives
:math:`2\int_0^3 e^{-u/3}/3\,du=2(1-e^{-1})\approx 1.264` K of rise at
3 s. This recovers the original step multiplied by the applied power.
``predicted_temperature`` stores the change in K. Add the starting
temperature to obtain the absolute temperature. A completed ``model`` can
be reused for multiple power profiles. The prediction uses the fitted or
theoretical response when present. ``evaluation_type="standard"`` selects
the original identification response on a completed fit.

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

.. _inverse-route-starting-from-z-s:

Recovering the time-constant spectrum from a known impedance
------------------------------------------------------------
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
has a positive imaginary part, giving a peak. To see why the factor :math:`1/\pi` gives the right resistance,
measure distance from the center by :math:`u=\zeta-\ln(\tau/t_0)`.
Then :math:`a=q\tau=e^{-u}`. Multiply the numerator and denominator of
:math:`R/(1-a\cos\delta-\mathrm{i}a\sin\delta)` by the complex
conjugate of the denominator. The imaginary part becomes

.. math::

   \operatorname{Im} Z(s_\delta)=
     \frac{R a\sin\delta}{(1-a)^2+2a(1-\cos\delta)}.

Near the pole :math:`a\approx1-u`, and for small angles
:math:`\sin\delta\approx\delta` and :math:`1-\cos\delta\approx\delta^2/2`.
The peak therefore has the local shape :math:`R\delta/(u^2+\delta^2)`.
Halving the angle roughly doubles its height and halves its width.
To find its limiting area inside an interval spanning the pole, put
:math:`v=u/\delta` so :math:`du=\delta\,dv`. As the angle shrinks the
scaled interval extends to both infinities. Its area approaches

.. math::

   R\int_{-\infty}^{\infty}\frac{dv}{1+v^2}
   =R[\arctan v]_{-\infty}^{\infty}=\pi R.

Dividing by :math:`\pi` leaves the branch resistance :math:`R`. A
finite angle still spreads the peak over nearby time constants. This is
the tilted-axis calculation in dissertation equations (1.76)--(1.77).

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

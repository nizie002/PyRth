Check the thermal impedance
===========================

Pass ``only_make_z=True`` to ``standard_module`` to stop after preparing
the impedance. Inspect the returned ``time`` and ``impedance`` arrays
together. With ``save_as_csv()``, these pairs appear in
``100_impedance.csv``. Use a fresh evaluation or set ``only_make_z=False``
when you are ready to fit.

The curve falls or its size looks wrong
----------------------------------------

For a simple heating step from equilibrium the temperature rises. After
switch-off it falls. Either should give an increasing thermal impedance.
For temperature or voltage input, check these settings first.

* Set ``is_heating=True`` for heating. The default is cooling.
  Changing the sign of ``power_step`` has no effect because PyRth uses its
  magnitude. A 2 K change at 4 W should give 0.5 K/W with the default
  optical power and scale factor.
* For voltage, compare ``temp_raw`` with the temperatures you expect.
  The calibration columns are temperature then voltage. A sensor voltage
  can rise while the device cools.
* For supplied impedance in K/W, select ``input_mode="impedance"``.
  Check the values in the source file directly. PyRth skips temperature
  and power conversion in this mode.

The curve starts too early or the fit limits are missing
---------------------------------------------------------

With temperature or voltage input the default early fit adds calculated
points before the first retained measurement. Both ``lower_fit_limit``
and ``upper_fit_limit`` must be set in seconds. Choose a window containing
several clean readings after switching and inspect the extrapolation plot.

If you recorded a baseline at the switch, you can instead set
``extrapolate=False`` and choose the baseline rows and starting index
as shown in :ref:`temperature_and_voltage_inputs`. For supplied impedance
keep each retained sample's original elapsed time and level.
See :ref:`measurement_inputs` for file and time checks.

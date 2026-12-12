From cooling voltage to thermal impedance
=========================================

If you already have impedance in K/W, go straight to
:ref:`measurement_inputs`. Here we start one step earlier. A sensor records
voltage while a device cools after its heating power drops by 2 watts.

Convert volts to temperature
----------------------------

Suppose the sensor gives 0.550 V at 25 degrees Celsius and 0.500 V at 50
degrees. Each extra degree lowers the voltage by 0.002 V. So the first
reading of 0.542 V corresponds to 29 degrees. As the device cools to 25
degrees the voltage rises. The two rows of ``calib`` below contain
temperature first, voltage second. A straight line through them is enough
for this simulated sensor.

.. literalinclude:: ../examples/voltage.py
   :language: python

Check the first and last readings
---------------------------------

The first row records the temperature at switch-off. The slice ``(0, 1)``
uses that one reading as the starting temperature. Setting
``data_cut_lower=1`` leaves only positive elapsed times for the fit.
The remaining times keep their original values. The code creates a clean
cooling curve with a time constant of 3 seconds.

With ``is_heating=False``, PyRth divides the temperature *drop* by the
positive power step. After 3 seconds the device has cooled by about
2.53 K, giving 1.26 K/W. After 30 seconds it has cooled by almost 4 K,
so the printed impedance rounds to **2.000 K/W**.

:download:`Download the script <../examples/voltage.py>`. For real data,
check your sensor calibration and switch-off time before choosing the
starting rows. See :ref:`temperature_and_voltage_inputs` and
:ref:`reading_step_output` for the input conventions and saved files.

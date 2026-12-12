.. _first_steps:

Your first thermal network
==========================

Suppose a device starts at 25 degrees Celsius. You add 2 watts and wait
until it settles at 29 degrees. Its temperature rose by 4 kelvins. Divide
by 2 watts and you get **2 K/W**. This is the total thermal resistance.

What happened while the device warmed up? At each time, divide the rise
so far by those same 2 watts. The resulting curve is the thermal step
impedance, written :math:`Z_\mathrm{th}(t)`. PyRth uses its shape to find
a network of thermal resistances and heat capacities that reproduces the
heating curve.

Try a step with a known answer
------------------------------

After :doc:`installation`, :download:`download the Python example
<examples/first_steps.py>` and run ``python first_steps.py``. You can also
paste the code into a notebook. It makes its own data.

We give each of two contributions a final value of 1 K/W. The first takes
1 second to reach about 63% of its final value. The second takes 3 seconds
to reach the same fraction. These times are their *time constants*. At each
sample we add the two contributions and give PyRth only the time and the sum.

.. literalinclude:: examples/first_steps.py
   :language: python

Here ``poles_or_line`` compares two descriptions. Can a few exponential
rises explain the data, or does heat spread along a continuous path?
The example prints ``movable_foster_poles``. PyRth chose the first description
and found the two time constants in the input. If you omit the
``deconv_mode`` line, the default ``ridge`` method can spread resistance
over several nearby times.

Read the four views together
----------------------------

.. figure:: _static/first-step-network.png
   :alt: Impedance approaches 2 K/W. The slope has one peak. The spectrum has two equal jumps. The ladder ends at 2 K/W and 7 J/K.

   The same noise-free step viewed four ways. The input samples lie on the
   fitted curve. Each dot at lower right ends one section of the ladder.

**Top left. How warm is the device after one second?** The fast contribution
has reached 0.632 K/W and the slow one 0.283 K/W. Adding before rounding
gives 0.916 K/W. At 2 watts the temperature is about 26.83 degrees Celsius.
The final resistance of 2 K/W is the model's limit as time increases. A
short recording can end well below it.

**Top right. When does it warm up most rapidly on this axis?** Each interval
from 0.1 to 1 second or from 1 to 10 seconds has the same width. The slope
measures the change for a proportional increase in time. Near 1 second
the slope is 0.607 K/W, so a 1% increase in time adds about 0.006 K/W.
The two contributions overlap enough to form **one broad peak**.

**Bottom left. Which time constants contributed?** A Foster network lists
the contributions separately. The cumulative spectrum adds each resistance
as you pass its time constant. Here it jumps by 1 K/W at 1 second and
another 1 K/W at 3 seconds. Its final height agrees with the upper left.

**Bottom right. How is heat stored along an equivalent path?** The Cauer
network arranges resistances and heat capacities in a chain called a
ladder. Each point gives running totals. A heat capacity of 1 J/K stores
one joule for a one-kelvin rise.

.. list-table::
   :header-rows: 1

   * - End of section
     - Total so far (K/W)
     - Heat capacity so far (J/K)
   * - First
     - 1.60
     - 0.75
   * - Second
     - 2.00
     - 7.00

Subtract the first row from the second. The second section adds 0.40 K/W
and 6.25 J/K. The connecting line bends because the vertical scale is
logarithmic. These two sections reproduce the same step as the two Foster
contributions. A section need not correspond to a single material layer.

Save your result
----------------

Add these lines at the end of the example and run it again.

.. code-block:: python

   evaluation.save_figures()
   evaluation.save_as_csv()

Open ``results/two_times/png/34_network.png`` for the four views and
``results/two_times/csv/300_cumul_struc.csv`` for the two columns of
running totals. A new run with the same label and directory can replace
these files.

Next, :ref:`load your own step <measurement_inputs>`, try a
:doc:`cooling voltage recording <user_guide/getting_started>`, or follow
:ref:`the equations for this example <two_branch_step>`. For more on
reading the ladder, see :ref:`structure_functions`.

Troubleshooting
===============

Start with the first curve that looks wrong. A sign error when converting
a temperature recording can affect every plot that follows. If several
settings have changed, repeat one recording with a fresh ``Evaluation()``.
Each instance remembers settings from earlier calls.

.. toctree::
   :maxdepth: 1

   The impedance has the wrong sign, scale or starting time <troubleshooting/impedance_calculation>
   The slope looks noisy or differs between plots <troubleshooting/derivation>
   The fitted step misses the readings or the spectrum looks unstable <troubleshooting/deconvolution_errors>
   The structure is missing, has few points or shows sharp peaks <troubleshooting/structure_function>
   The optimization stops early or gives different section values <troubleshooting/optimization_problems>

See :ref:`reading_step_output` for the file names, column units and
instructions for saving all four views of a thermal network in one figure.

PyRth documentation
===================

How much will a device warm up when its power changes? How long will it
take? PyRth fits a thermal network to a measured heating or cooling curve.
You can inspect how quickly heat moves, how much is stored and how the
device might respond to a different power input.

**New to thermal networks?** Start with :ref:`first_steps`. You will run
one small example, check the answer by hand and read four plots of the
same device. All the data are included.

- **I have a measurement.** Choose :ref:`impedance <measurement_inputs>`
  or :ref:`temperature or voltage <temperature_and_voltage_inputs>`.
- **I have a fit.** :ref:`Read the results <reading_step_output>` or
  :doc:`check an unexpected curve <user_guide/troubleshooting>`.
- **I want to compare methods.** :doc:`Choose a model <theory/analysis_routes>`
  or :ref:`compare fits on known examples <six_case_benchmark>`.

.. _documentation-sections:

.. toctree::
   :maxdepth: 1

   installation
   first_steps
   user_guide
   theory
   api
   changelog

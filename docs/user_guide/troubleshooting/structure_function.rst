Check the structure function
=============================

The curve is missing or has very few points
--------------------------------------------

Run ``standard_module`` with ``only_make_z=False`` and ``calc_struc=True``.
Check ``model.int_cau_res`` and ``model.int_cau_cap`` on the returned
model. If those arrays are present and nonempty but the file is missing,
enable ``save_cumul_struc=True`` and call ``evaluation.save_as_csv()``.
Look for ``300_cumul_struc.csv`` under the result label.

Each point corresponds to a section of the equivalent network. A fit
to hundreds of measurements can have only a few sections. For example,
a compact Foster fit limits the number of time constants. For a detailed
structure, try the default ridge fit on the same recording. Increasing
``log_time_size`` alone cannot supply additional measured information.

A sharp peak appears in the differential curve
-----------------------------------------------

Check the cumulative curve first. PyRth divides the increase in heat
capacity by the increase in resistance between successive points.
Even a small change in capacity gives a large slope over a very small
resistance interval. With just one point there is no interval and the
differential curve is empty. Compare repeated measurements and check
the total resistance before interpreting a peak as a material boundary.
See :ref:`structure_functions` for the physical assumptions.

A resistance or heat capacity is negative or nonfinite
-------------------------------------------------------

Treat this result as unreliable. For a completed standard fit, check
the individual sections and compare the two estimates of total resistance.

.. code-block:: python

   import numpy as np

   for name, values in [("Resistance", model.cau_res), ("Heat capacity", model.cau_cap)]:
       print(name, "invalid sections", np.flatnonzero(~np.isfinite(values) | (values <= 0)))
   print("Foster total (K/W)", model.total_resistance)
   print("Cauer total (K/W)", model.int_cau_res[-1])
   print("Structure calculated by", model.structure_source)

Both totals describe the same fitted network and should agree up to
numerical error. Agreement alone cannot establish that the experiment
captured the full temperature rise.

If a conversion fails, repeat the same fit with ``calc_struc=False``
to inspect the :doc:`step and spectrum <deconvolution_errors>` on their
own. If that works, compare the conversion with the default
``struc_method="lanczos"``. This method uses double precision. Increasing
``precision`` affects the arbitrary-precision methods such as Sobhy.
When ``structure_source`` is ``"direct"``, PyRth uses the fitted structure
itself and skips conversion. See :ref:`foster_to_cauer_benchmark` for
numerical checks on the conversion methods.

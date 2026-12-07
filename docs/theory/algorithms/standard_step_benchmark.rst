.. _public_standard_step_benchmark:

Checking a Fit on Measured Thermal Steps
========================================

The offline benchmark calls :meth:`~PyRth.transient_scripts.Evaluation.standard_module`
on measured semiconductor impedance in K/W. For each trace it withholds
one of three interior time bands, fits the observed samples on either side,
and predicts the withheld measurements at their original timestamps.
This tests interpolation in the measured window. Assessing physical layer
locations requires independent information about the device.

Run the benchmark from the repository root with PyRth installed:

.. code-block:: console

   python -m benchmarks.measured_transients smoke
   python -m benchmarks.measured_transients full --out measured-results
   python -m benchmarks.measured_transients.gallery --out gallery

The smoke check uses one trace per source. The full run writes errors in
K/W and as a percentage of the observed scale, plus fitted Foster parameters
for each band. Open ``gallery/gallery.html`` to inspect every trace. The points
are measurements, the solid curve is the fit to all the samples, and each
dashed segment comes from a fit that withheld that band. The derivative
and both Cauer structure functions come from the full fit.

.. list-table:: Held-band RMS with the standard estimator
   :header-rows: 1

   * - Source
     - Devices
     - Traces
     - Held bands
     - Mean RMS (K/W)
     - Mean RMS (% of observed scale)
   * - Gong, Ga2O3 submodules
     - 2
     - 4
     - 12
     - 0.00780
     - 0.280%
   * - Hu, Delft TO247 IGBTs
     - 12
     - 24
     - 72
     - 0.01166
     - 0.701%

Each device contributes two interface conditions and each trace contributes
three bands. The table gives equal weight to devices within a source. The
observed scale is the absolute median of the last five retained values.
The 84 predictions share 14 physical devices and two acquisition sources.

The `Gong v1 source data <https://doi.org/10.6084/m9.figshare.31374319.v1>`_
are available under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
The `Dong Hu v1 source data <https://doi.org/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1>`_
are available under `CC0 <https://creativecommons.org/publicdomain/zero/1.0/>`_.
The repository's ``benchmarks/measured_transients/INVENTORY.md`` lists the
original records, attribution, timestamps, calibration and per-device grouping.
For accuracy against known synthetic networks, see :ref:`adaptive_ridge_evaluation`.

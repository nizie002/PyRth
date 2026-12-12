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

How a gap becomes one error score
---------------------------------

Express elapsed time as a fraction of the available log-time range,
:math:`u=\ln(t/t_\mathrm{first})/\ln(t_\mathrm{last}/t_\mathrm{first})`.
In separate fits the benchmark holds out the inclusive ranges
0.20--0.32, 0.45--0.57 and 0.70--0.82. If a range contains fewer
than four readings, the runner uses a contiguous band of sample indices.
For training, place 160 log-spaced targets across the full time range.
For each target choose the nearest available reading in seconds, drawing
only from outside the held band. If several targets select the same
reading, include it once.

For each of the :math:`n` withheld readings, subtract its measured value
:math:`Z_i` from the prediction :math:`\hat Z_i`, square the difference,
average the squares and take the square root:

.. math::

   E=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat Z_i-Z_i)^2},\qquad
   E_\%=100\,E/S.

Each native reading in the band counts equally. The scale :math:`S`
is the magnitude of the median of the last five *training* values,
with a floor of :math:`10^{-8}` K/W. For example, four errors of
:math:`(-0.02,0.02,-0.01,0.01)` K/W give :math:`E=0.01581` K/W.
At a scale of 2 K/W this is 0.791%. Each band has its own scale.
Compute its percentage before averaging bands and conditions within a
device. Averaging the device results then gives the source's row below.
The runner records failed fits separately and excludes them from its
error means.

The recorded scores below used unweighted ridge with a noise-selected
penalty, the estimator used by the current default.

.. list-table:: Held-band RMS with noise-selected ridge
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
three bands. The 84 predictions share 14 physical devices and two acquisition sources.

The `Gong v1 source data <https://doi.org/10.6084/m9.figshare.31374319.v1>`_
are available under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
The `Dong Hu v1 source data <https://doi.org/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1>`_
are available under `CC0 <https://creativecommons.org/publicdomain/zero/1.0/>`_.
The repository's ``benchmarks/measured_transients/INVENTORY.md`` lists the
original records, attribution, timestamps, calibration and per-device grouping.
For accuracy against known synthetic networks, see :ref:`synthetic_step_scores`.

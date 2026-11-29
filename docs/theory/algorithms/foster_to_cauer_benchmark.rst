.. _foster_to_cauer_benchmark:

Measured Foster-to-Cauer Benchmark
==================================

The benchmark compares square-root Lanczos, Sobhy, polynomial long
division, Khatwani, and Boor-Golub on PyRth's MOSFET measurements with
and without thermal interface material (TIM) and on the LED measurement.
Each solver received the same Foster ladder for a given measurement and
grid. The spectra came from 1000 Bayesian iterations on the voltage
fixtures in ``tests/data``. Grid sizes below refer to the configured
``log_time_size`` before padding and spectrum filtering.

Runtime and impedance accuracy
------------------------------

The times measure conversion of a precomputed Foster ladder, including
polynomial assembly where used and Cauer post-processing. The fixtures
ran concurrently on separate pinned cores of an Intel Core i5-12600K.
The plotted times are medians of seven warmed Lanczos runs or three
warmed runs per MPFR solver. The bars span the individual run times.

The accuracy metric is the maximum relative complex impedance error
:math:`|Z_\mathrm{Cauer}(s)-Z_\mathrm{Foster}(s)|/|Z_\mathrm{Foster}(s)|`.
The reference is the analytical Foster sum. The check covers DC and
401 log-spaced angular frequencies from :math:`0.01/\tau_{\max}` to
:math:`100/\tau_{\min}`, using the smallest and largest time constants of
each Foster ladder. All 99 measured cases met the :math:`10^{-10}`
error target at their selected precision.

.. list-table:: Conversion at 250 log-time bins and 227-229 retained Foster poles
   :header-rows: 1
   :align: left

   * - Solver
     - Precision used
     - Median runtime range
     - Maximum relative error
   * - Lanczos
     - float64
     - 1.4-1.9 ms
     - :math:`1.7\times10^{-14}`
   * - Sobhy
     - 250 bits
     - 132-203 ms
     - :math:`4.2\times10^{-15}`
   * - Polynomial long division
     - 250 bits
     - 471-889 ms
     - :math:`4.2\times10^{-15}`
   * - Khatwani
     - 16384 bits
     - 18.9-20.0 s
     - :math:`4.2\times10^{-15}`
   * - Boor-Golub
     - 4096 bits
     - 105-112 s
     - :math:`4.2\times10^{-15}`

The table gives the range of fixture medians and the largest error
across the three fixtures. Individual Boor-Golub runs at 250 bins took
40-114 s. At 1024 bins Lanczos took 21-25 ms, Sobhy 1.9-2.3 s, and
polynomial long division 26-30 s. At 4096 bins Lanczos took about 0.30 s
and its maximum relative error was :math:`8.7\times10^{-13}`.
Khatwani and Boor-Golub were benchmarked through 250 bins, and Sobhy
and polynomial long division through 1024 bins.

.. figure:: /_static/foster-to-cauer/runtime-and-impedance.png
   :alt: Conversion runtime and relative impedance error against grid size for the three measurement fixtures.
   :align: center

   Measured conversion runtime and impedance error. All five methods
   share the same Foster input at each grid size within each fixture.

:download:`Download per-fixture benchmark results (CSV) </_static/foster-to-cauer/benchmark-results.csv>`
for retained pole counts, individual timings, precision trials, and DC
and frequency-domain errors.

Precision and defaults
----------------------

Each entry below is the lowest tested MPFR significand precision that
produced positive, finite Cauer elements and passed the impedance
check for all three fixtures. The required precision depends on the
order and conditioning of the Foster ladder.

.. csv-table:: Passing MPFR precision in bits
   :header: "Method", "40 bins", "75 bins", "125 bins", "175 bins", "250 bins", "512 bins", "1024 bins"

   "Sobhy",250,250,250,250,250,250,512
   "Polynomial long division",250,250,250,250,250,250,512
   "Khatwani",2048,4096,8192,8192,16384,--,--
   "Boor-Golub",1024,2048,2048,4096,4096,--,--

PyRth defaults to ``struc_method="lanczos"`` and
``blockwise_sum_width=1``. Lanczos uses float64 and the width of one
keeps the returned ladder ungrouped. A larger width combines adjacent
rungs for smoothing and can change the frequency-dependent impedance.
MPFR methods remain available through ``struc_method``. The ``precision``
parameter defaults to 250 bits for those methods. Use the table to
choose an initial precision for similar inputs and check the converted
impedance against the Foster reference for the ladder in use.

Differential structure functions
--------------------------------

PyRth plots :math:`\Delta C_\Sigma/\Delta R_\Sigma` at the cumulative
resistance of the left rung. A ladder with :math:`N` rungs gives
:math:`N` cumulative points and :math:`N-1` differential points before
applying the plot's vertical limits.

.. csv-table:: Differential point counts in the plotted ladders
   :header: "Log-time bins", "MOSFET with TIM", "MOSFET without TIM", "LED"

   75,67,67,67
   250,228,228,226
   1024,936,935,929
   4096,3736,3726,3713

The counts at 250 bins apply to all five solvers. The other rows
describe Lanczos. On the shared 250-bin grids the five
ungrouped differential curves agree with Lanczos within
:math:`3.7\times10^{-13}` relative over the displayed range. The right
panels show how grid resolution affects the differential curves
computed by Lanczos.

.. figure:: /_static/foster-to-cauer/differential-structure-functions.png
   :alt: Differential structure functions for the two MOSFET fixtures and the LED, with solver and grid comparisons.
   :align: center

   Differential structure functions on measured inputs. The staggered
   markers identify the MPFR traces where they overlap with Lanczos.

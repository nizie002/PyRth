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

The five methods compute the same driving-point impedance through
different intermediate representations. :ref:`Lanczos <nid_lanczos>`
uses orthogonal rotations on a square-root matrix pencil formed from the
Foster poles and source weights. :ref:`Boor-Golub <nid_boor_golub>`
forms weighted orthogonal polynomials directly from the poles and weights.
:ref:`Polynomial long division <polynomial_long_division>` repeatedly
extracts a shunt capacitance and a series resistance from the rational
impedance. :ref:`Khatwani <nid_khatwani>` extracts an intermediate
J-fraction from expansion coefficients at high frequency, while
:ref:`Sobhy <nid_sobhy>` obtains the same fraction by alternating
updates to two coefficient rows. Both turn the J-fraction into an
alternating capacitance-resistance ladder.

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

PyRth defaults to ``struc_method="lanczos"``, which uses float64.
MPFR methods remain available through ``struc_method``. The ``precision``
parameter defaults to 250 bits for those methods. Use the table to
choose an initial precision for similar inputs and check the converted
impedance against the Foster reference for the ladder in use.

How scaling affects the conversion
----------------------------------

Multiply every resistance by :math:`a>0` and every capacitance by
:math:`b>0`. Then each time constant scales by :math:`ab`. For a Foster
network,

.. math::

   Z_{\mathrm{scaled}}(s)
   = \sum_i \frac{a R_i}{1+sabR_iC_i}
   = a Z(a b s).

The same law holds for the Cauer ladder. Each shunt capacitance sees an
admittance :math:`sbC_i`; each series path has :math:`a` times its
original impedance evaluated at :math:`a b s`. Starting at the isothermal
end and combining each pair proves the law for the full ladder. This
gives a conversion check in physical units. Undo the two scale factors
on the returned elements before comparing their values and impedance
with the reference.

A separate check used five known lumped elements, a sixteen-cell
graded ladder and the first 24 modes of a uniform RC line. The Foster
inputs for the two ladders came from the eigensystem of their heat-flow
equations. Across six rescalings per input and all five methods, including
resistance scales from :math:`2^{-250}` to :math:`2^{200}` and
capacitance scales from :math:`2^{-475}` to :math:`2^{475}`, the largest relative complex
impedance discrepancy was :math:`5.3\times10^{-15}` over DC and 401
frequencies per conversion. The largest relative element error on the
known ladders was :math:`2.6\times10^{-14}`. The four MPFR methods used
4096 bits for this check.

Exactly coincident poles are combined according to the arithmetic of
the converter. In a separate two-pole example with a repeated branch,
non-binary scaling made the two coincident time constants distinct in
floating point. All five methods returned a third rung while the
relative impedance discrepancy stayed below :math:`10^{-15}`. At an
extreme capacitance scale, the MPFR methods can compute a coefficient
outside the range of their float64 output. Lanczos may return a shorter
ladder when its discarded resistance is within DC roundoff. Check the
expected order and coefficient range when those quantities matter in
addition to forward impedance. These checks start with retained Foster
branches. Spectrum filtering before conversion still applies its own
resistance cutoff.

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
differential curves agree with Lanczos within
:math:`3.7\times10^{-13}` relative over the displayed range. The right
panels show how grid resolution affects the differential curves
computed by Lanczos.

.. figure:: /_static/foster-to-cauer/differential-structure-functions.png
   :alt: Differential structure functions for the two MOSFET fixtures and the LED, with solver and grid comparisons.
   :align: center

   Differential structure functions on measured inputs. The staggered
   markers identify the MPFR traces where they overlap with Lanczos.

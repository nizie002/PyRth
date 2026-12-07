.. _nid_bayes_deconv:

Bayesian Deconvolution
----------------------
One time constant contributes a broad peak to the fitted log-time slope.
When two such peaks overlap, the observed height includes contributions
from both. Bayesian deconvolution estimates how much resistance to assign
to each time scale by predicting this overlap and correcting the prediction.

**One update with two samples**

For a small arithmetic example, suppose a unit in the fast time bin
contributes 0.75 to the early sample and 0.25 to the late one. Reverse
those fractions for the slow bin. The fractions in each column sum to one.
The actual code uses many bins and the thermal response kernel.
Start with one unit in each bin. Adding the contributions predicts
:math:`0.75+0.25=1` at each sample. Suppose the observed values are 1.2
early and 0.8 late. Dividing observation by prediction gives correction
factors of 1.2 and 0.8.

How much of each correction belongs to the fast bin? Use the same
fractions that predicted the samples. Its update factor is
:math:`0.75(1.2)+0.25(0.8)=1.1`. For the slow bin it is
:math:`0.25(1.2)+0.75(0.8)=0.9`. Multiplying the old bin values by
these factors gives 1.1 and 0.9. The next early prediction is
:math:`0.75(1.1)+0.25(0.9)=1.05`, closer to 1.2. Repeating this operation
gives the Richardson-Lucy iteration below. With real data, later updates
can also fit fluctuations in the estimated slope.

This is the nonnegative Bayesian deconvolution described by Kennett
*et al.* (1978). In the equations, :math:`R` denotes the unknown spectrum,
:math:`h` the observed log-time slope, and :math:`W` the array of fractions
that tells how each bin contributes to each sample.

**Discretisation**

Bayesian deconvolution requires an *evenly spaced* logarithmic grid
(:math:`z`-axis).  The continuous integral becomes a sum

.. math::

   h[z] \;=\; \sum_{\zeta} w_z[z-\zeta]\;R[\zeta].

With square-bracket indices the kernel is a **Toeplitz matrix**
(:math:`W_{kj}=w_z[k-j]`):

.. math::

   h_k \;=\; W_{kj}\,R_j.

**Solver backends**

``deconv_mode="bayesian"`` runs the same iterative update with either backend.
Set ``bay_solver="dense"`` to build the response matrix and use dense matrix
products. Set ``bay_solver="fft"`` to apply the response and its transpose with
zero-padded FFTs on an increasing, uniformly spaced log-time grid. The FFT
backend uses linear storage in the grid size. The separate
:ref:`nid_fft_deconv` method divides by the kernel in frequency space.

The default ``bay_solver="auto"`` uses FFT at 1536 padded grid points and above
when the grid is uniform to floating-point precision. It uses dense products
for smaller or nonuniform grids. Choose ``dense`` when comparing with prior
dense results. The FFT backend can differ by floating-point roundoff.

**Applying Bayes’ theorem**

At a particular sample :math:`k`, a candidate bin :math:`i` predicts
a contribution :math:`W_{ki}R_i`. Add the contributions to get the predicted
total :math:`h_k^{(n)}=\sum_j W_{kj}R_j^{(n)}` at iteration :math:`n`.
Dividing one contribution by this total gives the fraction attributable
to that bin:

.. math::

   q_{ik}=\frac{W_{ki}R_i^{(n)}}{h_k^{(n)}}.

This is Bayes' rule for the share of the predicted signal assigned to
bin :math:`i` given sample :math:`k`. Allocate that same share of the
**observed** value :math:`h_k` to the bin. Summing these allocations over
samples gives :math:`R_i^{(n+1)}=\sum_k q_{ik}h_k`. Substitute the
fraction above and take the old bin value outside the sum to obtain the
update below.

With a non-negative initial spectrum (PyRth initializes it from the measured
logarithmic derivative) and a normalized response matrix, the classic
*Richardson–Lucy* (RL) iteration specialised to NID is:

.. math::

   R_i^{(n+1)}
     \;=\;
   R_i^{(n)}
   \sum_{k}
   \frac{h_k\,W_{ki}}
        {\sum_{j}W_{kj}\,R_j^{(n)}}.

**Key properties**
  
* **Area behavior**
  In exact arithmetic, each successful update preserves the sum of the measured
  derivative. Multiplying by the log-time grid spacing gives the measured
  area, which can miss part of the steady-state resistance on a finite window.
* **Non-negativity**  
  With nonnegative data and initialization, the multiplicative updates preserve nonnegativity.
* **No explicit regulariser needed** – early stopping of the iterations
  itself controls over-fitting to noise.

**Practical guidelines**

* **Initial guess** Set :math:`R^{(0)}=h` or any smooth positive
  approximation.  Convergence is monotonic but slow.
* **Even spacing** Resample the measured impulse response to a uniform
  :math:`\Delta z`; the LOWESS/SURE filter (see
  :ref:`nid_lowess`) can supply both smoothing and resampling.
* **Stopping criterion** PyRth runs ``bay_steps`` updates. The synthetic log-time derivative

  .. math::

     h^{(n)} = W\,R^{(n)}

  can be compared with the measured derivative at that iteration count.
* **Zero handling**. A zero measurement contributes a zero ratio. A positive
  measurement requires a finite, positive prediction. The FFT backend
  recomputes uncertain predictions at positive measurements and uncertain
  back-projections on the active spectrum using direct sums. A nonpositive or
  nonfinite prediction at a positive measurement raises a numerical error.

**Benchmark results**

The table compares the Bayesian stage at 1000 iterations. The published
values are from Figures 3 and 4 of the `2024 Lanczos paper
<https://doi.org/10.1109/THERMINIC62015.2024.10732055>`_ and the archived
Figure 4 data. Those runs used an Intel Core i7-8665U. The current
values are the fastest warmed runs on an Intel Core i5-12600K using
PyRth's dry MOSFET measurement fixture. The current runs used the listed
grid sizes with padding disabled and tested one and four BLAS threads.

.. list-table:: Bayesian deconvolution time at 1000 iterations
   :header-rows: 1

   * - Log-time bins
     - Published time (ms)
     - Current dense (ms)
     - Current FFT (ms)
     - Same-machine FFT speedup
   * - 256
     - 16.5
     - 28
     - 24
     - 1.2x
   * - 1536
     - 2266
     - 611
     - 63
     - 9.6x
   * - 1984
     - 4392
     - 1778
     - 82
     - 21.8x

At 1536 and 1984 bins, the published deconvolution times are about 36 and
54 times the current FFT times, respectively. These comparisons reflect
different hardware and input traces. The same-machine speedup compares the
backends on the current fixture. Full NID timing also depends on
differentiation and the order of the recovered Cauer network.

On an archived noisy trace from the 2024 presentation, the FFT solver took
69 ms at 1536 bins and 83 ms at 1984 bins. The maximum absolute difference
from the dense spectrum on that trace was below :math:`6 \times 10^{-12}`.
The current automatic solver also completed 1000 iterations at 33,422 bins
in 1.98 s on the MOSFET trace. That grid would require about 8.3 GiB for the
dense response matrix alone.

The `2021 performance study <https://doi.org/10.3390/en14217068>`_, section
6.1, reported about 30 s at 250 bins for order :math:`10^5` iterations. The
current dense solver took 4.9 s at 250 bins and exactly 100,000 iterations.
The `2025 THERMINIC paper
<https://doi.org/10.1109/THERMINIC65879.2025.11216930>`_, section III-C,
reported spectrum calculation under 100 ms with 250 bins and 1000 Bayesian
iterations. The current dense Bayesian stage took 11 ms at those settings.
The published upper bound gives context for the small-grid result.

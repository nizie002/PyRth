.. _nid_bayes_deconv:

Bayesian Deconvolution
======================
Start with a thermal step and estimate its :ref:`log-time slope
<differentiation>`. The question here is how much of the rise in
that step comes from each possible time constant. PyRth divides the
range of log time constants into small intervals, called bins. Each
bin represents a possible contribution to the total resistance in K/W.

One time constant contributes a broad peak to the fitted log-time slope.
When two such peaks overlap, the observed height includes contributions
from both. Bayesian deconvolution estimates how much resistance to assign
to each time scale by predicting this overlap and correcting the prediction.

**One update with two samples**

For a small arithmetic example, suppose a unit in the fast time bin
contributes 0.75 to the early sample and 0.25 to the late one. Reverse
those fractions for the slow bin. The fractions in each column sum to one.
The actual code uses many bins and the thermal response kernel.
For this illustration, start with one unit in each bin. Adding the contributions predicts
:math:`0.75+0.25=1` at each sample. Suppose the observed values are 1.2
early and 0.8 late. Dividing observation by prediction gives correction
factors of 1.2 and 0.8.

How much of each correction belongs to the fast bin? Use the same
fractions that predicted the samples. Its update factor is
:math:`0.75(1.2)+0.25(0.8)=1.1`. For the slow bin it is
:math:`0.25(1.2)+0.75(0.8)=0.9`. Multiplying the old bin values by
these factors gives 1.1 and 0.9. The next early prediction is
:math:`0.75(1.1)+0.25(0.9)=1.05`, closer to 1.2. Repeating this operation
gives the Richardson-Lucy iteration for this two-bin example. With real data, later updates
can also fit fluctuations in the estimated slope.

This is the nonnegative Bayesian deconvolution described by Kennett
*et al.* (1978). The fractions in this example are chosen for hand
calculation. Here is how they relate to the thermal kernel in PyRth.

**From a continuous spectrum to the array in the solver**

PyRth normally prepares a uniform log-time grid of spacing :math:`\Delta z`.
Let :math:`k` index the time of a slope sample, :math:`j` the candidate
time constant, and :math:`r_j` the estimated resistance *density* there.
Both axes use the same grid. The integral in :ref:`nid_time_constant_spectrum`
becomes a sum: each bin contributes its density times its width times the
shifted kernel. On a wide, finely sampled grid this reads

.. math::

   h_k \approx \sum_j w_z(z_k-z_j)\,\Delta z\,r_j .

Here :math:`h_k` is the observed slope per unit of log time. The kernel
has unit area: with :math:`v=e^z`, its integral is
:math:`\int_0^\infty e^{-v}\,dv=1`. Thus
:math:`S=\sum_\ell w_z(z_\ell)` approximates :math:`1/\Delta z` on a grid
that covers the kernel. PyRth uses that *same* sum to scale all entries:

.. math::

   W_{kj}=w_z(z_k-z_j)/S,\qquad h_k^{(n)}=\sum_j W_{kj}r_j^{(n)}.

:math:`h_k^{(n)}` is the predicted slope after :math:`n` updates.
On a uniform grid the entries along each diagonal of :math:`W` agree
(the matrix is *Toeplitz*). A column near an edge can lose part of its
kernel outside the grid. Its entries can then sum to a value other than
one. After the last update, PyRth multiplies each fitted density by
:math:`\Delta z` **once** and stores the resistance in K/W in ``time_spec``.

.. _bayesian_slope_area:

How much resistance can the slope account for?
----------------------------------------------

Imagine a single branch with resistance 1 K/W and time constant 1 s.
Its exact slope at time :math:`t` is :math:`u e^{-u}` K/W per unit
of log time, where :math:`u=t/(1\,\mathrm{s})`. Take just 16 samples
from :math:`z=-2` to :math:`1.75` in steps of 0.25, or about
0.135 to 5.75 seconds. The first reading comes after some of the rise
has already occurred. The last comes before the step has fully settled.

To estimate the rise from these slopes, draw a rectangle of width
0.25 at each sample and add their areas. PyRth assigns exactly this
total to the bins after each successful Bayesian update. The sum of
the resistances in ``time_spec`` is

.. math::

   \sum_j r_j^{(n+1)}\,\Delta z
      =\Delta z\sum_k h_k
      =0.25\sum_{k=0}^{15} h_k
      \approx 0.88633\ \mathrm{K/W}.

For comparison, subtracting the first exact step level from the last
gives :math:`e^{-e^{-2}}-e^{-e^{1.75}}\approx0.87025` K/W. The
rectangle sum uses all 16 slopes at full weight, while the two end
times enclose only 15 intervals. Even with perfect slope samples,
the rectangle sum, the measured rise and the full resistance can be
three different numbers.

Adding zero slopes at either end leaves the sum unchanged. More
updates can move resistance among the bins but cannot supply the
missing area. The :ref:`Fourier calculation on these same samples
<fourier_single_branch>` uses a different rule for the total.

How one observation is shared among time constants
--------------------------------------------------


At a particular sample :math:`k`, a candidate bin :math:`i` predicts
a contribution :math:`W_{ki}r_i`. Add the contributions to get the predicted
total :math:`h_k^{(n)}=\sum_j W_{kj}r_j^{(n)}` at iteration :math:`n`.
Imagine choosing one small portion of this predicted signal at sample
:math:`k`. The chance that it came from bin :math:`i` is that bin's
contribution divided by the sum of all the contributions at the sample:

.. math::

   q_{ik}=\frac{W_{ki}r_i^{(n)}}{h_k^{(n)}}.

This is Bayes' rule for the share of the predicted signal assigned to
bin :math:`i` given sample :math:`k`. The shares answer a question about
the current model. They give no confidence interval for the true
resistance. Allocate that same share of the **observed** value
:math:`h_k` to the bin. Summing these allocations over
samples gives :math:`r_i^{(n+1)}=\sum_k q_{ik}h_k`. Substitute the
fraction above and take the old bin value outside the sum to obtain the
update below. This is the allocation in equations (1.88)--(1.92) of
Ziegeler's dissertation (Section 1.6.2). The shares sum to one *across bins
at a given sample*. A different sum, :math:`\sum_k W_{ki}`, adds
*across samples for one bin*. It gives the total predicted slope on
this grid per unit of density in bin :math:`i`. This sum uses PyRth's
common scale :math:`1/S` and can exceed one. It approximates the fraction
of a unit-area kernel inside the window when :math:`1/S\approx\Delta z`.

PyRth starts the estimate from the observed nonnegative log-time slope
and applies this multiplicative update:

.. math::

   r_i^{(n+1)}
     \;=\;
   r_i^{(n)}
   \sum_{k}
   \frac{h_k\,W_{ki}}
        {\sum_{j}W_{kj}\,r_j^{(n)}}.

.. _bayesian_fft_update:

How the FFT computes one Bayesian update
----------------------------------------

The update above needs two weighted sums. The first takes **one row**
of :math:`W` per observation: what slope would these bins produce here?
The second takes **one column** per bin: how much should this bin respond
to the mismatch at each observation? The transpose :math:`W^T` exchanges
rows and columns. In four short operations,

.. math::

   p_k=\sum_j W_{kj}r_j,\qquad d_k=h_k/p_k,\qquad
   c_j=\sum_k W_{kj}d_k,\qquad r_j^\mathrm{new}=r_j c_j.

For a positive observation, :math:`d_k` divides two slopes at the same
sample and requires a positive prediction. For a zero observation PyRth
sets :math:`d_k=0`. In this iterative method the FFT is a fast way to form the
two sums. :ref:`Fourier deconvolution <nid_fft_deconv>` estimates the
spectrum by dividing transformed data by the transformed kernel and
applying a frequency window.

**Try three samples with the actual thermal kernel.** Choose log times
:math:`z=(-1,0,1)` and slopes :math:`h=(1,2,1)` in K/W per unit of log
time. PyRth initializes :math:`r=h`. The grid spacing is one and
:math:`S=w_z(-1)+w_z(0)+w_z(1)\approx0.80190`. Dividing each shifted
kernel value by this common :math:`S` gives the dense matrix

.. math::

   W\approx\begin{pmatrix}
     0.45876&0.31755&0.14741\\
     0.22369&0.45876&0.31755\\
     0.00569&0.22369&0.45876
   \end{pmatrix}.

The first row predicts :math:`p_0\approx0.45876+2(0.31755)+0.14741
=1.24127` to rounding. The observation there is only 1, so that
sample sends back a ratio of about 0.806. At the middle sample the
model predicts too little, giving a ratio above one.

.. list-table:: One update using unrounded kernel values
   :header-rows: 1

   * - Quantity
     - First
     - Middle
     - Last
   * - Predicted slope :math:`p=Wr`
     - 1.24127
     - 1.45876
     - 0.91183
   * - Observed / predicted :math:`d`
     - 0.80562
     - 1.37103
     - 1.09670
   * - Correction :math:`c=W^T d`
     - 0.68251
     - 1.13012
     - 1.05725
   * - Updated density :math:`r^\mathrm{new}`
     - 0.68251
     - 2.26024
     - 1.05725

To check the first bin's correction, follow the **first column**:
:math:`0.45876(0.80562)+0.22369(1.37103)+0.00569(1.09670)
\approx0.68251`. Reading across the first row again would give a
different answer. The kernel is asymmetric.

**Would an exact prediction stay put?** Imagine testing the same trial
density :math:`r=(1,2,1)` against observations that equal its prediction
:math:`Wr`. Every observed-to-predicted ratio would be one. The return
sum for each bin would then just add the entries in its column:

.. math::

   d_k=1,\qquad c_j=\sum_k W_{kj},\qquad
   r^\mathrm{new}\approx(1\times0.68814,\;2\times1,\;1\times0.92372).

The middle bin keeps its height. The two edge bins lose height because
less of their shifted kernel is represented on this grid. PyRth allocates
the slope observed inside the window. A sensitivity-normalized
Richardson-Lucy update would divide each correction by that bin's column
sum and would leave this exact prediction unchanged. This distinction
already appears in the dense matrix, before taking any Fourier transform.

**How can an FFT give those same numbers?** On this uniform grid the
five diagonals contain only five distinct weights. Write
:math:`k_\ell=w_z(\ell\,\Delta z)/S`. Moving along a diagonal moves
both the observation and the candidate one place, preserving their
lag :math:`\ell`. We can therefore store the lag weights once.

Multiplying two Fourier transforms and transforming back gives circular
convolution, as if the sequences' ends joined. To recover the finite three-sample sums, give that circle at least five
positions. In the first positions put the zero and positive lags, and
at the end put the negative lags. Pad the input with zeros:

.. math::

   b=(k_0,k_1,k_2,k_{-2},k_{-1}),\qquad v=(r_0,r_1,r_2,0,0).

For output position zero, the circular sum takes
:math:`b_0r_0+b_4r_1+b_3r_2=k_0r_0+k_{-1}r_1+k_{-2}r_2`.
These are exactly the three weights in the first row. The next two
positions give the other rows. Discard the remaining positions.
With only three positions the weights at lags :math:`+1` and :math:`-2`
would occupy the same slot and the result would be wrong at the edges.

To see why this works, let :math:`L` be the padded
length, :math:`m` a frequency index, and
:math:`\omega=e^{-2\pi\mathrm{i}/L}`. The discrete Fourier transform
of :math:`v` is :math:`\widehat v_m=\sum_{j=0}^{L-1}v_j\omega^{mj}`.
The padded circular sum is :math:`p_k=\sum_j b_{(k-j)\bmod L}v_j`.
In its transform substitute :math:`\ell=(k-j)\bmod L`. Because
:math:`\omega^L=1`, adding a whole turn leaves the phase unchanged:

.. math::

   \widehat p_m
   =\sum_j\sum_\ell b_\ell v_j\omega^{m(\ell+j)}
   =\left(\sum_\ell b_\ell\omega^{m\ell}\right)
    \left(\sum_j v_j\omega^{mj}\right)=\widehat b_m\widehat v_m.

The inverse transform uses the opposite phase and divides by :math:`L`.
Why does this recover the value at position :math:`k`? A term originally
at position :math:`j` contributes a factor
:math:`L^{-1}\sum_{m=0}^{L-1}\omega^{m(j-k)}`. If :math:`j=k`, every
term is one. At any other position the phases make complete turns around
the circle and their sum is zero. To check the cancellation, call the
phase step :math:`\eta=\omega^{j-k}`. Multiplying
:math:`1+\eta+\cdots+\eta^{L-1}` by :math:`1-\eta` leaves
:math:`1-\eta^L=0`. Since :math:`\eta\ne1` at these other positions,
the sum itself must be zero. Only the term at :math:`k` survives.
This recovers the circular sum above.
For the reverse sum each lag changes sign because
:math:`(W^T)_{jk}=W_{kj}`.
Reversing the lags of a real kernel takes the **complex conjugate** of
its transform: replacing :math:`\ell` by :math:`-\ell` changes
:math:`\omega^{m\ell}` to its complex conjugate while :math:`b_\ell`
remains real. This changes the sign of the imaginary part and gives
the transformed kernel for the return trip.

**Why can we discard the last two positions on the return trip too?**
Take the correction for bin zero. The first column above asks for
:math:`k_0d_0+k_1d_1+k_2d_2`. On the five-position circle, the reversed
kernel is :math:`(k_0,k_{-1},k_{-2},k_2,k_1)`. Pad the *three observed
ratios* to :math:`(d_0,d_1,d_2,0,0)`. Reading slots 0, 4 and 3 of the
reversed kernel gives exactly that first-column sum. Positions 1 and 2
give the sums for the other two bins. The final two positions represent
no fitted bins. Taking ratios at the padded positions would give those
positions a role as observations.

Here is the full update for the example, using only NumPy. In
``apply``, ``rfft(..., n=length)`` supplies the trailing zeros and
``[:size]`` keeps the three requested sums. ``rfft`` stores only the
independent frequencies of a real sequence. The omitted frequencies
are their complex conjugates, which ``irfft`` supplies on the way back:

.. code-block:: python

   import numpy as np

   z = np.array([-1., 0., 1.])
   observed = np.array([1., 2., 1.])
   size = len(z)
   length = 2 * size - 1

   def kernel(lag):
       return np.exp(lag - np.exp(lag))

   # Positive lags at the front, negative lags at the end.
   lags = np.array([0., 1., 2., -2., -1.])
   kernel_fft = np.fft.rfft(kernel(lags) / kernel(z).sum())

   def apply(weights_fft, values):
       product = weights_fft * np.fft.rfft(values, n=length)
       return np.fft.irfft(product, n=length)[:size]

   estimate = observed.copy()
   predicted = apply(kernel_fft, estimate)
   correction = apply(kernel_fft.conj(), observed / predicted)
   updated = estimate * correction

   dense = kernel(z[:, None] - z[None, :]) / kernel(z).sum()
   dense_update = estimate * (dense.T @ (observed / (dense @ estimate)))
   np.testing.assert_allclose(updated, dense_update)
   np.testing.assert_allclose(updated, [0.68251, 2.26024, 1.05725], atol=1e-5)

For :math:`N` samples PyRth chooses an FFT-friendly length of at least
:math:`2N-1`, inserting any extra zeros between positive and negative
lags. It prepares the transformed kernel once and reuses it on every
iteration. The FFT products use order :math:`N\log N` work and linear
storage. Building the dense matrix uses :math:`N^2` entries.
This temporary FFT padding is separate from the log-time bins added by
the derivative stage; it introduces no new observations.

**Choosing a backend.** Set ``deconv_mode="bayesian"``. The default
``bay_solver="auto"`` uses FFT on increasing uniform grids with at least
1536 padded log-time bins. If the optional FFTW backend is available,
the automatic cutoff is 240 padded bins when the grid spans at most
80 natural-log units and the update count is a positive integer.
Other grids use dense products. To compare the implementations on a
uniform grid, set ``bay_solver="dense"`` or ``bay_solver="fft"`` and keep the
data, grid and ``bay_steps`` identical. They target the same finite update
to floating-point accuracy.

**How PyRth spends less time per update.** For a fixed grid, every
iteration uses the same kernel and transform length.
The optional compiled backend creates its FFTW plans and allocates its
work buffers once per solve, then performs both products and the
multiplicative update in C. It uses the same column sums for
the correction and the direct roundoff checks described below.
An iteration still costs
:math:`O(N\log N)`. The savings come from reusing plans and buffers and
executing the loop without calls back into Python.

With a Linux CPython build that includes the optional extension and a
system double-precision ``libfftw3.so.3``, ``bay_solver="fft"`` uses
this path. Otherwise PyRth uses its SciPy FFT implementation.
If FFTW cannot prepare its plans, PyRth falls back to SciPy.
Set ``PYRTH_FFTW=0`` before importing PyRth to use the 1536-bin auto cutoff
and the SciPy backend for FFT, or before building to omit the extension.
On a warmed Intel Core i5-12600K, FFTW was faster than dense near 250 bins
from 1 through 100,000 updates on a representative log-time slope.
Near 250 bins, the SciPy crossover depended on grid length and update
count. Very wide grids can spend much of each FFT update recomputing
small projections directly, which motivates the span limit below
1536 bins.

For example, the matched development study used the same 254 padded bins
and derivative at 100,000 and 500,000 iterations. The later checkpoint
reduced average noisy Cauer error from 2.933 to 2.814 K/W while the
diffusion-line family's error rose from 1.111 to 1.281 K/W.
The multiplicative update conserves the sum implied by the supplied
derivative. More iterations can redistribute resistance between time
constants, even if the recovered total has already settled. See the
:ref:`six-case comparison <six_case_benchmark>` for the quantities graded.

In exact arithmetic the forward and return sums contain only nonnegative terms.
With floating point arithmetic a tiny positive answer from an FFT may
lose significant digits or even become slightly negative. Dividing by
such a prediction could greatly inflate the next update. PyRth checks
the sums that will be used. Near the roundoff scale it recomputes the
affected row or column directly from the kernel before continuing. These
extra sums can increase the runtime on difficult inputs.

**When is a sum small enough to recompute?** Suppose the input to the
product is :math:`x`. Each kernel weight :math:`k_\ell` and input is
nonnegative, so :math:`(\sum_\ell k_\ell)\max_i x_i` bounds the size
of any output entry. PyRth scales that bound to the precision of a
floating-point FFT. With transform length :math:`L` and double-precision
machine epsilon :math:`\epsilon`, the check uses

.. math::

   T(x)=16\,\epsilon\,\log_2 L
        \left(\sum_\ell k_\ell\right)\max_i x_i.

For example, with :math:`L=1024`, weights summing to one and a largest
input of 2, the threshold is about :math:`7.1\times10^{-14}`. At a positive
observation, a forward prediction at or below this threshold, or a
nonfinite one, is recomputed by summing the products directly. The
backward check uses the ratios as its input :math:`x` and applies to
positive density bins. The update uses the recomputed sum itself, even
if it is smaller than the threshold. This preserves small real
contributions that setting a minimum prediction would change.

What changes with more iterations?
----------------------------------

For a controlled example, put 0.80 and 0.45 K/W into two bins at log
time constants -1.5 and 1.5. Use 161 equally spaced log times from -6
to 6. With spacing :math:`\Delta z=0.075`, divide each mass by the
spacing to make the true density, then generate noiseless slope samples
by multiplying by :math:`W`. This gives us both the input slope and the
known spectrum against which to check each update.

.. figure:: /_static/bayesian-fft-iterations.png
   :alt: At 200 updates the predicted slope follows the two observed humps closely, while the reconstructed cumulative resistance still spreads each sharp reference jump over nearby bins.

   Left: circles are the synthetic input slope. Each line is a prediction
   from the spectrum at the indicated iteration. Right: the dark staircase
   is the known cumulative resistance. Each fitted curve adds the recovered
   bin masses from left to right. A sharp jump would put all of that
   resistance at a single time constant.

After 1, 20 and 200 updates, the RMS error against the input slope is
0.03055, 0.01465 and 0.00442 K/W per unit of log time. Even at 200 updates,
a good slope prediction distributes resistance across several neighboring
bins. Both backends give the same curves to numerical precision here.
This noiseless example illustrates convergence for a known spectrum.
With measured data, additional updates can also follow noise in the
estimated slope.

**Key properties**
  
* **Area behavior**
  At each sample the shares :math:`q_{ik}` sum to one over the candidate
  bins when the prediction is positive. Each successful update therefore
  allocates the whole observed sum to the bins:
  :math:`\sum_i r_i^{(n+1)}=\sum_k h_k`. Multiplying by the log-time spacing
  gives the area of the sampled slope, which can miss part of the
  steady-state resistance on a finite window. In the figure this equals
  1.24421 K/W at each update. The two known branches sum to 1.25 K/W.
  The difference is already present in the sampled slope area.
* **Non-negativity**  
  With nonnegative data and initialization, the updates preserve nonnegativity.
  A bin initialized at zero stays zero because each update multiplies its old value.
* **Iteration count.** Stopping early limits how far the recovered
  spectrum can follow small fluctuations in the measured slope.

**Practical guidelines**

* **Initial guess.** The implementation starts from :math:`r^{(0)}=h`.
  A common rescaling of :math:`W` cancels in the update: it scales both
  :math:`W_{ki}` and the prediction in the denominator by the same factor.
  A different scaling for each column would change their relative shares.
  The textbook Richardson-Lucy likelihood argument assumes unit column sums.
  The finite-grid scaling above can violate that assumption, so successive
  updates need not improve the likelihood monotonically.
* **Even spacing.** The :ref:`LOWESS/SURE filter <nid_lowess>` can both
  smooth the step and estimate its log-time slope on a uniform grid.

* **Stopping criterion.** PyRth runs ``bay_steps`` updates (default 1000). The synthetic log-time derivative

  .. math::

     h^{(n)} = W\,r^{(n)}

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

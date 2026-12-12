Fourier Deconvolution
============================

.. _nid_fft_deconv:

Recovering a feature that the thermal response has weakened
-----------------------------------------------------------

A single sharp peak in the time-constant spectrum produces a broad hump
in the log-time slope. Several nearby peaks can merge into one hump.
The Fourier transform describes that slope by patterns of different widths
on the log-time axis. Convolution with the thermal response kernel scales
each Fourier component by a known factor. If the factor is 0.1 and the
observed component is 0.03, undoing the scaling gives :math:`0.03/0.1=0.3`.
An observation error of 0.01 then becomes an error of 0.1. The very
operation that restores a weak feature also magnifies its noise.

In the equations below, :math:`H` is the transformed slope, :math:`V`
the transformed spectrum we want, and :math:`W` the kernel's scaling
factor at each Fourier frequency. Those frequencies describe variation
along *log time*.

.. _from-convolution-to-division:

Why dividing by the kernel amplifies noise
------------------------------------------

The convolution that links the **log-time slope** :math:`h(z)=t\,dZ_\mathrm{th}/dt` to the
*logarithmic time-constant spectrum* :math:`R(\zeta)`

.. math::

   h(z)\;=\;\bigl(R \;\ast\; w_z\bigr)(z)
        \;=\;\int_{-\infty}^{\infty}
               R(\zeta)\,
               e^{\,z-\zeta-\exp(z-\zeta)}
               \,\mathrm{d}\zeta           

adds one shifted copy of the kernel for each time constant. To see
why its Fourier transform is a product, consider one bin at
:math:`\zeta_j` with resistance :math:`R_j`. Shifting the kernel by
:math:`\zeta_j` delays each Fourier oscillation by that distance. At
frequency :math:`\Phi` cycles per unit log time, this multiplies its
transform by the phase factor :math:`e^{-2\pi\mathrm{i}\Phi\zeta_j}`.
Adding the bins leaves the common kernel transform outside the sum:

.. math::

   H(\Phi)=\sum_j R_j e^{-2\pi\mathrm{i}\Phi\zeta_j}W(\Phi)
          =V(\Phi)W(\Phi).

The sum of shifted phases is the transformed spectrum :math:`V`.
For a continuous spectrum the same calculation replaces the sum with an
integral, giving

.. math::

   \mathcal{F}\{h\}(\Phi)
   \;=\;
   V(\Phi)\,W(\Phi),

where

* :math:`\mathcal{F}\{f\}` denotes the Fourier transform of function :math:`f`,
* :math:`V(\Phi) = \mathcal{F}\{R\}(\Phi)`, is the Fourier transform of the
  *logarithmic time-constant spectrum* :math:`R(\zeta)`,
* :math:`W(\Phi) = \mathcal{F}\{w_z\}(\Phi)`, is the Fourier transform of the
  kernel :math:`w_z(z)`.

With measured data the recorded signal contains noise,

.. math::

   m(z)=h(z)+n(z) \;\Longrightarrow\;
   M(\Phi)=H(\Phi)+N(\Phi).

Division by :math:`W(\Phi)` therefore yields

.. math::

   V'(\Phi)
     \;=\;
   \frac{M(\Phi)}{W(\Phi)}
     \;=\;
   V(\Phi)
   \;+\;
   \frac{N(\Phi)}{W(\Phi)}.

A small :math:`|W(\Phi)|` makes the last term large. PyRth applies a
frequency-domain *window* to attenuate such components. Frequencies where
the window is exactly zero contribute zero without division. A stronger
cutoff suppresses more noise and can also remove detail needed to separate
nearby time constants. The inverse Fourier transform gives the estimated resistance
density on the log-time-constant axis. PyRth multiplies this density by
the grid spacing :math:`\Delta z` to obtain the per-bin resistances in
K/W stored in ``time_spec``. This filtered estimate can contain negative
bins. The :ref:`Foster synthesis step <foster_spectrum_refinement>`
can interpolate those bins before applying the branch cutoff. The
backward diagnostic uses the original signed bins.

**Padding**

Because the FFT assumes circular convolution, the sampled log-time slope is
**zero-padded at both ends** according to ``pad_factor_pre`` and
``pad_factor_after`` (the defaults add about 1% at each end). Padding helps
reduce wrap-around artefacts.

The kernel depends on the difference between log time and the log of a time
constant. PyRth samples it at signed circular lags on the padded grid.
For five bins the lags are :math:`(0,1,2,-2,-1)` times :math:`\Delta z`.
For six they are :math:`(0,1,2,-3,-2,-1)` times :math:`\Delta z`.
The first slot is zero lag, and negative lags wrap to the end of the array.
With :math:`N` bins, let :math:`\ell_k=k` for
:math:`k<\lceil N/2\rceil` and :math:`\ell_k=k-N` for the
remaining slots. The kernel transform at frequency index :math:`m` is

.. math::

   W_m=\Delta z\sum_{k=0}^{N-1}
       w_z(\ell_k\,\Delta z)\,e^{-2\pi\mathrm{i}mk/N}.

At zero frequency every phase equals one, so
:math:`W_0=\Delta z\sum_k w_z(\ell_k\,\Delta z)` is the sampled kernel
area. The continuous area is one. Very short grids can omit part of the
kernel even when sampled around zero lag. For example, take 250 bins
spaced by :math:`\Delta z=\ln(100)/250`, starting at
:math:`10^{-4}` s. A noiseless 1 K/W branch at :math:`\tau=1` ms
has sampled slope area 0.90562 K/W. The kernel area on the signed lags is
also 0.90562. A Hann window passes DC with unit gain, so the raw Fourier
bin sum is 1 K/W for this centered branch. A branch near the time-window
edge can lose a different fraction of its slope. The sampled kernel area
alone cannot recover resistance outside the observation window.

Multiplying measurement times and time constants by the same positive
factor :math:`a` keeps each ratio :math:`t/\tau` fixed. The slope
and the recovered spectrum translate by :math:`\ln a`, and the sampled
kernel and recovered resistance stay the same. Earlier versions sampled
the kernel on the absolute log-time grid. In the 250-bin example the
earlier kernel area was 0.00976, giving a raw Fourier bin sum of 92.79 K/W.
The :ref:`Bayesian FFT <bayesian_fft_update>` also uses differences,
with a larger embedding to compute two finite matrix products.

.. _nid_freq_windows:

.. _frequency-domain-windows:

How a frequency window trades resolution for less noise
-------------------------------------------------------
Let the filtered spectrum be

.. math::

   V_\text{filtered}(\Phi)
     \;=\;
   V'(\Phi)\,F(\Phi),

For the component in the opening example, a window gain of 0.5 changes
the reconstructed 0.3 to 0.15. An amplified error of 0.1 also falls to
0.05. You trade some of the feature's amplitude for less noise. The
window for the finite-cutoff filters has the form


.. math::

   F(\Phi)=
   \begin{cases}
     0,                       & |\Phi|>\Phi_c,\\
     F_\text{window}(\Phi),   & |\Phi|\le\Phi_c,
   \end{cases}

where :math:`\Phi_c` is ``filter_range`` in cycles per unit of natural-log
time. For sampled finite tapers the outermost in-band frequency sets the
window radius.  Below are the most common window
profiles (index :math:`n=0\dots N_W` spans the non-zero part).

* **Rectangular**

  .. math::

     F_\text{Rect}[n]=1.

* **Hann**

  .. math::

     F_\text{Hann}[n]
       \;=\;
     \sin^2\!\Bigl(\pi n/N_W\Bigr).

* **Gaussian** – positive width :math:`\sigma>0`

  .. math::

     F_\text{Gauss}[n]
       \;=\;
     \exp\!\Bigl[
       -\tfrac12
       \bigl(\tfrac{n-N_W/2}{\sigma\,N_W/2}\bigr)^2
     \Bigr].

* **Nuttall** – four-term cosine series

  .. math::

     F_\text{Nuttall}[n] =
        0.355768
      \;-\;0.487396\cos\Bigl(\tfrac{2\pi n}{N_W}\Bigr)
      \;+\;0.144232\cos\Bigl(\tfrac{4\pi n}{N_W}\Bigr)
      \;-\;0.012604\cos\Bigl(\tfrac{6\pi n}{N_W}\Bigr).

* **Fermi–Dirac** (no finite :math:`\Phi_c`)

  .. math::

     F_\text{Fermi}(\Phi)
       \;=\;
     \frac{1}{
       \exp\!\bigl(\tfrac{|\Phi|-\mu}{\beta}\bigr)+1
     }
     \;=\;
     \frac{
       \exp\!\bigl[-(|\Phi|-\mu)/\beta\bigr]
     }{
       1+\exp\!\bigl[-(|\Phi|-\mu)/\beta\bigr]
     }.

  PyRth evaluates this logistic expression in a numerically stable
  form.

  Fermi-Dirac parameters

  * :math:`\mu`  – frequency magnitude at which the gain is one half,
  * :math:`\beta` – positive slope scale (small :math:`\beta` ⇒ sharper edge).

.. _the-finite-cosine-windows:

How the cosine windows taper to the cutoff
------------------------------------------

``blackman_nuttall`` and ``blackman_harris`` also provide four-term
tapers. To evaluate them, put :math:`d=|\Phi|/\Phi_{\rm edge}`, where
:math:`\Phi_{\rm edge}` is the largest in-band frequency magnitude.
For a grid with only the DC bin in band take :math:`d=0`. Within the
passband their gains have the form
:math:`F(d)=\sum_{m=0}^3 c_m\cos(m\pi d)`:

.. list-table::
   :header-rows: 1

   * - Window
     - :math:`c_0`
     - :math:`c_1`
     - :math:`c_2`
     - :math:`c_3`
   * - Blackman-Nuttall
     - 0.3635819
     - 0.4891775
     - 0.1365995
     - 0.0106411
   * - Blackman-Harris
     - 0.35875
     - 0.48829
     - 0.14128
     - 0.01168

At zero frequency all cosines equal one and the coefficients sum to
one. At the outermost in-band frequency their signs alternate, nearly
cancelling. The same distance convention gives the Hann window
:math:`(1+\cos(\pi d))/2` and its gain is exactly one half at
:math:`d=1/2`. Every bin beyond the chosen cutoff receives zero gain.

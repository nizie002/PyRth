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
frequency-domain *window* to attenuate such components. A stronger cutoff
suppresses more noise and can also remove detail needed to separate nearby
time constants. The inverse Fourier transform gives the estimated resistance
density on the log-time-constant axis. PyRth multiplies this density by
the grid spacing :math:`\Delta z` to obtain the per-bin resistances in
K/W stored in ``time_spec``. This filtered estimate can contain negative
bins. When building the :ref:`passive Foster network <nid_foster_network>`,
PyRth retains bin resistances of at least :math:`10^{-10}` K/W after any
configured interpolation. A spectrum plot and the resulting passive
reconstruction can therefore differ.

**Padding**

Because the FFT assumes circular convolution, the sampled log-time slope is
**zero-padded at both ends** according to ``pad_factor_pre`` and
``pad_factor_after`` (the defaults add about 1% at each end). Padding helps
reduce wrap-around artefacts.

Which kernel enters the division? On the padded log-time grid PyRth
samples :math:`w_z(z)=\exp(z-e^z)`. It rolls this array so the first
grid point at or above :math:`z=0` occupies slot zero, the slot for zero
lag in a circular sum. If the grid lies entirely below zero, the roll is
one complete turn. The transform is multiplied by the spacing
:math:`\Delta z`. At zero Fourier frequency every phase equals one, so
the divisor there is especially easy to check:

.. math::

   W(0)=\Delta z\sum_k w_z(z_k).

This is the *sampled* area of the kernel. Its ideal value of one follows
by integrating over the whole log-time axis. For example, an unpadded
grid starting at :math:`10^{-4}` s with 250 log-time samples spaced
:math:`\Delta z=\ln(100)/250` apart ends one spacing short of
:math:`10^{-2}` s. It covers only the early tail of this kernel.
Its sampled area is about 0.00976. Before the frequency window is
applied, division multiplies the zero-frequency component of the slope
by about 102. For a noiseless 1 K/W branch with :math:`\tau=1` ms,
the sampled slope area on this grid is 0.90562 K/W. With a Hann window
of unit gain at zero frequency the raw Fourier bin sum is 92.79 K/W.
Summing the bins reads out exactly that zero-frequency component.
This large error already follows from the kernel sampling on this
short window. Padding or changing the grid changes the sampled kernel.
The :ref:`Bayesian FFT <bayesian_fft_update>` constructs its kernel
from sample-to-bin *lag differences* and uses it for two products.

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

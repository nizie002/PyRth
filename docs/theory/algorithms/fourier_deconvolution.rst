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

From convolution to division
----------------------------

The convolution that links the **log-time slope** :math:`h(z)=t\,dZ_\mathrm{th}/dt` to the
*logarithmic time-constant spectrum* :math:`R(\zeta)`

.. math::

   h(z)\;=\;\bigl(R \;\ast\; w_z\bigr)(z)
        \;=\;\int_{-\infty}^{\infty}
               R(\zeta)\,
               e^{\,z-\zeta-\exp(z-\zeta)}
               \,\mathrm{d}\zeta           

turns into a **simple product** in the Fourier domain:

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
K/W stored in ``time_spec``. These can be used directly in
:ref:`nid_foster_network`.

**Padding**

Because the FFT assumes circular convolution, the sampled log-time slope is
**zero-padded at both ends** according to ``pad_factor_pre`` and
``pad_factor_after`` (the defaults add about 1% at each end). Padding helps
reduce wrap-around artefacts.

.. _nid_freq_windows:

Frequency-domain windows
------------------------
Let the filtered spectrum be

.. math::

   V_\text{filtered}(\Phi)
     \;=\;
   V'(\Phi)\,F(\Phi),

with the window

.. math::

   F(\Phi)=
   \begin{cases}
     0,                       & |\Phi|>\Phi_c,\\
     F_\text{window}(\Phi),   & |\Phi|\le\Phi_c,
   \end{cases}

where :math:`\Phi_c` is the cut-off.  Below are the most common window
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

  Parameters

  * :math:`\mu`  – frequency magnitude at which the gain is one half,
  * :math:`\beta` – positive slope scale (small :math:`\beta` ⇒ sharper edge).


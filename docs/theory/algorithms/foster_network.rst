.. _nid_foster_network:

From Spectrum to Foster Network
===============================
How high does each part of the step eventually rise, and how quickly does
it get there? A Foster branch describes both. Its resistance
:math:`R_i` is the final height in K/W. Its time constant
:math:`\tau_i=R_i C_i` fixes the rate of the rise. Once these are known,
division gives :math:`C_i=\tau_i/R_i`. For instance, a 1 K/W branch
with a time constant of 3 s has a capacitance of 3 J/K. See the
:ref:`two-branch example <two_branch_step>` for the resulting step.

**From a spectrum bin to a branch**

A direct Foster fit already gives each branch resistance in K/W. A
sampled spectrum can instead give a density :math:`r_i` in K/W per unit
of natural-log time constant. Multiply that density by the bin width
once to estimate its resistance. For example, a density of 5 across a
0.2-wide bin gives :math:`R_i=1` K/W. If the bin is centered at a time
constant of 3 s, the branch has :math:`C_i=3` J/K.

In symbols, with :math:`t_0=1\,\mathrm{s}` and
:math:`\zeta_i=\ln(\tau_i/t_0)`,

.. math::

   R_i \approx r_i\,\Delta\zeta_i,\qquad
   \tau_i=t_0 e^{\zeta_i},\qquad C_i=\tau_i/R_i \quad(R_i>0).

The :ref:`Bayesian <nid_bayes_deconv>` and
:ref:`Fourier <nid_fft_deconv>` paths apply the bin width before
storing ``time_spec``. The LASSO fit estimates the resistances directly.
In each case ``time_spec`` holds bin resistances in K/W.

.. _foster_spectrum_refinement:

Refining and filtering the spectrum
-----------------------------------

``timespec_interpolate_factor`` controls how many candidate time
constants enter Foster synthesis. The default of 1 uses the original
bins. When the rounded product of the bin count and the factor exceeds
the original count, PyRth uses the following steps for a deconvolved
spectrum.

#. Create a finer, equally spaced log-time-constant grid with the
   original first and last log-time constants.
#. Linearly interpolate the stored resistances onto that grid and set
   negative interpolated values to zero.
#. Scale all the new values by the same factor. Divide the sum of the
   positive original resistances by the sum of the nonnegative
   interpolated resistances. This step requires a positive interpolated
   sum and preserves the positive resistance total before filtering.

For example, start with resistances of 2, -1 and 1 K/W at log-time
constants of -1, 0 and 1. Refining to five points gives interpolated
values of 2, 0.5, -1, 0 and 1 K/W. Setting the negative value to zero
leaves 3.5 K/W. The positive original bins summed to 3 K/W, so PyRth
multiplies by :math:`3/3.5=6/7`. The refined positive branches have
resistances of :math:`12/7`, :math:`3/7` and :math:`6/7` K/W at
log-time constants of -1, -0.5 and 1. Their 3 K/W total sets the
steady-state step height. Moving resistance to different time constants
changes the shape of the rise.

With or without refinement, PyRth keeps bins of at least
:math:`10^{-10}` K/W, then assigns each retained bin a resistance
:math:`R_i` and a capacitance :math:`C_i=\tau_i/R_i`. Discarding small
positive bins can reduce the total. The retained values and coordinates
are available as ``crop_time_spec`` and ``crop_log_time``. The
``ridge``, ``bounded_refit`` and ``compact_foster`` modes use their fitted
time constants and apply the same resistance cutoff.

The :ref:`adaptive Foster <adaptive_foster>` and :ref:`direct Cauer
<direct_cauer>` fits retain every positive branch of the fitted network.
They skip grid refinement and the bin cutoff. A small resistance can
carry a large initial slope when its time constant is short. For a fitted
line or ladder, the original sections supply the structure function.
The equivalent poles serve prediction and spectral analysis.

Reconstructing a step from the spectrum
---------------------------------------

For the Fourier, Bayesian and both LASSO routes,
``save_back_impedance=True`` produces a diagnostic from the original
``time_spec``. PyRth samples the log-time slope kernel
:math:`w_z(z)=\exp(z-e^z)` at the grid spacing over approximately -7
to 7, convolves it with the original resistances and aligns the result
with the peak of the sampled kernel. The resulting
``back_imp_deriv`` is a sum of shifted kernels. Trapezoidal integration
on the log-time grid gives ``back_imp``, starting at zero at the first
grid point. The standard result's ``predict_step`` evaluates the
analytical step of the retained Foster branches. Interpolation, the bin
cutoff and negative Fourier bins can therefore make the backward
diagnostic differ from the passive Foster response.

Building the Laplace-domain impedance
-------------------------------------

.. list-table::
   :widths: 50 50
   :header-rows: 0
   :class: borderless

   * - .. figure:: /_static/parallel_rc_element.png
        :alt: Parallel RC element
        :width: 200px
        :align: center

        *Parallel RC element*

     - .. figure:: /_static/two_parallel_rc_elements.png
        :alt: Two parallel RC elements connected in series
        :width: 600px
        :align: center

        *Two parallel RC elements connected in series*

A single parallel RC branch driven in series has

.. math::

   Z_i(s)=\frac{R_i}{1+R_iC_i s}.

Because the branches are stacked **in series**, the input impedance of the
Foster ladder is the *sum* of the individual impedances:

.. math::
   :label: foster_sum

   Z(s)=\sum_{i=1}^{n}\frac{R_i}{1+R_iC_i s}.

Equation :eq:`foster_sum` is simply the partial-fraction form produced by
the pole–zero representation (§“Lumped element RC lines”).  Adding another branch adds one term to the running impedance sum.

#. start with :math:`Z^{(1)}(s)=Z_1(s)`;
#. for *k* = 2 … *n*: :math:`Z^{(k)}(s)=Z^{(k-1)}(s)+Z_k(s)`.


**Pole–zero representation**

First combine any branches with exactly the same time constant. Their
denominators are identical, so their resistances add. Two 1 K/W branches
with :math:`\tau=1` s give :math:`1/(1+s)+1/(1+s)=2/(1+s)` when
:math:`s` is expressed in inverse seconds. There is one pole and no
finite zero. Let :math:`n` now count the distinct time constants with
positive resistance. Bringing the sum in :eq:`foster_sum` to a common
denominator gives :math:`n` linear factors below. Each numerator term
contains the other :math:`n-1` factors. Their leading coefficients are
positive, so the numerator has degree :math:`n-1`. Factoring it gives

.. math::

   Z(s)
   \;=\;
   R_{\infty}\;
   \frac{\bigl(1+s/\sigma_{z,1}\bigr)
         \bigl(1+s/\sigma_{z,2}\bigr)\dotsm
         \bigl(1+s/\sigma_{z,n-1}\bigr)}
        {\bigl(1+s/\sigma_{p,1}\bigr)
         \bigl(1+s/\sigma_{p,2}\bigr)\dotsm
         \bigl(1+s/\sigma_{p,n}\bigr)},
   \qquad
   R_{\infty}=\sum_{i=1}^{n}R_i.

* **Poles**  
  Each distinct time constant gives a pole at :math:`-\sigma_{p,i}` with rate

  .. math::

     \sigma_{p,i}=\frac{1}{\tau_i}
                 =\frac{1}{R_iC_i},

  The rates are positive for passive RC branches.

* **Zeros**  
  The finite zeros :math:`-\sigma_{z,k}` lie between adjacent distinct poles and
  can be located directly from the sum in :eq:`foster_sum`. Between two
  poles on the real axis each term has a negative slope,
  :math:`-R_i\tau_i/(1+s\tau_i)^2`. Starting just to the right of one
  pole, the sum falls from positive infinity to negative infinity just
  to the left of the next. It crosses zero exactly once there. With
  positive branch resistances the resulting
  :math:`Z(s)` is a **positive-real** function, hence physically admissible
  for a passive one-port.

* **Low- and high-frequency limits**

  .. math::

     Z(0)=R_{\infty},
     \qquad
     Z(\infty)=0,

  The infinity in :math:`R_\infty` refers to **elapsed time**: the step
  eventually reaches the sum of all the branch heights. A steady input
  corresponds to :math:`s=0`, where each term :math:`R_i/(1+s\tau_i)`
  reduces to :math:`R_i`. At large positive :math:`s`, which probes
  very short times, every term instead tends to zero.

Pole spacing describes modal time scales. Even one uniform diffusion line
has many poles. Identifying material boundaries requires independent
information about the heat path.

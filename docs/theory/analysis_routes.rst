From a measured step to an equivalent network
=============================================

Which network does the fit determine first? A fit to step heights or an
inversion of the log-time slope can yield a Foster spectrum. A converter
then constructs the Cauer ladder. A direct fit to a ladder starts at the
other end. PyRth keeps that ladder for the structure function and derives
its equivalent Foster spectrum for prediction.

.. list-table:: From readings to an equivalent network
   :header-rows: 1
   :widths: 23 43 34

   * - Starting quantity
     - Calculation
     - Result
   * - Supplied impedance, temperature, voltage or T3Ster readings
     - :ref:`Input calibration <nid_input_calibration>` and
       :ref:`log-time coordinates <nid_logarithmic_time>`
     - Elapsed time in seconds and a step in K/W
   * - Measured step
     - The default :ref:`dense ridge <dense_ridge_fit>` fits passive heights.
       It :ref:`selects a penalty from the noise <ridge_penalty_selection>`
       unless you fix its value. You can also give weakly observed branches
       larger penalties. :ref:`Bounded refit <bounded_free_total_refit>`
       adjusts occupied bands and total resistance. :ref:`Compact Foster
       <compact_foster_fit>` fits a small network with movable time constants.
       :doc:`Positive LASSO <algorithms/lasso_deconvolution>` can set heights
       to zero.
     - Branch resistances and time constants, which predict the level and slope
   * - Measured step, with a choice of model
     - :ref:`Poles or line <poles_or_line>` compares movable poles with
       uniform, two-section and :ref:`tapered <tapered_line>` diffusion lines.
     - A Foster network or a discretized line and its equivalent spectrum
   * - Measured step, with a spatial model
     - :ref:`Direct Cauer fitting <direct_cauer>` adjusts the total resistance
       and the heat capacity per unit resistance.
     - A positive ladder and its equivalent Foster spectrum
   * - Measured step, for an inverse that uses the slope
     - :ref:`LOWESS/SURE <nid_lowess>` fits local lines by default.
       :ref:`Covariance-aware LOWESS <covariance_lowess_fit>` estimates
       correlated noise. :ref:`Integrated splines <monotone_spline_fit>`
       fit a nonnegative slope through its integral.
     - Smoothed level and slope per unit of natural-log time
   * - Log-time slope
     - :ref:`Bayesian inversion <nid_bayes_deconv>` predicts the slope and
       redistributes the observed signal. The :ref:`FFT Bayesian update
       <bayesian_fft_update>` accelerates that iteration.
       :ref:`Fourier inversion <nid_fft_deconv>` divides by the kernel and
       applies a frequency window.
     - Spectrum on the log-time-constant grid. Bayesian-weighted
       :doc:`adaptive LASSO <algorithms/lasso_deconvolution>` can
       use this Bayesian spectrum to weight a final fit to the measured step.
   * - :ref:`Foster resistances and capacitances <nid_foster_network>`
     - :ref:`Polynomial division <worked_cauer_conversion>`,
       :ref:`Lanczos <nid_lanczos>`, :ref:`de Boor-Golub <nid_boor_golub>`,
       :ref:`Khatwani <nid_khatwani>` or :ref:`Sobhy <nid_sobhy>`.
       The last two share a :ref:`continued-fraction conversion <J-fraction>`.
     - Cauer rungs with the same terminal impedance. Their running totals
       give the :ref:`structure functions <structure_functions>`.

.. list-table:: Using or checking the resulting model
   :header-rows: 1
   :widths: 26 74

   * - Question
     - Calculation
   * - What step would a known heat path produce?
     - :ref:`Simulate uniform RC-line sections <theoretical_rc_line>` from their resistances and capacitances.
   * - Can a shorter distributed model reproduce a measured step?
     - :ref:`Powell or COBYLA <impedance_fit_optimizers>` evaluates trial
       models through their spectra. :ref:`Trust-region fitting <direct_step_fit>`
       predicts the step and its sensitivities directly.
   * - How sensitive is the result to the assumed noise?
     - :ref:`Bootstrap <bootstrap_uncertainty>` generates and refits replica
       steps. :ref:`Comparison metrics <comparison_metrics>` measure errors
       against a known reference, and the :ref:`measured benchmark
       <public_standard_step_benchmark>` checks held-out step readings.
   * - How much will the temperature rise under another power history?
     - :ref:`Temperature prediction <nid_power_prediction>` combines power
       in W with the fitted impulse response per second.

For the physical background, sections 1.4 and 1.5 of Nils J. Ziegeler's
2022 dissertation connect lumped RC networks to thermal measurements.
Section 1.6 derives the classical inverse methods and Foster-to-Cauer
conversion. Sections 2.1.2--2.1.5 cover window selection, deconvolution
and reconstruction on a finite record, and section 2.2 develops the
optimization objectives. The worked examples here also cover the newer
positive ridge fits, derivative estimators and FFT Bayesian backend.
`Thermal Equivalence Networks for Analysis of Transient Thermography
<https://doi.org/10.25819/ubsi/10172>`_

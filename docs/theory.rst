Theory
======

Start with the two-branch example to see what a thermal step can tell you.
If you already have a measurement or a fitted network, go directly to the
calculation you want to understand.

.. _two-branch-step:
.. _how-a-power-step-becomes-a-curve:
.. _what-can-we-recover-from-the-curve:
.. _where-the-algorithms-enter:

From a power step to a model
----------------------------

.. toctree::
   :maxdepth: 1

   A worked example: the RC step, two branches and what two readings can identify <theory/thermal_step>
   Choosing an analysis route: direct step fits, slope-based inversion and model checks <theory/analysis_routes>
   Method choices and research evidence for structure, slope and prediction <theory/method_evidence>
   Thermal impedance: calibration, log time, impulse response, spectra and temperature prediction <theory/nid_overview>

Fitting the step and estimating its time scales
-----------------------------------------------

.. toctree::
   :maxdepth: 1

   Passive ridge, penalty selection, compact Foster fits, covariance-aware LOWESS and monotone splines <theory/algorithms/step_estimators>
   theory/algorithms/adaptive_foster
   theory/algorithms/direct_cauer
   Differentiation: local line fits, LOWESS bandwidth and the SURE score <theory/algorithms/differentiation>
   Bayesian deconvolution: one update by hand, the FFT implementation and iteration count <theory/algorithms/bayesian_deconvolution>
   Fourier deconvolution: kernel sampling, padding, noise amplification and frequency windows <theory/algorithms/fourier_deconvolution>
   Positive and adaptive LASSO: resistance selection, Bayesian weights and cross-validation <theory/algorithms/lasso_deconvolution>

From a spectrum to a Cauer ladder
---------------------------------

.. toctree::
   :maxdepth: 1

   Building the Foster network: bin resistance, time constants, poles and zeros <theory/algorithms/foster_network>
   Polynomial long division: extract two Cauer rungs by hand <theory/algorithms/polynomial_long_division>
   Continued fractions: converting a J-fraction to a Cauer ladder <theory/algorithms/J-fraction>
   Khatwani: Markov parameters and the triangular table <theory/algorithms/khatwani_method>
   Sobhy: building the table from impedance polynomials <theory/algorithms/sobhy_method>
   De Boor-Golub: orthogonal polynomials and the three-term recurrence <theory/algorithms/de_boor_golub>
   Classical Lanczos, reorthogonalization and the rotations used by PyRth <theory/algorithms/lanczos>

Using and checking the network
------------------------------

.. toctree::
   :maxdepth: 1

   Structure functions: cumulative resistance and capacitance in uniform and nonuniform models <theory/structure_functions>
   Distributed RC lines: simulation, Powell, COBYLA, trust-region fitting, bootstrap and comparison <theory/optimization_techniques>
   Measured step benchmark: prediction in withheld time bands <theory/algorithms/standard_step_benchmark>
   Known-network benchmark: generating a clean step and scoring fitted spectra and structures <theory/algorithms/synthetic_step_benchmark>
   Six physical cases for comparing standard-step fits <theory/algorithms/six_case_benchmark>
   Converter benchmark: impedance accuracy, runtime, precision and differential structure functions <theory/algorithms/foster_to_cauer_benchmark>

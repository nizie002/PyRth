Check the fitted step and time constants
=========================================

The reconstruction misses the readings
----------------------------------------

Use the ``model`` returned by a full standard fit. Evaluate its response
at the original times so that a change in plotting grid cannot move the
comparison. This check prints the largest discrepancy and its sign.

.. code-block:: python

   import numpy as np

   fitted, slope = model.predict_step(model.time)
   error = fitted - model.impedance
   i = np.argmax(np.abs(error))
   print("Time (s)", model.time[i])
   print("Fit minus reading (K/W)", error[i])

If differences build up towards the end, check whether the recording
ever approaches a steady level. A slow contribution can remain uncertain
even with a small average error. If most differences occur near the
start, check the timing, baseline and any extrapolated samples first.

For Bayesian, Fourier and LASSO fits, ``200_back_impedance.csv`` is a
separate check. PyRth reconstructs it from the original spectrum by
integrating a slope starting at zero on the calculation grid.
``predict_step`` evaluates the retained network. The curves can differ
when the first measurement already has appreciable impedance or when
the spectrum changes during :ref:`filtering <foster_spectrum_refinement>`.

The spectrum has many peaks or disappears
------------------------------------------

Compare the cumulative resistance in ``210_sum_time_spec.csv`` across
repeat recordings. Nearby time constants can trade resistance while
giving almost identical steps. A peak that splits between runs provides
weak evidence for two separate heat paths.

If PyRth reports an empty spectrum after filtering, it could not retain
a usable resistance. Check the :doc:`input scale and sign
<impedance_calculation>` and the :doc:`slope <derivation>`. A nearly
flat record may contain too little change to resolve a time constant.

The calculation takes too long
-------------------------------

Compare two runs in the same Python process because the first can
include compilation. Use ``perf_eval=True`` and call ``save_figures()``
to see the time spent in each stage. If you only need the fitted step
and spectrum, set ``calc_struc=False``. For Bayesian fits, ``bay_steps``
sets the number of updates. Reducing it changes the estimate, so check
the reconstruction and spectrum again. See :ref:`nid_bayes_deconv`.

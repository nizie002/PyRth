Check an optimized model
=========================

The fit cannot start
----------------------

When you pass an existing ``model`` to ``optimization_module``, it needs a
complete recording, spectrum and structure function. A conversion-only
run with ``only_make_z=True`` or a fit with ``calc_struc=False`` leaves
parts of that input missing. Repeat the standard fit with both the
spectrum and structure enabled.

If you exclude early samples with ``opt_use_extrapolate=False``, check
that ``lower_fit_limit`` is in seconds and leaves enough measurements
to fit. The fit starts at the first time at or above that limit.

The solver stops early
-----------------------

If ``fit`` is the result of ``evaluation.optimization_module(...)``,
read the solver's explanation before interpreting the section values.

.. code-block:: python

   result = fit.optimization_result
   print("Converged", result.success)
   print("Reason for stopping", result.message)
   print("Section resistances (K/W)", fit.fin_res_diff)
   print("Section heat capacities (J/K)", fit.fin_cap_diff)

With ``opt_method="trf"``, reaching ``opt_max_nfev`` can still return a
model. Check ``result.nfev`` for the number of evaluations. If the limit
was reached, repeat with a larger budget and check whether the section
values stabilize. This setting applies only to the direct fit. If the
warning concerns the upper bound on total resistance, first check whether
the recording was long enough to show the final temperature.

The section values depend on the starting model
------------------------------------------------

Keep the recording, number of sections (``opt_model_layers``) and solver
fixed. Compare the default ``struc_init_method="optimal_fit"``, which
approximates the initial structure, with ``"x_sampling"``, which samples
that structure along the resistance axis. Compare the fitted impedance
curves (``fit.theo_impedance`` at ``np.exp(fit.theo_log_time)`` seconds)
as well as the section values. If very different sections fit equally
well, try fewer sections and report which features remain stable.
A successful stop alone cannot establish a unique physical layer count.

See :ref:`three-stage-pipeline` for the starting models and
:ref:`direct_step_fit` for the direct solver.

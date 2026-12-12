Python reference
================

Create an ``Evaluation`` to keep related analyses together. Each call to
``standard_module`` returns the result for one trace. Settings carry over
between calls on the same evaluation. Start a new evaluation to return
to the defaults. See :ref:`first_steps` for a runnable example.

Reading a standard fit
----------------------

With the usual full analysis, the returned object provides these values.

.. list-table::
   :header-rows: 1

   * - Question
     - Read from ``model``
   * - Which samples entered the fit?
     - ``time`` (s) and ``impedance`` (K/W)
   * - Which method ran?
     - ``selected_deconv_mode``, for example ``poles_or_line``
   * - Which physical model did it select?
     - ``step_fit_choice``, for example ``tapered_diffusion_line``.
       See :ref:`the four possible choices <poles_or_line>`.
   * - Where did the structure come from?
     - ``structure_source`` gives ``direct`` for a fitted line or ladder,
       or the converter name for a fitted spectrum.
   * - How much does a fitted line widen or narrow?
     - ``taper_radius_ratio`` gives outlet radius divided by inlet radius
       for a :ref:`tapered line <tapered_line>`. Otherwise it is ``None``.
   * - What is the predicted response?
     - ``predict_step(times)`` returns impedance and slope against natural log time, both in K/W
   * - How closely did the model match the input?
     - ``reconstruction_rmse`` (root mean square difference in K/W)
   * - What is the final resistance?
     - ``total_resistance`` (K/W)
   * - What are the Foster contributions?
     - ``np.exp(model.crop_log_time)`` (s) paired with ``therm_resist_fost`` (K/W)
   * - What does each ladder section add?
     - ``cau_res`` (K/W) and ``cau_cap`` (J/K)
   * - What are the running totals?
     - ``int_cau_res`` (K/W) and ``int_cau_cap`` (J/K)

Run an analysis
---------------

.. autoclass:: PyRth.Evaluation
   :noindex:
   :no-members:
   :no-undoc-members:
   :no-special-members:

.. automethod:: PyRth.Evaluation.standard_module
.. automethod:: PyRth.Evaluation.standard_module_set
.. automethod:: PyRth.Evaluation.bootstrap_module
.. automethod:: PyRth.Evaluation.optimization_module
.. automethod:: PyRth.Evaluation.theoretical_module
.. automethod:: PyRth.Evaluation.comparison_module
.. automethod:: PyRth.Evaluation.temperature_prediction_module

Save results
------------

.. automethod:: PyRth.Evaluation.save_as_csv
.. automethod:: PyRth.Evaluation.save_figures
.. automethod:: PyRth.Evaluation.save_all

.. _default-configuration-label:

Parameter defaults
------------------

Supply settings in the same dictionary as your data. For example,
``"look_at_network": True`` selects the four-panel network figure for
``save_figures()``. A figure needs the corresponding calculation to have
run. The two lists below are alphabetical within each group.

.. include:: _autogen_eval_param_table.rst

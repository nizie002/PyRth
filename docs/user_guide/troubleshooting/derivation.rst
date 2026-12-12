Check the slope of the step
============================

The curve has different units from a temperature rate
-----------------------------------------------------

PyRth measures the change in impedance as time increases by a factor.
The plotted slope is :math:`dZ/ d\ln t = t\,dZ/dt`. At 2 s a rise of
0.5 K/W per second gives a plotted slope of 1 K/W. When comparing with
a slope per second, divide the plotted value by the elapsed time in
seconds. See :ref:`nid_derivation` for the calculation.

The slope changes sign or differs between files
------------------------------------------------

* Read ``110_derivative.csv`` for the signed slope. The logarithm in
  ``120_bz_log_derivative.csv`` uses its magnitude. A missing value there
  can mean the slope is zero.
* With Bayesian inversion the first slope estimate comes from smoothing
  the readings. The slope returned by ``model.predict_step(model.time)``
  as its second array comes from the fitted network. These two estimates
  can differ, particularly near the ends of the recording. Compare them
  at matching times. The default ridge method obtains the slope directly
  from its fitted response.
* A persistent fall in impedance warrants a
  :doc:`check of the input <impedance_calculation>`. A small isolated
  reversal in a local slope can come from noise.

A peak moves when the smoothing changes
----------------------------------------

For ``deconv_mode="bayesian"`` with ``derivative_method="lowess_sure"``,
check the noise estimate. Despite its name, ``expected_var`` takes the
**standard deviation** in K/W. For noise with a standard deviation of
2 mK/W use ``expected_var=0.002``. The minimum number of readings in a
local fit is controlled by ``lowess_minimum_support``. A wider window
can smooth away a real bend. Check whether a suspected peak survives
on repeat recordings before assigning it physical meaning.
See :ref:`nid_lowess` for how the window is selected.

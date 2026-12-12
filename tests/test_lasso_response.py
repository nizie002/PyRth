import numpy as np

from PyRth import Evaluation


def test_plain_lasso_publishes_analytic_derivative_on_its_response_grid():
    time = np.geomspace(2e-6, 8.0, 257)
    tau = np.array([3e-4, .21])
    mass = np.array([.7, 1.2])
    impedance = -np.expm1(-time[:, None] / tau) @ mass
    fit = Evaluation().standard_module({
        "data": np.column_stack((time, impedance)),
        "deconv_mode": "lasso",
        "log_time_size": 19,
        "lasso_alpha": 2e-5,
        "calc_struc": False,
    })

    # Differentiate the fitted zero-origin spectrum, including endpoint queries.
    ratio = np.exp(fit.response_log_time[:, None] - fit.log_time_pad)
    expected = (ratio * np.exp(-ratio)) @ fit.time_spec
    np.testing.assert_array_equal(fit.response_log_time, fit.log_time_pad)
    np.testing.assert_allclose(fit.imp_deriv_interp, expected, rtol=2e-13, atol=1e-14)

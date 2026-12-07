"""Known-network check for the reference used to score passive ridge."""

import numpy as np


def test_synthetic_ladder_matches_independent_state_space_step():
    from scipy.linalg import expm
    from benchmarks.standard_step.ridge_reference import ladder, response

    r = np.array([.15, .55, .4])
    c = np.array([.07, .3, 1.6])
    g = 1/r
    conductance = np.array([[g[0], -g[0], 0.],
                            [-g[0], g[0]+g[1], -g[1]],
                            [0., -g[1], g[1]+g[2]]])
    source = np.array([1., 0., 0.])
    steady = np.linalg.solve(conductance, source)
    t = np.geomspace(1e-5, 5., 25)
    expected = [(steady-expm(-(conductance/c[:, None])*step)@steady)[0] for step in t]
    tau, amplitudes = ladder(r, c)
    step, _ = response(t, tau, amplitudes)
    np.testing.assert_allclose(step, expected, rtol=3e-11, atol=1e-13)

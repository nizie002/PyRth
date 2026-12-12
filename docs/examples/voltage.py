"""Convert a simulated cooling voltage into impedance, then fit a network."""
import numpy as np
from PyRth import Evaluation

# First row at switch-off. The remaining times are positive.
time = np.r_[0.0, np.geomspace(0.001, 30.0, 240)]
temperature = 25.0 + 4.0 * np.exp(-time / 3.0)
voltage = 0.600 - 0.002 * temperature

evaluation = Evaluation()
model = evaluation.standard_module({
    "input_mode": "volt",
    "data": np.column_stack((time, voltage)),
    "calib": np.array([[25.0, 0.550], [50.0, 0.500]]),
    "kfac_fit_deg": 1,
    "power_step": 2.0,
    "is_heating": False,
    "extrapolate": False,
    "temp_0_avg_range": (0, 1),
    "data_cut_lower": 1,
    "label": "cooling",
})

print(f"Final recorded impedance = {model.impedance[-1]:.3f} K/W")

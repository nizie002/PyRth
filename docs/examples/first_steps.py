"""Fit a known thermal step with two time constants. Requires PyRth 2.0."""
import numpy as np
from PyRth import Evaluation

time = np.geomspace(0.01, 30.0, 240)  # seconds
fast = 1 - np.exp(-time / 1.0)
slow = 1 - np.exp(-time / 3.0)
impedance = fast + slow  # K/W

evaluation = Evaluation()
model = evaluation.standard_module({
    "data": np.column_stack((time, impedance)),
    "input_mode": "impedance",
    "deconv_mode": "poles_or_line",
    "look_at_network": True,
    "output_dir": "results",
    "label": "two_times",
})

level, slope = model.predict_step(np.array([1.0]))
print("Selected model", model.step_fit_choice)
print(f"Impedance after one second = {level[0]:.3f} K/W")
print(f"Log-time slope there = {slope[0]:.3f} K/W")
print(f"Total thermal resistance = {model.total_resistance:.3f} K/W")
print("Time constants (s)", np.exp(model.crop_log_time).round(3))
print("Cumulative resistance (K/W)", model.int_cau_res.round(3))
print("Cumulative heat capacity (J/K)", model.int_cau_cap.round(3))

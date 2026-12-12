"""Choose between movable Foster poles and three continuous diffusion lines."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from . import Float64Array as Array
from .diffusion_lines import fit_lines, line_network, line_prediction
from .movable_poles import fit_movable_poles
from .network import IdentifiedNetwork
from .response import check_trace, foster_response


def fit_poles_or_line(time: ArrayLike, impedance: ArrayLike) -> IdentifiedNetwork:
    """Choose the lowest penalized native-step residual and return a passive network."""
    t = np.asarray(time, dtype=float)
    z = np.asarray(impedance, dtype=float)
    check_trace(t, z, 16)
    if t[0] <= 0:
        raise ValueError("Poles or line fitting requires positive timestamps.")
    scale = float(np.median(z[-max(4, len(t) // 25):]))
    if scale <= 0:
        raise ValueError("Poles or line fitting requires a positive terminal impedance scale.")
    poles = fit_movable_poles(t, z)
    relative_time, y = t / t[-1], z / scale
    lines = fit_lines(relative_time, y)
    evaluations = poles.evaluations + sum(line.nfev for line in lines.values())
    n = len(t)

    def score(residual: Array, count: int) -> float:
        mse = float(residual @ residual) / n
        return float(n * np.log(max(mse, 1e-30)) + count * np.log(n))

    step, _ = foster_response(np.log(t), np.log(poles.tau), poles.mass)
    scores = {poles.choice: score(step / scale - y, 2 * len(poles.tau))}
    for name, line in lines.items():
        value = score(line.fun, len(line.x))
        if value < min(scores.values()) + np.log(n):
            # Remove interpolation error before a line can win the comparison.
            prediction = line_prediction(name, np.log(relative_time), line.x)
            value = score(prediction - y, len(line.x))
        scores[name] = value

    choice = min(scores, key=scores.__getitem__)
    if choice == poles.choice:
        return replace(poles, evaluations=evaluations)
    return line_network(choice, lines[choice], scale, t[-1], evaluations)

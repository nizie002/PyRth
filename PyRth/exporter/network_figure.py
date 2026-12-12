"""Plot the measured step and three views of the same fitted thermal network."""

import numpy as np
from matplotlib.figure import Figure

from .transient_base_fig import StructureFigure


def capacity_segments(resistance, capacity):
    """Sample straight physical segments before taking the plotting logarithm.

    Connecting only the endpoints on a log axis implies exponential growth
    within each section. Space intermediate points in log C and use the
    corresponding fractions of the resistance interval. Retain all vertices.
    """
    r, c = np.asarray(resistance), np.asarray(capacity)
    if len(c) < 2 or np.any(c <= 0):
        return r, c
    # Subdivide only the large changes. A dense ladder stays inexpensive.
    large = np.flatnonzero(np.diff(np.log(c)) > .10)
    if not large.size:
        return r, c
    fractions = np.arange(1, 41)[:, None] / 41
    y = np.exp(np.log(c[large]) + fractions * np.diff(np.log(c))[large])
    x = r[large] + (y - c[large]) / np.diff(c)[large] * np.diff(r)[large]
    indices = np.repeat(large + 1, len(fractions))
    return np.insert(r, indices, x.T.ravel()), np.insert(c, indices, y.T.ravel())


def cumulative_spectrum(tau, mass, bounds):
    """Staircase coordinates, including the zero and total resistance levels."""
    order = np.argsort(tau)
    total = np.cumsum(mass[order])
    return np.r_[bounds[0], tau[order], bounds[1]], np.r_[0., total, total[-1]]


def fit_description(model):
    """Name the physical model actually returned by the solver."""
    choice = model.step_fit_choice
    if choice == "tapered_diffusion_line":
        return f"tapered diffusion line, outlet/inlet radius = {model.taper_radius_ratio:.4g}"
    if choice == "ridge":
        weighted = "weighted " if model.ridge_observability_weighted else ""
        return f"{weighted}ridge, penalty {model.ridge_penalty:g}"
    if choice in {"bayesian", "fourier", "adaptive_lasso"}:
        derivative = {
            "lowess_sure": "LOWESS/SURE",
            "covariance_lowess": "covariance LOWESS",
            "monotone_spline": "monotone spline",
        }[model.selected_derivative_method]
        if choice == "fourier":
            return f"{derivative} + {model.filter_name} filter"
        suffix = " + adaptive LASSO" if choice == "adaptive_lasso" else ""
        return f"{derivative} + {model.bay_steps:,} Bayesian updates{suffix}"
    return {
        "lasso": "LASSO",
        "movable_foster_poles": "movable Foster poles",
        "uniform_diffusion_line": "uniform diffusion line",
        "two_section_diffusion_line": "two-section diffusion line",
        "smooth_cauer": "smooth heat capacity per resistance",
        "generalized_cauer": "smooth profile with abrupt changes",
        "bounded_refit": "Foster bands fitted within the recorded duration",
        "compact_foster": "compact Foster network",
    }.get(choice, str(choice).replace("_", " "))


class NetworkFigure(StructureFigure):
    """Four views of a standard identification, sharing one color per fit."""

    def _create_fig_ax(self):
        fig = Figure(figsize=(12, 8), layout="constrained")
        self.panels = fig.subplots(2, 2).ravel()
        return fig, self.panels[0]

    def setup_axes(self):
        for axis, title, x, y in zip(self.panels, [
            "Thermal step", "Rate of rise on a log time axis",
            "Foster spectrum", "Cauer structure function",
        ], ["Time (s)", "Time (s)", "Time constant (s)", "Cumulative resistance (K/W)"], [
            "Thermal impedance (K/W)", r"$dZ_{\mathrm{th}}/d\ln t$ (K/W)",
            "Cumulative resistance (K/W)", "Cumulative heat capacity (J/K)",
        ], strict=True):
            axis.set(title=title, xlabel=x, ylabel=y)
            axis.grid(alpha=.22)
        for axis in self.panels[:3]:
            axis.set_xscale("log")
        self.panels[3].set_yscale("log")

    def plot_module_data(self, module):
        step, slope, spectrum, structure = self.panels
        color = self.next_color()
        style = dict(color=color, ls=("-", "--", "-.", ":")[(self.num_calls - 1) % 4], lw=1.8)
        # Display the network, even if the input to inversion was a local slope.
        # A padded inversion grid may extend beyond both observations.
        t = np.geomspace(module.time[0], module.time[-1], max(250, module.log_time_size))
        level, derivative = module.predict_step(t)
        step.plot(module.time, module.impedance, ".", ms=3, alpha=.35, color=color, zorder=1)
        label = f"{module.label}   |   {fit_description(module)}   |   total R = {module.total_resistance:.5g} K/W"
        if module.step_fit_converged is not None and not module.step_fit_converged:
            label += "   |   evaluation limit"
        step.plot(t, level, label=label, **style)
        slope.plot(t, derivative, **style)
        tau = np.exp(module.crop_log_time)
        limits = (min(tau.min(), t[0]) * .8, max(tau.max(), t[-1]) * 1.25)
        spectrum.step(*cumulative_spectrum(tau, module.therm_resist_fost, limits), where="post", **style)
        structure.plot(*capacity_segments(module.int_cau_res, module.int_cau_cap), **style)
        structure.plot(module.int_cau_res, module.int_cau_cap, "o", ms=3, color=color)

    def add_legend(self):
        self.fig.set_figheight(8 + .26 * self.num_calls)
        self.fig.legend(loc="outside lower center", fontsize=10,
                        title="Dots show input samples and ladder points. Lines show the fitted networks.")

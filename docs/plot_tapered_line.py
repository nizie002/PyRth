"""Rebuild the figure in the tapered-line guide with python docs/plot_tapered_line.py."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def draw():
    length = np.linspace(0, 1, 501)
    radius = 1 + length
    resistance = 2 * length / radius
    capacity = (radius**3 - 1) / 7
    blue, red, ink = "#126291", "#ab410e", "#173049"
    figure = Figure(figsize=(13, 4.25), layout="constrained")
    path, totals, structure = figure.subplots(1, 3)
    for axis, title in zip((path, totals, structure), (
        "1   Heat spreads out", "2   Add up each quantity", "3   Plot capacity against resistance"
    ), strict=True):
        axis.set_title(title, fontsize=12, color=ink, loc="left", weight="bold", pad=15)
    path.set(xlim=(-.13, 1.14), ylim=(-2.6, 2.6))
    path.axis("off")
    path.fill_between(length, -radius, radius, color="#e2eff7")
    path.fill_between(length[:251], -radius[:251], radius[:251], color="#add2e6")
    for x in (0., .5, 1.):
        path.plot([x, x], [-1-x, 1+x], color=ink, ls="--" if x == .5 else "-")
    for sign in (-1, 1):
        path.plot(length, radius * sign, color=ink)
    path.annotate("Heat flow", xy=(.88, 0), xytext=(.12, 0), va="center", color=ink,
                  arrowprops=dict(arrowstyle="->", color=ink, lw=2))
    path.text(0, 1.18, "Source", ha="center", color=ink)
    path.text(1, 2.18, "Sink", ha="center", color=ink)
    path.text(0, -1.32, "Radius 1", ha="center", color=ink)
    path.text(1, -2.35, "Radius 2", ha="center", color=ink)
    path.text(.5, -1.87, "Halfway", ha="center", color=ink)
    for axis in (totals, structure):
        axis.set(xlim=(0, 1), ylim=(0, 1))
        axis.set_xticks([0., .25, .5, .75, 1.])
        axis.set_yticks([0., .25, .5, .75, 1.])
        axis.grid(alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    totals.axvline(.5, color=ink, lw=1, ls="--")
    for y, label, color in [(resistance, "Resistance", blue), (capacity, "Heat capacity", red)]:
        totals.plot(length, y, color=color, lw=2.5, label=label)
        totals.plot(.5, y[250], "o", color=color)
        totals.annotate(f"{y[250]:.1%}", (.5, y[250]), xytext=(7, -13), textcoords="offset points", color=color)
    totals.set(xlabel="Fraction of path length", ylabel="Fraction of total")
    totals.legend(loc="upper left", frameon=False)
    structure.plot(length, length, "--", color="#6a737c", label="Uniform line")
    structure.plot(resistance, capacity, color=ink, lw=2.5, label="Widening line")
    structure.plot(resistance[250], capacity[250], "o", color=ink)
    structure.annotate("Halfway", xy=(2/3, 19/56), xytext=(.19, .49),
                       arrowprops=dict(arrowstyle="->", color=ink), color=ink)
    structure.set(xlabel="Fraction of total resistance", ylabel="Fraction of total heat capacity")
    structure.legend(loc="upper left", frameon=False)
    figure.savefig(Path(__file__).parent / "_static" / "tapered-line.png", dpi=160)


if __name__ == "__main__":
    draw()

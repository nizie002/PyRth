"""One score page per physical family, with identical comparison inputs."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, StrMethodFormatter


# Column order is shared by the six plots and the high-noise table.
_METRICS = (
    ("m_s", r"Cauer structure error $m_S$ (K/W)", "Cauer (K/W)"),
    ("m_r", r"Foster spectrum error $m_R$ (K/W)", "Foster (K/W)"),
    ("absolute_r_error_percent", "Absolute total resistance error (%)", "Total R (%)"),
    ("clean_step_rms_percent", "Step error against clean truth (%)", "Step (%)"),
    ("derivative_rms_percent", "Log-time derivative error (%)", "Derivative (%)"),
    ("fit_seconds", "Fit and conversion time (s)", "Time (s)"),
)
_INK = "#193345"
_MUTED = "#486276"


def _summarize(rows, methods):
    """Match by observation within a family, counting shared controls only once."""
    inputs = defaultdict(dict)
    for row in rows:
        key = row["noise_percent"], row["input_id"]
        inputs[key][row["method"]] = row

    levels = sorted({level for level, _ in inputs})
    samples = defaultdict(list)
    failures = defaultdict(int)
    limits = defaultdict(int)
    paired = defaultdict(int)
    for (level, _), group in inputs.items():
        valid = all(
            group[m]["status"] != "failed" and all(
                group[m].get(key) is not None and np.isfinite(group[m][key])
                for key, _, _ in _METRICS[:-1]
            ) for m in methods
        )
        paired[level] += int(valid)
        for method in methods:
            row = group[method]
            failures[method] += row["status"] == "failed"
            limits[method] += row["status"] == "iteration_limit"
            for key, _, _ in _METRICS:
                if valid or key == "fit_seconds":
                    samples[method, key, level].append(row[key])

    medians, tails = {}, {}
    for method in methods:
        for key, _, _ in _METRICS:
            groups = [samples[method, key, level] for level in levels]
            medians[method, key] = [np.median(g) if g else np.nan for g in groups]
            tails[method, key] = np.percentile(groups[-1], [10, 90]) if groups[-1] else None
    return levels, medians, tails, paired, len(inputs), failures, limits


def _range_text(bounds):
    if bounds is None:
        return "-"
    low, high = (f"{value:.3g}" for value in bounds)
    return low if low == high else f"{low} \u2013 {high}"


def _axes_style(axis, key, levels):
    axis.set_xticks(range(len(levels)), ["Clean" if v == 0 else f"{v:g}" for v in levels])
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce5eb")
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, labelsize=9, colors=_MUTED, pad=5)
    # Retain exact zeros while making small errors visible beside large ones.
    if key.endswith("_percent") or key == "fit_seconds":
        top = max(axis.get_ylim()[1], .01)
        axis.set_yscale("symlog", linthresh=.01, linscale=.75)
        ticks = np.r_[0., 10. ** np.arange(-2, np.floor(np.log10(top)) + 1)]
        if top >= 3 * ticks[-1]:
            ticks = np.r_[ticks, 3 * ticks[-1]]
        axis.set_yticks(ticks)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_ylim(0, top * 1.15)
    else:
        axis.set_ylim(bottom=0)


def _page(tier, title, rows, methods, styles):
    levels, medians, tails, paired, count, failures, limits = _summarize(rows, methods)
    fig = Figure(figsize=(15, 10.6), facecolor="white")
    fig.text(.045, .949, title, size=21, weight="bold", color=_INK)
    fig.text(.963, .954, f"{tier.capitalize()} tier   /   Distinct inputs per method   {count:,}",
             ha="right", size=12, color=_MUTED)
    fig.text(.045, .913, "Median by noise level. Lower is better. "
             "Noise is the standard deviation as a percentage of true total resistance.",
             size=11, color=_MUTED)
    grid = fig.add_gridspec(2, 3, left=.048, right=.965, bottom=.435, top=.855, hspace=.55, wspace=.20)
    for index, (key, heading, _) in enumerate(_METRICS):
        axis = fig.add_subplot(grid[index // 3, index % 3])
        axis.set_title(heading, loc="left", size=12, color=_INK, weight="bold", pad=10)
        for method in methods:
            _, color, style, marker = styles[method]
            axis.plot(medians[method, key], color=color, ls=style, marker=marker, lw=1.6,
                      markersize=5, markeredgecolor="white", markeredgewidth=.4, clip_on=False)
        _axes_style(axis, key, levels)

    # The table doubles as a legend, keeping the six plots free of labels.
    table = fig.add_axes([.045, .095, .92, .273])
    table.set_axis_off()
    table.set_xlim(0, 1)
    table.set_ylim(0, len(methods) + 2)
    fig.text(.045, .371, f"10th to 90th percentiles at {levels[-1]:g}% noise",
             size=13, weight="bold", color=_INK)
    fig.text(.965, .371, f"Matched inputs for errors at this level   {paired[levels[-1]]:,}",
             ha="right", size=10, color=_MUTED)
    centers = np.linspace(.29, .83, 6)
    headers = [label for _, _, label in _METRICS] + ["Failed", "At limit"]
    positions = [*centers, .915, .975]
    table.text(.005, len(methods) + .55, "Method", weight="bold", size=10, color=_INK)
    for x, header in zip(positions, headers, strict=True):
        table.text(x, len(methods) + .55, header, ha="center", weight="bold", size=10, color=_INK)
    for i, method in enumerate(methods):
        y = len(methods) - i - .5
        if not i % 2:
            table.axhspan(y - .5, y + .5, color="#f0f5f8")
        label, color, style, marker = styles[method]
        table.plot([.005, .020, .035], [y] * 3, color=color, ls=style, marker=marker,
                   markevery=[1], lw=1.8)
        table.text(.045, y, label, size=10, va="center", color=_INK)
        values = [_range_text(tails[method, key]) for key, _, _ in _METRICS]
        for x, value in zip(positions, [*values, failures[method], limits[method]], strict=True):
            table.text(x, y, value, ha="center", va="center", size=9, color=_INK)

    fig.text(.045, .065, f"Errors use {sum(paired.values()):,} of {count:,} distinct inputs with scores "
             "from every method. Times include failed attempts. Failure and limit counts span all levels. "
             "Fits at the limit keep their scores.", size=9.5, color=_MUTED)
    fig.text(.045, .04, "Step and derivative errors are root mean squares divided by true total resistance. "
             "Percentage and time axes are linear up to 0.01, then logarithmic. "
             "Equal bounds show one value. A dash means no score.", size=9.5, color=_MUTED)
    return fig


def write_focus_review(out: Path, tier: str, rows: list[dict], methods: list[str]) -> None:
    """Write the same family pages as standalone images and one PDF."""
    from .six_case_review import FAMILY_TITLES, STYLES

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    folder = out / "focus"
    folder.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "focus-scores.pdf") as pdf:
        for family, group in grouped.items():
            fig = _page(tier, FAMILY_TITLES[family], group, methods, STYLES)
            fig.savefig(folder / f"{family}-scores.png", dpi=135)
            pdf.savefig(fig)
            fig.clear()

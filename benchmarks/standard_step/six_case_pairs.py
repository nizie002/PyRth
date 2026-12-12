"""Show how well each method recovers the change between two physical systems."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


_FEATURE = {
    "split": "Cumulative Foster resistance across the fast time constants",
    "relocate": "Cumulative Foster resistance across the fast time constants",
    "weak": "Cumulative Foster resistance around the middle time constant",
    "line_interface": "Log cumulative Cauer capacitance from 5% to 95% of the true resistance",
    "terminal": "Total thermal resistance",
}
_INK = "#152f41"
_MUTED = "#41596b"
_SHADE = LinearSegmentedColormap.from_list("change_error", ["#a6dfd0", "#f4f6f7", "#ffc798"])


def _number(error):
    if error is None:
        return "-"
    if error == 0:
        return "0"
    if error < .01:
        return "<0.01"
    if error >= 100:
        return f"{error:.3g}"
    return f"{error:.2f}"


def _method_row(rows, levels):
    """Summarize individual pair scores, including returned fits at their limit."""
    errors = defaultdict(list)
    counts = defaultdict(int)
    correct = limits = 0
    for row in rows:
        level = row["noise_percent"]
        counts[level] += 1
        limits += "iteration_limit" in (row["side_0_fit_status"], row["side_1_fit_status"])
        error = row["relative_change_shape_error"]
        if row["pair_status"] == "ok" and error is not None and np.isfinite(error):
            errors[level].append(error)
            correct += row["direction_correct"]

    cells = []
    for level in levels:
        values = errors[level]
        median = float(np.median(values)) if values else None
        partial = 0 < len(values) < counts[level]
        cells.append((median, partial))
    valid = [e for values in errors.values() for e in values]
    summary = (f"{correct}/{len(valid)}" if valid else "-", str(len(rows) - len(valid)),
               str(limits), _number(max(valid, default=None)))
    return cells, summary


def _page(tier, family, rows, methods, title, styles):
    strengths = sorted({row["strength_mkw"] for row in rows})
    levels = sorted({row["noise_percent"] for row in rows})
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["strength_mkw"], row["method"]].append(row)

    requests = Counter((r["strength_mkw"], r["method"], r["noise_percent"]) for r in rows)

    def sample_size(clean):
        counts = [n for (_, _, level), n in requests.items() if (level == 0) == clean]
        if not counts:
            return "0"
        return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"

    # Work in inches so labels keep their size with different method rosters.
    height = 3.46 + len(strengths) * (.63 + .27 * len(methods))
    fig = Figure(figsize=(14, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 14), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, value, size=10, *, bold=False, center=False, color=_INK):
        ax.text(x, y, value, fontsize=size, color=color, va="center",
                ha="center" if center else "left", weight="bold" if bold else "normal")

    text(.32, .32, title, 19, bold=True)
    text(11.9, .32, f"{tier.capitalize()} tier", 12, color=_MUTED)
    text(.33, .71, f"{_FEATURE[family]}. "
         "Compare the difference between the two fitted systems with the true difference.", 10.5)
    text(.33, 1.05, "Relative change error", 12, bold=True)
    text(2.94, 1.05, "Divide the size of the error by the size of the true change. Smaller is better.", 11)
    for x, error, label in ((.33, 0., "0    Exact recovery"), (3.5, 1., "1    Error as large as the true change"),
                            (8.58, 2., "2    Error from an exact reversal, for example")):
        ax.add_patch(Rectangle((x, 1.27), .28, .2, color=_SHADE(error / 2)))
        text(x + .39, 1.37, label)

    y = 1.87
    cell_width = 6.56 / len(levels)
    summary_x = (10.62, 11.59, 12.51, 13.36)
    for strength in strengths:
        text(.33, y, f"{strength:g} mK/W clean step difference", 11, bold=True)
        text(3.55, y, "Median error by noise level (% of true total resistance)", 10, bold=True)
        text(10.13, y, "All pairs including clean", 10, bold=True)
        y += .27
        text(.33, y, "Method", color=_MUTED)
        for i, level in enumerate(levels):
            text(3.55 + (i + .5) * cell_width, y, "Clean" if level == 0 else f"{level:.2f}%",
                 center=True, color=_MUTED)
        for x, label in zip(summary_x, ("Direction", "Missing", "At limit", "Worst"), strict=True):
            text(x, y, label, center=True, color=_MUTED)
        for method in methods:
            y += .27
            label, color, *_ = styles[method]
            ax.add_patch(Rectangle((.33, y - .09), .055, .18, color=color))
            text(.46, y, label, 10)
            cells, summary = _method_row(grouped[strength, method], levels)
            for i, (error, partial) in enumerate(cells):
                x = 3.55 + i * cell_width
                shade = "#e3e5e9" if error is None else _SHADE(min(1., error / 2))
                ax.add_patch(Rectangle((x, y - .128), cell_width - .015, .255, fc=shade))
                text(x + cell_width / 2, y, _number(error) + ("*" if partial else ""), center=True)
            for x, value in zip(summary_x, summary, strict=True):
                text(x, y, value, center=True)
        y += .36

    notes = [
        "The clean difference is the root mean square gap between the two noiseless steps. Noise is one standard deviation.",
        f"Requested pairs per cell   |   Clean   {sample_size(True)}     Each noise level   {sample_size(False)}"
        "      The medians describe the scored pairs. They give no uncertainty bounds.",
        "A dash means no score. An asterisk marks partial results. Shading stops at 2. "
        "Worst is the largest individual error before taking medians.",
        "Direction counts how many scored pairs point the right way (positive gain), "
        "even when the size of the change is wrong.",
        "Missing counts unscored pairs. At limit counts pairs where either fit reached its iteration limit. "
        "Returned scores remain included.",
    ]
    for i, note in enumerate(notes):
        text(.33, y + .02 + i * .25, note, color=_MUTED)
    return fig


def write_pair_review(out: Path, tier: str, pairs: list[dict], methods: list[str]) -> None:
    """Write one comparison page and matching image per paired family present."""
    from .six_case_review import FAMILY_TITLES, STYLES

    families = defaultdict(list)
    for row in pairs:
        families[row["family"]].append(row)
    if not families:
        return
    focus = out / "focus"
    focus.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "paired-changes.pdf") as pdf:
        for family, rows in families.items():
            fig = _page(tier, family, rows, methods, FAMILY_TITLES[family], STYLES)
            pdf.savefig(fig)
            fig.savefig(focus / f"{family}-changes.png", dpi=150)
            fig.clear()

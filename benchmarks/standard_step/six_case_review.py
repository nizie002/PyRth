"""Family and noise curves and matched physical examples for six-case tier reviews."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


FAMILY_TITLES = {
    "ordinary": "Ordinary ladder", "split": "One versus two fast modes",
    "relocate": "Relocated fast modes", "weak": "Weak middle mode",
    "line_interface": "Diffusion-line interface", "terminal": "Terminal resistance change",
    "graded": "Smooth graded ladder",
    "stack": "Straight stack", "early": "Source spreading", "deep": "Buried spreading",
    "return_path": "Spread then constrict", "geometry": "Fixed material, wider exit",
    "uniform": "Uniform slab", "wide": "Widening slab", "narrow": "Constricting slab",
    "abrupt": "Abrupt material change",
    **{f"matched{s}": f"Matched taper at {s} mK/W" for s in (1, 3, 9)},
    **{f"{direction}_{site}": f"Density {direction} at {site}% of R"
       for site in (20, 50, 75) for direction in ("down", "up")},
}
STYLES = {
    "ridge": ("Adaptive ridge", "#2467a0", "--", "o"),
    "bounded_refit": ("Bounded free-total refit", "#bd5610", "-", "^"),
    "lowess_sure": ("LOWESS/SURE + Bayesian", "#16755a", "-.", "s"),
    "covariance_lowess": ("Covariance LOWESS + Bayesian", "#7355a6", ":", "D"),
    "monotone_spline": ("Monotone spline + Bayesian", "#846100", "--", "v"),
    "fourier": ("LOWESS/SURE + Hann", "#325359", "-", "X"),
    "poles_or_line": ("Poles or line", "#b21f51", "-", "p"),
    "smooth_cauer": ("Smooth Cauer", "#007f99", "--", "P"),
    "generalized_cauer": ("Generalized Cauer", "#6632a8", "-.", "*"),
}
METRICS = (
    ("m_s", "Cumulative Cauer error", r"$m_S$ (K/W)"),
    ("m_r", "Cumulative Foster error", r"$m_R$ (K/W)"),
    ("absolute_r_error_percent", "Absolute total resistance error", "Absolute error (%)"),
    ("signed_r_error_percent", "Signed total resistance error", "Signed error (%)"),
    ("fit_seconds", "Fit and conversion time", "Median seconds per trace"),
)


def method_caption(rows):
    methods = {r["method"] for r in rows}
    notes = []
    if "ridge" in methods:
        notes.append("Ridge fits nonnegative Foster resistances to the supplied step.")
    if "bounded_refit" in methods:
        notes.append("Bounded refit moves occupied bands and refits total R with poles up to the final time.")
    if "poles_or_line" in methods:
        notes.append("Poles or line compares movable Foster poles with three diffusion lines.")
    if methods & {"smooth_cauer", "generalized_cauer"}:
        notes.append("Direct Cauer fits a smooth density. Generalized Cauer also tests jumps.")
    if methods & {"lowess_sure", "fourier"}:
        notes.append("LOWESS/SURE selects a local span with at least 12 samples per fit.")
    if "covariance_lowess" in methods:
        notes.append("Covariance LOWESS accounts for correlated noise in the local slope.")
    if "monotone_spline" in methods:
        notes.append("The monotone spline fits a nonnegative slope through its integral.")
    if "fourier" in methods:
        notes.append("Fourier inversion applies a Hann window with cutoff 0.60.")
    steps = {r["bay_steps"] for r in rows if r["bay_steps"] is not None}
    if steps:
        count, = steps
        notes.append(f"Slope inversion uses {count:,} Bayesian updates for the Bayesian methods.")
    notes.append("Direct fits keep their ladders. Lanczos converts Foster fits. Settings are in design.json.")
    return "\n".join(notes)


def _selected(tier, rows):
    """Fixed ordinary example, signed paired extremes, and an actual failure or limit."""
    by_input = defaultdict(dict)
    for row in rows:
        by_input[row["input_id"]][row["method"]] = row
    examples = {}

    def add(key, reason):
        examples.setdefault(key, []).append(reason)

    for row in rows:
        if (row["family"] in {"ordinary", "graded", "stack", "uniform"} and int(row["background"]) == 0
                and row["noise_percent"] == .5 and row["draw"] == 0):
            add(row["input_id"], "Fixed control at 0.50% noise")
            break
    # Same physical contrast across methods, selected independently of scores.
    for row in rows:
        if (row.get("strength_mkw") == 3 and row.get("side") == 1 and row["background"] == 0
                and row["noise_percent"] == .5 and row["draw"] == 0 and row["input_id"] not in examples):
            add(row["input_id"], "Changed member of the 3 mK/W pair at 0.50% noise")
    for row in rows:
        if (row["family"] in {"wide", "narrow", "abrupt"} and row["background"] == 0
                and row["noise_percent"] == .5 and row["draw"] == 0 and row["input_id"] not in examples):
            add(row["input_id"], "Same background and noise level as the uniform slab control")
    if not examples and rows:
        add(rows[0]["input_id"], "First available observation")
    methods = {row["method"] for row in rows}
    reference = "ridge" if "ridge" in methods else rows[0]["method"]
    for candidate in ("bounded_refit", "poles_or_line", "smooth_cauer", "generalized_cauer"):
        if candidate not in methods or candidate == reference:
            continue
        deltas = []
        for key, paired in by_input.items():
            trial, baseline = paired[candidate], paired[reference]
            if trial["noise_percent"] > 0 and all(
                r["status"] != "failed" and r.get("m_s") is not None and np.isfinite(r["m_s"])
                for r in (trial, baseline)
            ):
                deltas.append((trial["m_s"] - baseline["m_s"], key))
        if not deltas:
            continue
        comparison = f"from {STYLES[reference][0]} to {STYLES[candidate][0]}"
        best, worst = min(deltas), max(deltas)
        if best[0] < 0 and tier != "quick":
            add(best[1], f"Largest reduction in Cauer error {comparison}")
        if worst[0] > 0:
            add(worst[1], f"Largest increase in Cauer error {comparison}")
    for status, reason in (("failed", "Returned failure"), ("iteration_limit", "Fit at evaluation limit")):
        row = next((r for r in rows if r["status"] == status), None)
        if row:
            add(row["input_id"], reason)
    return examples


def select_examples(tier, rows):
    return tuple(_selected(tier, rows))


def _family_plots(out, rows, methods):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"], row["method"], row["noise_percent"]].append(row)
    levels = sorted({row["noise_percent"] for row in rows})
    families = list(dict.fromkeys(row["family"] for row in rows))
    plots = (len(families) + 2) // 3
    caption = method_caption(rows)
    header = .25 + .16 * ((len(methods) + 2) // 3)
    footer = .27 + .085 * len(caption.splitlines())
    with PdfPages(out / "family-noise.pdf") as pdf:
        for field, title, unit in METRICS:
            fig = Figure(figsize=(13, 2.8 * (header + plots + footer)), layout="constrained")
            grid = fig.add_gridspec(plots + 2, 3, height_ratios=[header, *([1] * plots), footer])
            head = fig.add_subplot(grid[0, :])
            head.axis("off")
            head.text(0, .9, title, size=17, weight="bold", transform=head.transAxes)
            handles = [Line2D([], [], label=STYLES[m][0], color=STYLES[m][1],
                              ls=STYLES[m][2], marker=STYLES[m][3]) for m in methods]
            head.legend(handles=handles, loc="lower left", ncol=min(3, len(methods)), frameon=False)
            for i, family in enumerate(families):
                label = FAMILY_TITLES[family]
                axis = fig.add_subplot(grid[i // 3 + 1, i % 3])
                for method in methods:
                    _, color, style, marker = STYLES[method]
                    values = []
                    for level in levels:
                        data = [r[field] for r in grouped[family, method, level]
                                if (field != "fit_seconds" or not r["reused"])
                                and r.get(field) is not None and np.isfinite(r[field])]
                        reduce = np.median if field == "fit_seconds" else np.mean
                        values.append(reduce(data) if data else np.nan)
                    axis.plot(range(len(levels)), values, color=color, ls=style,
                              marker=marker, markersize=4)
                axis.set(title=label, ylabel=unit)
                axis.grid(alpha=.22)
                axis.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
                if i >= len(families) - 3:
                    axis.set_xlabel("Noise SD (% of true total resistance)")
            foot = fig.add_subplot(grid[-1, :])
            foot.axis("off")
            failed = sum(r["status"] == "failed" for r in rows)
            foot.text(0, .9, f"{len(rows):,} scored requests across methods, {failed} failed. "
                      "Zero noise is the clean control. Undefined errors have no plotted value.\n" + caption,
                      fontsize=9, va="top", transform=foot.transAxes)
            pdf.savefig(fig)

        fig = Figure(figsize=(10, 6), layout="constrained")
        axis = fig.subplots()
        for method in methods:
            valid = [r for r in rows if r["method"] == method and not r["reused"] and r.get("m_s") is not None
                     and np.isfinite(r["m_s"]) and r["fit_seconds"] > 0]
            if valid:
                label, color, _, marker = STYLES[method]
                times = [r["fit_seconds"] for r in valid]
                errors = [r["m_s"] for r in valid]
                axis.scatter(times, errors, color=color, marker=marker, s=12, alpha=.12,
                             linewidths=0, rasterized=True)
                axis.scatter(np.median(times), np.median(errors), label=label, color=color,
                             s=85, marker=marker, edgecolor="white")
        axis.set(xscale="log", xlabel="Fit and conversion time (seconds per trace)",
                 ylabel="Published Cauer error (K/W)",
                 title="Runtime versus structure accuracy on distinct fits")
        axis.grid(alpha=.22)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(title="Large markers show medians")
        pdf.savefig(fig)


def _four_panels(axes, curve, label, color, style, width, spectrum_bounds):
    ax_z, ax_g, ax_f, ax_c = axes
    line = dict(label=label, color=color, linestyle=style, linewidth=width)
    ax_z.plot(curve.time, curve.step, **line)
    ax_g.plot(curve.time, curve.derivative, **line)
    order = np.argsort(curve.tau)
    knots = np.r_[spectrum_bounds[0], curve.tau[order], spectrum_bounds[1]]
    mass = np.r_[0., np.cumsum(curve.mass[order]), np.sum(curve.mass)]
    ax_f.step(knots, mass, where="post", **line)
    # A straight segment in physical C is curved on the logarithmic display.
    r = np.r_[0., np.cumsum(curve.resistance)]
    c = np.r_[0., np.cumsum(curve.capacitance)]
    # Sample inside each physical segment to preserve narrow transitions.
    fraction = np.r_[0., np.geomspace(1e-8, 1., 40)]
    x = r[:-1, None] + np.diff(r)[:, None] * fraction
    y = c[:-1, None] + np.diff(c)[:, None] * fraction
    positive = y > 0
    ax_c.plot(x[positive], y[positive], **line)


def write_review(out, tier, rows, cases, observations, fits):
    """Write reusable reports from the scored inputs and the returned model curves."""
    out = Path(out)
    methods = [m for m in STYLES if any(r["method"] == m for r in rows)]
    _family_plots(out, rows, methods)
    focus = out / "focus"
    focus.mkdir(exist_ok=True)
    with (PdfPages(out / "structure-examples.pdf") as pdf,
          PdfPages(out / "individual-resistances.pdf") as spectrum_pdf):
        for key, reasons in _selected(tier, rows).items():
            matched = {r["method"]: r for r in rows if r["input_id"] == key}
            row = next(iter(matched.values()))
            physical = cases[row["case_id"]]
            fig = Figure(figsize=(14, 8 + .34 * len(methods)), layout="constrained")
            grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, .35 + .075 * len(methods)))
            axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
            obs = observations[key]
            axes[0].plot(obs[:, 0], obs[:, 1], ".", color=".70", markersize=1,
                         rasterized=True, label="Supplied step", zorder=0)
            available = [physical] + [fits[key, m] for m in methods if fits.get((key, m)) is not None]
            bounds = (.8 * min(curve.tau.min() for curve in available),
                      1.25 * max(curve.tau.max() for curve in available))
            for method in methods:
                curve = fits.get((key, method))
                if curve is not None:
                    label, color, style, _ = STYLES[method]
                    _four_panels(axes, curve, label, color, style, 1.8, bounds)
            _four_panels(axes, physical, "Physical truth", "#171717", ":", 2, bounds)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
            axes[0].set(xscale="log", xlabel="Time (s)", ylabel="Thermal impedance (K/W)")
            axes[1].set(xscale="log", xlabel="Time (s)", ylabel="Log-time derivative (K/W)")
            axes[2].set(xscale="log", xlabel="Time constant (s)", ylabel="Cumulative Foster R (K/W)")
            axes[3].set(yscale="log", xlabel="Cumulative Cauer R (K/W)", ylabel="Cumulative C (J/K)")
            positive = np.cumsum(physical.capacitance)
            axes[3].set_ylim(positive[0] * .1, positive[-1] * 5)
            for axis in axes:
                axis.grid(alpha=.2)
            title = (f"{tier.capitalize()} | {FAMILY_TITLES[row['family']]} | "
                     f"{row['case_id']} | noise {row['noise_percent']:g}% | draw {row['draw']}")
            fig.suptitle(title + "\n" + "\n".join(reasons), fontsize=13)
            foot = fig.add_subplot(grid[2, :])
            foot.axis("off")
            _score_table(foot, methods, matched)
            pdf.savefig(fig)
            # Reuse the vector layout for the PNG at screen resolution.
            fig.set_layout_engine("none")
            name = f"{row['case_id']}-{row['noise_percent']:g}pct-draw{row['draw']}"
            fig.savefig(focus / f"{name}.png", dpi=135)
            spectrum_pdf.savefig(_individual_resistances(physical, methods, fits, key, title, bounds))


def _score_table(axis, methods, matched):
    """Align the same three errors and actual selection for each plotted fit."""
    headers = ("Method", "Cauer $m_S$", "Foster $m_R$", "Total R", "Status or choice")
    positions = (0., .23, .315, .39, .405)
    align = ("left", "right", "right", "right", "left")
    for x, ha, title in zip(positions, align, headers, strict=True):
        axis.text(x, 1, title, size=9, weight="bold", ha=ha, va="top")
    for i, method in enumerate(methods, 1):
        row = matched[method]
        status = row["status"].replace("_", " ")
        if status == "ok" and method in {"poles_or_line", "generalized_cauer"}:
            status = {
                "movable_foster_poles": "movable Foster poles",
                "uniform_diffusion_line": "uniform line",
                "two_section_diffusion_line": "two-section line",
                "tapered_diffusion_line": "tapered line",
                "smooth_cauer": "smooth ladder", "generalized_cauer": "ladder with jumps",
            }.get(row.get("step_fit_choice"), status)
        if status == "tapered line":
            status = f"taper, ratio {row['taper_radius_ratio']:.3g}"
        if status == "ok" and method == "ridge" and row.get("ridge_penalty") is not None:
            status = f"penalty {row['ridge_penalty']:g}"
        label, color, *_ = STYLES[method]
        values = [label]
        for field in ("m_s", "m_r", "signed_r_error_percent"):
            value = row.get(field)
            values.append("missing" if value is None or not np.isfinite(value) else f"{value:.4g}")
        values.append(status)
        for x, ha, text in zip(positions, align, values, strict=True):
            axis.text(x, 1 - .78 * i / (len(methods) + 1), text, size=9, ha=ha, va="top",
                      color=color if x == 0 else "#152f41")
    axis.text(0, .13, "Errors in K/W. Total R shows signed error in %.", va="top", fontsize=9)
    axis.text(.54, 1, method_caption(list(matched.values())) +
              "\nCauer view spans the reference range. Scores use the prescribed domains.",
              va="top", fontsize=8.5, linespacing=1.35)


def _individual_resistances(physical, methods, fits, key, title, bounds):
    """Show resistance per time constant with one common pair of axes."""
    entries = [("Physical truth", "#171717", physical)]
    entries.extend((STYLES[m][0], STYLES[m][1], fits.get((key, m))) for m in methods)
    nrows = (len(entries) + 1) // 2
    fig = Figure(figsize=(12, 1.65 + 2.25 * nrows), layout="constrained")
    axes = fig.subplots(nrows, 2, sharex=True, sharey=True, squeeze=False)
    for axis, (label, color, curve) in zip(axes.flat, entries):
        axis.set(xscale="log", xlim=bounds)
        axis.grid(alpha=.18)
        if curve is None:
            axis.set_title(f"{label} | no output")
            continue
        positive = curve.mass > 0
        tau, mass = curve.tau[positive], curve.mass[positive]
        axis.vlines(tau, 0, mass, color=color, lw=1.3)
        axis.plot(tau, mass, ".", color=color, ms=4)
        axis.set_title(f"{label} | {len(tau)} positive weights", fontsize=11)
    if len(entries) % 2:
        axes.flat[-1].set_visible(False)
        axes[-2, 1].tick_params(labelbottom=True)
    fig.suptitle(title, fontsize=13)
    fig.supylabel("Individual Foster resistance (K/W)", fontsize=11)
    fig.supxlabel("Time constant (s)\nEach stem gives one resistance. A broad band can divide the same total "
                  "among many smaller weights.\nCompare the cumulative steps and fit scores for this case "
                  "in structure-examples.pdf. Settings are in design.json.", fontsize=10)
    return fig

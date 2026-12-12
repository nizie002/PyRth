"""Run the matched-strength, six-case standard-step benchmark."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
import logging
from pathlib import Path
from platform import python_version
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from PyRth import Evaluation, transient_engine
from PyRth.identification.ridge import select_ridge_penalty

from .ridge_reference import MISSING, write
from .six_case_design import (
    FAMILIES, GENERATION_SEEDS, NATIVE_SAMPLES, NOISE_PERCENT,
    Curves, Network, array_digest, build_background, modal_response, observation, observation_labels,
)
from .six_case_scores import CAP_LIMIT, PORT_TOLERANCE, score_fit, score_pair
from .six_case_panels import DEVICES, PANELS, supplemental_cases

DEFAULT_METHODS = ("bounded_refit", "ridge", "lowess_sure")
METRICS = (
    "m_s", "m_r", "signed_r_error_percent", "absolute_r_error_percent",
    "fixed_cauer", "fixed_cauer_strict", "fixed_coverage",
    "clean_step_rms_percent", "derivative_rms_percent",
)
COMMON = dict(
    input_mode="impedance", extrapolate=False, struc_method="lanczos", precision=250,
    log_time_size=250, calc_struc=True, save_back_impedance=False, save_back_derivative=False,
    look_at_backwards_impedance=False, look_at_backwards_imp_deriv=False,
)
SETTINGS = {
    "poles_or_line": dict(deconv_mode="poles_or_line"),
    "smooth_cauer": dict(deconv_mode="smooth_cauer"),
    "generalized_cauer": dict(deconv_mode="generalized_cauer"),
    "bounded_refit": dict(deconv_mode="bounded_refit", ridge_observability_weighted=False),
    "ridge": dict(deconv_mode="ridge", ridge_penalty=None, ridge_observability_weighted=False),
    "fourier": dict(deconv_mode="fourier", derivative_method="lowess_sure", lowess_minimum_support=12,
                    filter_name="hann", filter_range=.60),
    "covariance_lowess": dict(deconv_mode="bayesian", derivative_method="covariance_lowess",
                             smooth_derivative_endpoints=False, bay_solver="fft"),
    "monotone_spline": dict(deconv_mode="bayesian", derivative_method="monotone_spline", bay_solver="fft"),
    "lowess_sure": dict(
        deconv_mode="bayesian", derivative_method="lowess_sure",
        lowess_minimum_support=12, bay_solver="fft",
    ),
}
METHODS = tuple(SETTINGS)
NUMERICAL_ERRORS = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Tier:
    name: str
    seed: int
    backgrounds: int
    draws: int
    target_seconds: int
    bay_steps: int


def get_tier(name, seed, backgrounds, bay_steps=None):
    if bay_steps is None:
        bay_steps = 1_000 if name == "quick" else 100_000
    if type(bay_steps) is not int or bay_steps < 1:
        raise ValueError("--bay-steps must be a positive integer.")
    if name == "qualification":
        if seed is None or seed < 0 or seed in GENERATION_SEEDS.values():
            raise ValueError("Qualification requires a fresh, explicit nonnegative --seed.")
        if backgrounds is None or backgrounds < 1:
            raise ValueError("Qualification requires a positive --backgrounds chosen before fitting.")
        return Tier(name, seed, backgrounds, 12, 7200, bay_steps)
    if seed is not None or backgrounds is not None:
        raise ValueError("--seed and --backgrounds apply only to qualification.")
    blocks, draws, seconds = {"quick": (1, 1, 60), "development": (8, 3, 900)}[name]
    return Tier(name, GENERATION_SEEDS[name], blocks, draws, seconds, bay_steps)


def truth_digest(case):
    return array_digest(case.time, case.step, case.derivative, case.tau, case.mass,
                        case.resistance, case.capacitance)


def method_options(method, bay_steps):
    options = SETTINGS[method].copy()
    if options["deconv_mode"] == "bayesian":
        options["bay_steps"] = bay_steps
    return options


def fit_one(data, method, bay_steps=1_000):
    """Call the public standard workflow using only the supplied thermal step."""
    options = dict(COMMON, **method_options(method, bay_steps))
    if options.get("derivative_method") == "lowess_sure":
        time, impedance = data.T
        noise_proxy = select_ridge_penalty(np.log(time), impedance).noise_fraction
        spread = float(np.ptp(impedance))
        options["expected_var"] = max(1e-10 * spread, noise_proxy * spread)
    return Evaluation().standard_module(dict(options, data=data))


def fit_physical_case(job, *, bay_steps=1_000):
    """Evaluate one distinct physical truth and its prespecified noisy observations."""
    case, seed, draws, method = job
    options = method_options(method, bay_steps)
    results = []
    for noise, draw in observation_labels(draws):
        data = observation(case, seed, noise, draw)
        input_id = array_digest(data)
        row = dict(
            input_id=input_id, method=method, noise_percent=noise, draw=draw,
            bay_steps=options.get("bay_steps"),
            status="failed", error="", fixed_cauer=MISSING, fixed_cauer_strict=MISSING,
            fixed_coverage=0., requested_log_time_size=COMMON["log_time_size"],
        )
        network = None
        fit_start = perf_counter()
        score_start = None
        try:
            run = fit_one(data, method, bay_steps)
            score_start = perf_counter()
            if not np.array_equal(run.time, case.time) or not np.array_equal(run.impedance, data[:, 1]):
                raise AssertionError("The workflow changed the supplied timestamps or impedance.")
            network = Network(np.exp(run.crop_log_time), np.asarray(run.therm_resist_fost),
                              np.asarray(run.cau_res), np.asarray(run.cau_cap))
            step, derivative = run.predict_step(case.time)
            curves = Curves(network.tau, network.mass, network.resistance, network.capacitance,
                            case.time, step, derivative)
            row.update(
                selected_deconv_mode=run.selected_deconv_mode,
                selected_derivative_method=run.selected_derivative_method,
                step_fit_choice=getattr(run, "step_fit_choice", None),
                taper_radius_ratio=run.taper_radius_ratio,
                step_fit_converged=getattr(run, "step_fit_converged", None),
                step_fit_evaluations=getattr(run, "step_fit_evaluations", None),
                structure_source=run.structure_source,
                candidate_foster=getattr(run, "step_fit_seed_grid_size", None) or len(run.time_spec),
                fitted_foster_before_cut=len(run.time_spec),
                step_offset=run.step_offset,
                ridge_penalty=run.ridge_penalty,
                noise_proxy_fraction=run.step_selection.noise_fraction if run.step_selection else None,
                sure_sigma=run.expected_var if options.get("derivative_method") == "lowess_sure" else None,
            )
            if run.step_offset != 0.:
                raise AssertionError("The step workflow must preserve the physical zero.")
            row.update(score_fit(case, data, curves))
            capped = row["step_fit_converged"] is not None and not row["step_fit_converged"]
            if method == "bounded_refit":
                if network.tau.max() > case.time[-1] * (1 + 1e-12):
                    raise AssertionError("A bounded-refit pole exceeded the acquisition end.")
                row["refit_evaluations"] = run.step_fit_evaluations
            row["status"] = "iteration_limit" if capped else "ok"
            if not capped:
                row["fixed_cauer_strict"] = row["fixed_cauer"]
        except NUMERICAL_ERRORS as error:
            row["error"] = f"{type(error).__name__}: {error}"
            network = None
        end = perf_counter()
        row["fit_seconds"] = (score_start if score_start is not None else end) - fit_start
        row["score_seconds"] = end - score_start if score_start is not None else 0.
        results.append((row, network))
    return case.case_id, results


def fit_worker_init():
    threadpool_limits(limits=1)
    logging.getLogger("PyRthLogger").setLevel(logging.WARNING)


def pair_results(cases, methods, draws, by_case):
    groups = defaultdict(list)
    for case in cases.values():
        if case.family != "ordinary":
            groups[case.background, case.family, case.strength_mkw].append(case)
    for (background, family, strength), sides in groups.items():
        first, second = sorted(sides, key=lambda case: case.side)
        truth = (first, second)
        for method in methods:
            for index, (noise, draw) in enumerate(observation_labels(draws)):
                a, b = [by_case[case.case_id, method][index] for case in truth]
                pair = score_pair(family, truth, (a[1], b[1]))
                strict = tuple(fit if row["status"] == "ok" else None for row, fit in (a, b))
                strict_pair = (pair if all(row["status"] != "iteration_limit" for row, _ in (a, b))
                               else score_pair(family, truth, strict))
                yield dict(
                    background=background, family=family, strength_mkw=strength, method=method,
                    noise_percent=noise, draw=draw, input_0=a[0]["input_id"], input_1=b[0]["input_id"],
                    side_0_fit_status=a[0]["status"], side_1_fit_status=b[0]["status"],
                    **pair, **{f"strict_{key}": strict_pair[key] for key in
                              ("pair_status", "pair_coverage", "gain", "relative_change_shape_error")},
                )


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, group in groups.items():
        statuses = Counter(row["status"] for row in group)
        summary = dict(zip(keys, key, strict=True))
        summary.update(rows=len(group), valid=statuses["ok"] + statuses["iteration_limit"],
                       failures=statuses["failed"], iteration_limits=statuses["iteration_limit"])
        for name in METRICS:
            values = [row[name] for row in group if row.get(name) is not None]
            summary[name] = float(np.mean(values)) if values else None
        yield summary


def summarize_families(rows):
    """Keep the noisy macro average balanced despite the repeated contrast labels."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], "clean" if row["noise_percent"] == 0. else "noisy"].append(row)
    for (method, regime), group in groups.items():
        summary = dict(method=method, noise_regime=regime, strata=len(group))
        for name in ("rows", "valid", "failures", "iteration_limits"):
            summary[name] = sum(row[name] for row in group)
        for name in METRICS:
            values = [row[name] for row in group if row[name] is not None]
            summary[name] = float(np.mean(values)) if values else None
        yield summary


def make_review(out, tier, rows, cases, by_case):
    from .six_case_review import select_examples, write_review

    selected = set(select_examples(tier.name, rows))
    observations, examples = {}, {}
    indices = {label: index for index, label in enumerate(observation_labels(tier.draws))}
    for row in rows:
        input_id, method = row["input_id"], row["method"]
        if input_id not in selected or (input_id, method) in examples:
            continue
        case = cases[row["case_id"]]
        noise, draw = row["noise_percent"], row["draw"]
        if input_id not in observations:
            data = observation(case, tier.seed, noise, draw)
            if array_digest(data) != input_id:
                raise AssertionError("The selected example did not reproduce its input hash.")
            observations[input_id] = data
        _, network = by_case[case.case_id, method][indices[noise, draw]]
        curve = None
        if network is not None:
            curve = Curves(network.tau, network.mass, network.resistance, network.capacitance,
                           case.time, *modal_response(network, case.time))
        examples[input_id, method] = curve
    write_review(out, tier.name, rows, cases, observations, examples)


def source_digest():
    root = Path(__file__).resolve().parents[2]
    sources = [*sorted((root / "PyRth").rglob("*.py")), *sorted((root / "PyRth").rglob("*.c")),
               *sorted(Path(__file__).resolve().parent.glob("six_case*.py")),
               Path(__file__).with_name("ridge_reference.py"), DEVICES]
    return {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in sources}


def runtime_environment():
    packages = ("numpy", "scipy", "numba", "gmpy2", "scikit-learn", "matplotlib", "threadpoolctl")
    environment = dict(
        python=python_version(),
        packages={name: version(name) for name in packages},
        native_threadpools=[
            {key: info[key] for key in ("prefix", "internal_api", "version", "architecture") if key in info}
            for info in threadpool_info()
        ],
        fftw_extension_sha256=None, fftw_library_version=None,
    )
    solve = transient_engine._solve_fftw
    if solve is not None:
        extension = Path(import_module(solve.__module__).__file__)
        environment["fftw_extension_sha256"] = sha256(extension.read_bytes()).hexdigest()
        try:
            library = ctypes.CDLL("libfftw3.so.3")
            symbol = ctypes.c_char.in_dll(library, "fftw_version")
            environment["fftw_library_version"] = ctypes.string_at(ctypes.addressof(symbol)).decode("ascii")
        except (OSError, ValueError):
            pass
    return environment


def output_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="ascii")


def run(out, tier, methods=DEFAULT_METHODS, workers=3, *, panel="six_case", focus=(), prepare=False, required_lock=None):
    """Build the frozen roster, run all requested arms and inspect matched results."""
    start = perf_counter()
    if workers < 1:
        raise ValueError("workers must be positive.")
    if tier.name == "qualification" and not prepare and required_lock is None:
        raise ValueError("Prepare the independent qualification design and supply its --lock before fitting.")
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("methods must be a nonempty selection of distinct benchmark methods.")

    if focus and (panel != "six_case" or tier.name == "qualification"):
        raise ValueError("Family selection is only available for quick and development six-case runs.")
    if len(set(focus)) != len(focus) or set(focus).difference(FAMILIES):
        raise ValueError("Choose distinct six-case families.")

    cases, effects = {}, []
    with threadpool_limits(limits=1):
        if panel == "six_case":
            for background in range(tier.backgrounds):
                block_cases, block_effects = build_background(tier.seed, background)
                if focus:
                    block_cases = [case for case in block_cases if case.family in focus]
                    block_effects = [e for e in block_effects if e["family"] in focus]
                cases.update((case.case_id, case) for case in block_cases)
                effects.extend(block_effects)
        else:
            block_cases, effects = supplemental_cases(panel, tier.name)
            cases = {case.case_id: case for case in block_cases}
    hashes = {case_id: truth_digest(case) for case_id, case in cases.items()}
    unique_cases = {}
    representatives = {}
    for case_id, case in cases.items():
        # Shared controls use the same noise seed and both model truth and clock.
        key = (case.background, case.family, case.side, hashes[case_id])
        reference = unique_cases.setdefault(key, case)
        representatives[case_id] = reference.case_id

    labels = observation_labels(tier.draws)
    input_hashes = {
        case.case_id: [array_digest(observation(case, tier.seed, noise, draw)) for noise, draw in labels]
        for case in unique_cases.values()
    }
    inputs = [
        dict(case_id=case_id, noise_percent=noise, draw=draw, input_id=input_id)
        for case_id, representative in representatives.items()
        for (noise, draw), input_id in zip(labels, input_hashes[representative], strict=True)
    ]
    lock = dict(
        panel=panel, focus=list(focus), tier=dict(asdict(tier), backgrounds=len({c.background for c in cases.values()})),
        requested_methods=list(methods), workers=workers, threads_per_worker=1,
        native_samples=NATIVE_SAMPLES, noise_percent=list(NOISE_PERCENT),
        strengths_mkw=sorted({c.strength_mkw for c in cases.values() if c.strength_mkw}), common_options=COMMON,
        method_options={method: method_options(method, tier.bay_steps) for method in methods},
        sure_sigma_rule="native log-time interpolation residual MAD, multiplier 1, floor 1e-10 * range",
        published_capacitance_limit=CAP_LIMIT, converter_relative_tolerance=PORT_TOLERANCE,
        logical_fits_per_method=len(cases) * len(labels),
        unique_fits_per_method=len(unique_cases) * len(labels), truth_sha256=hashes,
        ordered_inputs_sha256=sha256(json.dumps(inputs, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest(),
        sources=source_digest(),
        environment=runtime_environment(),
    )
    if required_lock is not None:
        with required_lock.open(encoding="ascii") as file:
            if json.load(file) != lock:
                raise ValueError("Prepared lock differs from the current design, environment or settings.")

    out.mkdir(parents=True, exist_ok=False)
    output_json(out / "design.json", lock)
    write(out / "cases.csv", [
        dict(case_id=c.case_id, background=c.background, family=c.family, strength_mkw=c.strength_mkw,
             side=c.side, total_resistance=c.total, native_samples=len(c.time), time_first_s=c.time[0],
             time_last_s=c.time[-1], representative=representatives[c.case_id], truth_sha256=hashes[c.case_id])
        for c in cases.values()
    ])
    write(out / "inputs.csv", inputs)
    write(out / "strengths.csv", effects)
    prepared_seconds = perf_counter() - start
    if prepare:
        return lock

    fit_case = partial(fit_physical_case, bay_steps=tier.bay_steps)
    by_case, timings = {}, {}
    for method in methods:
        clock = perf_counter()
        jobs = ((case, tier.seed, tier.draws, method) for case in unique_cases.values())
        if workers == 1:
            fit_worker_init()
            for case_id, results in map(fit_case, jobs):
                by_case[case_id, method] = results
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=fit_worker_init) as pool:
                for case_id, results in pool.map(fit_case, jobs):
                    by_case[case_id, method] = results
        unique_rows = [row for case in unique_cases.values() for row, _ in by_case[case.case_id, method]]
        fit_seconds = [row["fit_seconds"] for row in unique_rows]
        timings[method] = dict(
            wall_seconds=perf_counter() - clock, fits=len(unique_rows),
            failures=sum(row["status"] == "failed" for row in unique_rows),
            iteration_limits=sum(row["status"] == "iteration_limit" for row in unique_rows),
            fit_median_seconds=float(np.median(fit_seconds)), fit_p95_seconds=float(np.quantile(fit_seconds, .95)),
        )

    aggregate_start = perf_counter()
    rows = []
    for case in cases.values():
        representative = representatives[case.case_id]
        for method in methods:
            results = by_case[case.case_id, method] = by_case[representative, method]
            for (row, _), (noise, draw), input_id in zip(results, labels, input_hashes[representative], strict=True):
                if (row["noise_percent"], row["draw"], row["input_id"]) != (noise, draw, input_id):
                    raise AssertionError(f"{method} received a different observation for {case.case_id}.")
            for row, _ in results:
                rows.append(dict(
                    case_id=case.case_id, family=case.family, background=case.background,
                    strength_mkw=case.strength_mkw, side=case.side, truth_sha256=hashes[case.case_id],
                    reused=case.case_id != representative, **row,
                ))

    write(out / "scores.csv", rows)
    pairs = list(pair_results(cases, methods, tier.draws, by_case)) if panel == "six_case" else []
    if pairs:
        write(out / "paired_scores.csv", pairs)
    family_noise = list(summarize(rows, ("method", "family", "noise_percent")))
    write(out / "family_noise.csv", family_noise)
    write(out / "macro.csv", list(summarize_families(family_noise)))
    write(out / "strength_noise.csv", list(summarize(rows, ("method", "family", "strength_mkw", "noise_percent"))))
    aggregate_seconds = perf_counter() - aggregate_start
    review_start = perf_counter()
    from .six_case_focus import write_focus_review
    from .six_case_pairs import write_pair_review

    (out / "focus").mkdir()
    make_review(out, tier, rows, cases, by_case)
    write_focus_review(out, tier.name, rows, methods)
    if pairs:
        write_pair_review(out, tier.name, pairs, methods)
    review_seconds = perf_counter() - review_start
    if source_digest() != lock["sources"]:
        raise RuntimeError("The benchmark sources changed during this run.")
    shared = prepared_seconds + aggregate_seconds + review_seconds
    for timing in timings.values():
        timing["accounted_seconds"] = timing["wall_seconds"] + shared
        timing["within_target"] = timing["accounted_seconds"] <= tier.target_seconds
    receipt = dict(
        panel=panel, focus=list(focus), tier=tier.name, target_seconds_per_method=tier.target_seconds, methods=timings,
        roster_seconds=prepared_seconds, aggregate_seconds=aggregate_seconds,
        review_seconds=review_seconds, total_wall_seconds=perf_counter() - start,
    )
    output_json(out / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="six_case", help="Score one independent roster.")
    parser.add_argument("--tier", choices=("quick", "development", "qualification"), default="quick")
    parser.add_argument("--out", required=True, type=Path, help="New directory for all benchmark results.")
    parser.add_argument("--workers", type=int, default=3, help="One native library thread per worker.")
    parser.add_argument("--focus", nargs="+", choices=FAMILIES, default=(),
                        help="Restrict a quick or development comparison to the named families.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--bay-steps", type=int, help="Bayesian updates (quick 1,000, other tiers 100,000).")
    parser.add_argument("--seed", type=int, help="Explicit independent qualification seed.")
    parser.add_argument("--backgrounds", type=int, help="Frozen qualification background count.")
    parser.add_argument("--prepare-only", action="store_true", help="Write the design lock without fitting.")
    parser.add_argument("--lock", type=Path, help="Verify a previously prepared design.json before scoring.")
    args = parser.parse_args()
    try:
        tier = get_tier(args.tier, args.seed, args.backgrounds, args.bay_steps)
        receipt = run(args.out, tier, tuple(args.methods), args.workers,
                      panel=args.panel, focus=args.focus, prepare=args.prepare_only, required_lock=args.lock)
        print(f"Wrote {args.tier} benchmark to {args.out}")
        if not args.prepare_only:
            for method, result in receipt["methods"].items():
                print(f"{method}: {result['fits']} fits, {result['failures']} failed, "
                      f"{result['accounted_seconds']:.2f} s charged")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""Replay the three ridge penalty rules and a low-noise LOWESS control."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import logging
from pathlib import Path
from platform import python_version
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from PyRth import Evaluation

from .ridge_reference import FAMILIES, MISSING, response, spectrum_error, structure_metrics, truth, write

SEED = 9820317
NOISE = (.10, .25, .50, .80)
GRIDS = {"regular": slice(None), "thin": slice(None, None, 7)}
FIXED = {"fixed_002": .002, "fixed_006": .006}
ARMS = ("default", *FIXED)
METRICS = ("m_s", "m_r", "fixed_cauer")
PARAMETERS = dict(
    input_mode="impedance", ridge_observability_weighted=False,
    struc_method="lanczos", precision=250, calc_struc=True,
    save_back_impedance=False, save_back_derivative=False,
    look_at_backwards_impedance=False, look_at_backwards_imp_deriv=False,
)
FAILURES = (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError)


def evaluate(data, options):
    start = process_time_ns()
    model = Evaluation().standard_module(dict(PARAMETERS, data=data, **options))
    return model, (process_time_ns() - start) / 1e6


def scores(reference, model):
    r, c, tau, mass = reference
    result = structure_metrics(r, c, model)
    result["m_r"] = spectrum_error(tau, mass, np.exp(model.crop_log_time), model.therm_resist_fost)
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite score")
    return result


def compare_ridge(data, reference, order):
    timing, models, errors = defaultdict(list), {}, {}
    for rotation in range(len(ARMS)):
        for arm in np.roll(order, rotation):
            options = {} if arm == "default" else {"deconv_mode": "ridge", "ridge_penalty": FIXED[arm]}
            try:
                model, elapsed_ms = evaluate(data, options)
                timing[arm].append(elapsed_ms)
                if rotation == 0:
                    models[arm] = model
            except FAILURES as error:
                errors[arm] = f"{type(error).__name__}: {error}"
    if "default" in models:
        default = models["default"]
        assert default.selected_deconv_mode == "ridge"
        assert default.selected_derivative_method == "analytic_foster"
        chosen = next(arm for arm, penalty in FIXED.items() if penalty == default.ridge_penalty)
        if chosen in models:
            for field in ("crop_log_time", "therm_resist_fost", "cau_res", "cau_cap"):
                np.testing.assert_array_equal(getattr(default, field), getattr(models[chosen], field))

    for arm in ARMS:
        row = dict(arm=arm, timing_count=len(timing[arm]), error=errors.get(arm, ""))
        if timing[arm]:
            row["cpu_ms"] = float(np.median(timing[arm]))
        if not row["error"]:
            model = models[arm]
            row["penalty"] = model.ridge_penalty
            if arm == "default":
                row["noise_proxy_fraction"] = model.step_selection.noise_fraction
            try:
                row.update(scores(reference, model))
            except FAILURES as error:
                row["error"] = f"{type(error).__name__}: {error}"
        yield row


def compare_low_noise(data, reference, sigma):
    r, _, tau, mass = reference
    query = np.geomspace(data[0, 0], data[-1, 0], 193)
    _, truth_derivative = response(query, tau, mass)
    arms = {
        "default": {},
        "tuned_lowess": dict(
            deconv_mode="bayesian", derivative_method="lowess_sure", lowess_minimum_support=35,
            expected_var=sigma, bay_steps=1000,
        ),
    }
    for arm, options in arms.items():
        row = dict(arm=arm, error="")
        try:
            model, row["cpu_ms"] = evaluate(data, options)
            if arm == "default":
                derivative = model.predict_step(query)[1]
            else:
                derivative = np.interp(np.log(query), model.response_log_time, model.imp_deriv_interp)
            row["derivative_rmse_pct"] = 100 * np.sqrt(np.mean((derivative - truth_derivative)**2)) / r.sum()
            row.update(scores(reference, model))
        except FAILURES as error:
            row["error"] = f"{type(error).__name__}: {error}"
        yield row


def report(rows, keys):
    groups = sorted({tuple(row[key] for key in keys) for row in rows})
    for group in groups:
        block = [row for row in rows if tuple(row[key] for key in keys) == group]
        good = [row for row in block if not row["error"]]
        summary = dict(zip(keys, group))
        summary.update(inputs=len(block), failures=len(block) - len(good),
                       penalty_006=sum(r.get("penalty") == .006 for r in good))
        if good:
            for metric in (*METRICS, "derivative_rmse_pct"):
                if metric in good[0]:
                    summary[metric] = float(np.mean([row[metric] for row in good]))
            summary["cpu_ms"] = float(np.median([row["cpu_ms"] for row in good]))
        summary["fixed_cauer_with_failures"] = float(np.mean([row.get("fixed_cauer", MISSING) for row in block]))
        yield summary


def paired_effects(rows, per_family):
    rng = np.random.default_rng(42)
    indices = rng.integers(per_family, size=(len(FAMILIES), 20_000, per_family))
    by_key = {(r["family"], r["curve"], r["grid"], r["noise_pct"], r["arm"]): r for r in rows}
    cells = tuple(product(GRIDS, NOISE))
    for group in (*cells, ("pooled", 0.)):
        conditions = cells if group[0] == "pooled" else (group,)
        for arm in FIXED:
            pairs = [[(by_key[family, i, *condition, "default"], by_key[family, i, *condition, arm])
                      for condition in conditions] for family in FAMILIES for i in range(per_family)]
            valid = np.array([[not (a["error"] or b["error"]) for a, b in curve] for curve in pairs])
            result = dict(grid=group[0], noise_pct=group[1], baseline=arm, scored_pairs=int(valid.sum()),
                          total_pairs=valid.size)
            for metric in METRICS:
                relative = np.array([[a[metric] - b[metric] if ok else np.nan
                                      for (a, b), ok in zip(curve, correct)]
                                     for curve, correct in zip(pairs, valid)])
                by_reference = np.nanmean(relative, axis=1).reshape(len(FAMILIES), 1, per_family)
                samples = np.take_along_axis(by_reference, indices, axis=2)
                lo, hi = np.nanquantile(np.nanmean(samples, axis=(0, 2)), [.025, .975])
                result[metric + "_delta"] = float(np.nanmean(by_reference))
                result[metric + "_lo"], result[metric + "_hi"] = lo, hi
            yield result


def source_hashes():
    """Fingerprint the package, reference generator, scoring functions and replay."""
    benchmark = Path(__file__).resolve().parent
    root = benchmark.parents[1]
    sources = sorted((root / "PyRth").rglob("*.py"))
    sources.extend(benchmark / name for name in (
        "ridge_default.py", "ridge_reference.py",
    ))
    return {
        source.relative_to(root).as_posix(): sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for source in sources
    }


def run(out, per_family):
    out.mkdir(parents=True, exist_ok=True)
    warm_t = np.geomspace(5e-6, 3, 225)
    warm = np.column_stack((warm_t, -np.expm1(-warm_t / .05)))
    for _ in range(3):
        evaluate(warm, {})
    rows, low_noise = [], []
    rng_order = np.random.default_rng([SEED, 16])
    for f, family in enumerate(FAMILIES):
        for i in range(per_family):
            reference = truth(np.random.default_rng([SEED, f, i]), family)
            r, _, tau, mass = reference
            t = np.geomspace(5e-6, 15 * tau.max(), 225)
            step, _ = response(t, tau, mass)
            for noise_index, noise in enumerate(NOISE):
                sigma = noise * r.sum() / 100
                rng = np.random.default_rng([SEED, 18, f, i, noise_index])
                native = np.column_stack((t, step + sigma * rng.standard_normal(len(t))))
                for grid, subset in GRIDS.items():
                    info = dict(family=family, curve=i, grid=grid, noise_pct=noise)
                    rows.extend(dict(info, **result) for result in
                                compare_ridge(native[subset], reference, rng_order.permutation(ARMS)))
                if noise == .10:
                    low_noise.extend(dict(family=family, curve=i, noise_pct=noise, **result)
                                     for result in compare_low_noise(native, reference, sigma))
            sigma = .02 * r.sum() / 100
            rng = np.random.default_rng([SEED, 29, f, i])
            native = np.column_stack((t, step + sigma * rng.standard_normal(len(t))))
            low_noise.extend(dict(family=family, curve=i, noise_pct=.02, **result)
                             for result in compare_low_noise(native, reference, sigma))
        print(f"{family}: {len(rows)} ridge fits scored and {len(low_noise)} low-noise control rows", flush=True)

    write(out / "fits.csv", rows)
    write(out / "summary.csv", list(report(rows, ("grid", "noise_pct", "arm"))))
    write(out / "paired-effects.csv", list(paired_effects(rows, per_family)))
    write(out / "low-noise-fits.csv", low_noise)
    write(out / "low-noise-summary.csv", list(report(low_noise, ("noise_pct", "arm"))))
    manifest = dict(seed=SEED, per_family=per_family, noise_pct=NOISE, thread_limit=1,
                    source_hash_format="SHA-256 of source bytes with LF line endings",
                    python=python_version(),
                    packages={name: version(name) for name in (
                        "numpy", "scipy", "scikit-learn", "numba", "gmpy2", "threadpoolctl",
                    )},
                    source_sha256=source_hashes())
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=16)
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per-family must be at least one")
    logging.disable(logging.CRITICAL)
    with threadpool_limits(limits=1):
        run(args.out, args.per_family)


if __name__ == "__main__":
    main()

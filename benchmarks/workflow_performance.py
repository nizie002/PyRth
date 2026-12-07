"""Compare cold and warm workflow performance across Linux checkouts."""

import argparse
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from importlib.metadata import distributions
from itertools import permutations
import json
import logging
import platform
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter_ns, process_time_ns


def measure(action, repeats):
    elapsed = []
    result = None
    for _ in range(repeats):
        start = perf_counter_ns()
        result = action()
        elapsed.append(perf_counter_ns() - start)
    return elapsed, result


def traced_peak_bytes(action):
    import tracemalloc

    tracemalloc.start()
    try:
        action()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def worker(mode, selected_cases=(), scale=1, cached_warmup=False, allocations=False):
    start = perf_counter_ns()
    from PyRth import Evaluation
    from PyRth.transient_core import StructureFunction
    from PyRth import transient_engine
    imported = perf_counter_ns() - start
    rss_after = {"import": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    first, _ = measure(Evaluation, 1)
    rss_after["first_evaluation"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    import numpy as np
    from tests.data.measurement_data import (
        MOSFET_TIM_DATA, MOSFET_CALIB_DATA, LED_DATA, LED_CALIB_DATA, TEMP_DATA,
    )

    logging.getLogger("PyRthLogger").setLevel(logging.CRITICAL + 1)
    times = np.geomspace(1e-6, 2, 800)
    data = np.column_stack((times, -2 * np.expm1(-times / 0.1)))
    standard = dict(data=data, deconv_mode="bayesian", bay_steps=20, log_time_size=120)
    first_fit, _ = measure(lambda: Evaluation().standard_module(standard), 1)
    rss_after["first_standard"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timings = {"import": [imported], "first_evaluation": first, "first_standard": first_fit}
    fingerprints = {}
    details = {}
    if mode != "cold":
        def evaluate(method, overrides):
            return getattr(Evaluation(), method)({**standard, **overrides})

        def derivative():
            instance = StructureFunction(standard)
            instance.make_z()
            instance.z_fit_deriv()
            return instance

        theory = dict(theo_resistances=[2.], theo_capacitances=[0.1],
                      theo_time=[1e-6, 2.], theo_time_size=400, theo_delta=0.08)
        cases = {
            "evaluation": (Evaluation, 500),
            "impedance_only": (lambda: evaluate("standard_module", {"only_make_z": True}), 120),
            "derivative": (derivative, 30),
            "bayesian_lanczos": (lambda: evaluate("standard_module", {}), 30),
            "bayesian_dense_1535": (lambda: evaluate("standard_module",
                dict(log_time_size=1535, pad_factor_pre=0., pad_factor_after=0., calc_struc=False)), 8),
            "bayesian_fft_1536": (lambda: evaluate("standard_module",
                dict(log_time_size=1536, pad_factor_pre=0., pad_factor_after=0., calc_struc=False)), 12),
            "bayesian_fft_large": (lambda: evaluate("standard_module",
                dict(log_time_size=4096, calc_struc=False)), 8),
            "mosfet_fourier": (lambda: evaluate("standard_module",
                dict(input_mode="volt", deconv_mode="fourier", data=MOSFET_TIM_DATA,
                     calib=MOSFET_CALIB_DATA, lower_fit_limit=5e-4, upper_fit_limit=1e-3)), 20),
            "led_mpfr": (lambda: evaluate("standard_module",
                dict(input_mode="volt", data=LED_DATA, calib=LED_CALIB_DATA,
                     lower_fit_limit=5e-4, upper_fit_limit=1e-3, struc_method="boor_golub")), 12),
            "temperature_lasso": (lambda: evaluate("standard_module",
                dict(input_mode="temp", data=TEMP_DATA, extrapolate=False,
                     deconv_mode="lasso", calc_struc=False)), 10),
            "t3ster": (lambda: evaluate("standard_module", dict(input_mode="t3ster",
                infile="tests/data/t3ster/T25_I-m5m-I-h600m_100s.raw",
                infile_pwr="tests/data/t3ster/T25_I-m5m-I-h600m_100s.pwr",
                infile_tco="tests/data/t3ster/calib.tco",
                lower_fit_limit=5e-4, upper_fit_limit=1e-3)), 12),
            "theory": (lambda: evaluate("theoretical_module", theory), 25),
            "optimization": (lambda: evaluate("optimization_module",
                dict(theory, struc_init_method="x_sampling", opt_model_layers=2)), 8),
            "set": (lambda: evaluate("standard_module_set",
                dict(evaluation_type="standard", label="set", iterable_keywords=["bay_steps"], bay_steps=[8, 12])), 12),
            "bootstrap": (lambda: evaluate("bootstrap_module",
                dict(theory, bootstrap_mode="from_theo", evaluation_type="bootstrap_standard",
                     repetitions=5, random_seed=42)), 6),
            "comparison": (lambda: evaluate("comparison_module",
                dict(theory, evaluation_type="standard", iterable_keywords=["bay_steps"], bay_steps=[8, 12])), 12),
            "prediction": (lambda: evaluate("temperature_prediction_module",
                dict(power_data=np.array([[0., 1.], [2., 1.]]), lin_sampling_period=2e-4)), 12),
        }
        # These cases extend the model benchmark while preserving the original
        # default suite for reproducing the typed-core measurements.
        def optimization_cutoff():
            # COBYLA prints its report to stdout. Keep the worker JSON separate.
            with redirect_stdout(sys.stderr):
                return evaluate("optimization_module", dict(
                    theory, struc_init_method="x_sampling", opt_model_layers=2,
                    lower_fit_limit=0.01, opt_use_extrapolate=False, opt_method="COBYLA",
                ))

        power_data = np.array([[0., 1.], [0.2, 0.5], [2., 1.]])
        extra_cases = {
            "optimization_cutoff": (optimization_cutoff, 8),
            "prediction_spectrum_only": (lambda: evaluate("temperature_prediction_module", dict(
                calc_struc=False, power_data=power_data, lin_sampling_period=1e-3,
            )), 12),
            "prediction_optimized": (lambda: evaluate("temperature_prediction_module", dict(
                theory, evaluation_type="optimization", struc_init_method="x_sampling",
                opt_model_layers=2, power_data=power_data, lin_sampling_period=2e-4,
            )), 8),
            "prediction_large": (lambda: evaluate("temperature_prediction_module", dict(
                power_data=power_data, lin_sampling_period=1e-5,
            )), 6),
            "theory_large": (lambda: evaluate("theoretical_module", dict(
                theory, theo_time_size=30000, theo_resistances=[1., 2., 3.],
                theo_capacitances=[0.1, 0.3, 0.9],
            )), 12),
            "set_ingest_only": (lambda: evaluate("standard_module_set", dict(
                evaluation_type="standard", label="ingest_set", only_make_z=True,
                iterable_keywords=["power_step"], power_step=[1., 2., 3., 4.],
            )), 40),
            "bootstrap_measured": (lambda: evaluate("bootstrap_module", dict(
                input_mode="volt", data=MOSFET_TIM_DATA, calib=MOSFET_CALIB_DATA,
                lower_fit_limit=5e-4, upper_fit_limit=1e-3, repetitions=4, random_seed=193,
                evaluation_type="bootstrap_standard", bootstrap_mode="from_data",
            )), 5),
            "bootstrap_fitted": (lambda: evaluate("bootstrap_module", dict(
                theory, repetitions=3, random_seed=193, signal_to_noise_ratio=50.,
                evaluation_type="bootstrap_optimization", bootstrap_mode="from_theo",
                struc_init_method="x_sampling", opt_model_layers=2,
            )), 3),
            "comparison_bootstrap": (lambda: evaluate("comparison_module", dict(
                theory, repetitions=4, random_seed=193, signal_to_noise_ratio=50.,
                evaluation_type="bootstrap_standard", iterable_keywords=["bay_steps"], bay_steps=[8, 12],
            )), 5),
            "comparison_fitted": (lambda: evaluate("comparison_module", dict(
                theory, struc_init_method="x_sampling", opt_model_layers=2,
                evaluation_type="optimization", iterable_keywords=["bay_steps"], bay_steps=[8, 12],
            )), 3),
        }
        cases.update((name, evaluate_case) for name, evaluate_case in extra_cases.items()
                     if name in selected_cases)
        if "optimization_reused" in selected_cases:
            identified = evaluate("standard_module", {})
            cases["optimization_reused"] = (
                lambda: Evaluation().optimization_module(dict(
                    theory, model=identified, struc_init_method="x_sampling", opt_model_layers=2,
                )), 5,
            )
        if "bootstrap_fitted_measured" in selected_cases:
            noisy_data = data.copy()
            noisy_data[:, 1] += np.random.default_rng(72).normal(0., 0.02, len(data))
            fit_bootstrap = dict(
                theory, data=noisy_data, repetitions=3, random_seed=193,
                evaluation_type="bootstrap_optimization", bootstrap_mode="from_data",
                struc_init_method="x_sampling", opt_model_layers=2,
            )
            cases["bootstrap_fitted_measured"] = (lambda: evaluate("bootstrap_module", fit_bootstrap), 3)
        if "bootstrap_independent_spectrum" in selected_cases:
            from PyRth._ensemble_workflows import run_bootstrap
            from PyRth._estimator_strategies import ReplicaResult
            from PyRth.transient_scripts import _bootstrap_structure_intervals

            response_grid = np.linspace(-12., 1., 1200)
            spectrum_grid = np.linspace(-10., 2., 601)
            response = np.exp(-response_grid**2)
            spectrum = np.exp(-spectrum_grid**2)
            resistance = np.linspace(0.1, 2., 60)
            replica = ReplicaResult(
                response_grid, np.cumsum(response), response_grid, response, spectrum,
                resistance, np.exp(resistance), spectrum_grid,
            )
            def reduce_independent_spectrum():
                return run_bootstrap(
                    StructureFunction({}), 8, (replica for _ in range(8)), _bootstrap_structure_intervals,
                )

            cases["bootstrap_independent_spectrum"] = (reduce_independent_spectrum, 6)
        unavailable = set(selected_cases) - cases.keys()
        if unavailable:
            raise ValueError(f"Unknown benchmark cases: {sorted(unavailable)}")
        if mode == "resident":
            # Keep each checkout in its own warmed interpreter. The parent
            # alternates short blocks of one workload between interpreters.
            print(json.dumps({"ready": True, "cases": list(cases)}), flush=True)
            for request in sys.stdin:
                name, prime = json.loads(request)
                action, repeats = cases[name]
                if prime:
                    action()
                    print("null", flush=True)
                    continue
                wall_times = []
                cpu_times = []
                for _ in range(repeats * scale):
                    cpu_start = process_time_ns()
                    wall_start = perf_counter_ns()
                    result = action()
                    wall_times.append(perf_counter_ns() - wall_start)
                    cpu_times.append(process_time_ns() - cpu_start)
                print(json.dumps({"wall_ns": wall_times, "cpu_ns": cpu_times}), flush=True)
            return
        for name, (action, repeats) in cases.items():
            if selected_cases and name not in selected_cases:
                continue
            action()
            if cached_warmup:
                action()
            timings[name], result = measure(action, repeats * scale)
            rss_after[name] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            modules = result if isinstance(result, list) else [result]
            fingerprints[name] = [
                {key: [list(value.shape), value.dtype.str, sha256(value.tobytes()).hexdigest()]
                 for key, value in vars(module).items() if isinstance(value, np.ndarray)}
                for module in modules
            ]
            if name == "optimization_reused":
                fields = ("time", "log_time", "impedance", "log_time_pad", "time_spec",
                          "int_cau_res", "int_cau_cap", "imp_deriv_interp")
                details[name] = {
                    "owned_input_bytes": {field: value.nbytes for field in fields
                                          if (value := getattr(result, field)) is not None},
                }
            if allocations:
                details.setdefault(name, {})["traced_peak_bytes"] = traced_peak_bytes(action)
    print(json.dumps({
        "times_ns": timings, "arrays": fingerprints,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "rss_after_kib": rss_after,
        "derivative_signatures": repr(transient_engine.derivative.signatures),
        "lanczos_signatures": repr(transient_engine.lanczos_inner.signatures),
        "details": details,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path, help="include an identical baseline for a concurrent A/A control")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["all", "cold", "warm", "resident"], default="all")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--scale", type=int, default=1, help="multiply warm sample counts")
    parser.add_argument("--allocations", action="store_true", help="trace allocations in a separate warm call")
    args = parser.parse_args()
    if args.rounds < 1 or args.scale < 1:
        parser.error("rounds and scale must be positive")
    if args.allocations and args.mode != "warm":
        parser.error("--allocations requires --mode warm")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", BLIS_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    sources = {"base": args.base.resolve()}
    if args.control is not None:
        sources["control"] = args.control.resolve()
    if args.candidate is not None:
        sources["candidate"] = args.candidate.resolve()
    orders = tuple(permutations(sources))
    results = {
        "python": sys.version, "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)), "thread_counts": {
            name: value for name, value in env.items() if name.endswith("_NUM_THREADS")
        },
        "packages": sorted(f"{d.name}=={d.version}" for d in distributions()),
        "roots": {name: str(path) for name, path in sources.items()},
        "fixtures": {
            path.relative_to(args.base).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted((args.base / "tests/data").rglob("*")) if path.is_file() and "__pycache__" not in path.parts
        },
        "runs": [],
    }
    script = Path(__file__).resolve()

    def worker_command(mode):
        return [
            sys.executable, "-c", f"import runpy; runpy.run_path({str(script)!r})"
            f"['worker']({mode!r}, {args.case!r}, {args.scale}, {mode == 'warm'}, {args.allocations})",
        ]

    def worker_env(name, cache):
        return dict(env, PYTHONPATH=str(sources[name]), NUMBA_CACHE_DIR=cache, MPLCONFIGDIR=cache)

    def run(name, mode):
        with tempfile.TemporaryDirectory(prefix="pyrth-core-cache-") as cache:
            return json.loads(subprocess.check_output(
                worker_command(mode), cwd=sources[name], env=worker_env(name, cache), text=True,
            ))

    if args.mode == "resident":
        with ExitStack() as stack:
            workers = {}
            for name in sources:
                cache = stack.enter_context(tempfile.TemporaryDirectory(prefix="pyrth-core-cache-"))
                child = stack.enter_context(subprocess.Popen(
                    worker_command("resident"), cwd=sources[name], env=worker_env(name, cache),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                ))
                stack.callback(child.stdin.close)
                workers[name] = child
                ready = json.loads(child.stdout.readline())
            cases = args.case or ready["cases"]

            def request(name, case, prime=False):
                child = workers[name]
                child.stdin.write(json.dumps([case, prime]) + "\n")
                child.stdin.flush()
                return json.loads(child.stdout.readline())

            for case in cases:
                for name in workers:
                    request(name, case, prime=True)
                for index in range(args.rounds):
                    for name in orders[index % len(orders)]:
                        result = request(name, case)
                        results["runs"].append({"round": index, "checkout": name, "case": case, **result})
                args.output.write_text(json.dumps(results, indent=2) + "\n")
                print(f"{case} complete", flush=True)
        return

    for index in range(args.rounds):
        for name in orders[index % len(orders)]:
            record = run(name, args.mode)
            results["runs"].append({"round": index, "checkout": name, **record})
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print(f"{index + 1}/{args.rounds} {name} complete", flush=True)


if __name__ == "__main__":
    main()

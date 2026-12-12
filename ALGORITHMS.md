# PyRth 2.0 algorithm guide

**Start with [response.py](PyRth/identification/response.py)** if you want
the equations. Start with [dispatch.py](PyRth/identification/dispatch.py)
if you want to find a direct solver by its public name. Start with
[the standard workflow](PyRth/_workflows.py) if you want to trace a run.

For a worked example, run [first_steps.py](docs/examples/first_steps.py).
[The four views](PyRth/exporter/network_figure.py) show the same fitted
network in time, as a spectrum and as a cumulative structure.
[The benchmark guide](docs/theory/algorithms/six_case_benchmark.rst)
explains how to check those views against known physical references.

## One step, three routes

```text
Evaluation.standard_module -> make_z -> elapsed times and Zth
    |
    +-- fit Foster resistances ---------------------> Foster -> converter -> Cauer
    |
    +-- smooth -> dZ/dln(t) -> invert -------------> Foster -> converter -> Cauer
    |
    +-- fit a ladder or diffusion line ------------> Cauer  -> modes     -> Foster

Foster -> predict_step(times) -> Zth and dZ/dln(t)
Cauer  -> cumulative R and C -> structure functions
```

The same measured step can support very different networks. The first
decision is what to fit. The second is how to calculate the other view
of that network. In particular a fitted ladder already supplies the
structure. Converting its equivalent spectrum back to a ladder would
introduce another numerical approximation.

The mode `poles_or_line` compares the first and third routes. A pole
is one exponential contribution to the step. A diffusion line describes
how heat travels along a path. Both produce a spectrum and a ladder.

## Try the equations without the workflow

For source exploration, call the numerical functions with NumPy arrays.
This example follows two known poles through selection and reconstruction.

```python
import numpy as np
from PyRth.identification.poles_or_line import fit_poles_or_line
from PyRth.identification.response import foster_response

t = np.geomspace(1e-5, 10.0, 200)
z = -np.expm1(-t[:, None] / [0.008, 0.7]) @ [0.6, 1.4]
network = fit_poles_or_line(t, z)
level, slope = foster_response(np.log(t), np.log(network.tau), network.mass)
print(network.choice, network.tau, network.mass)
np.testing.assert_allclose(level, z, atol=1e-7)
```

Set a breakpoint at the score calculation in `fit_poles_or_line`.
Inspect the residual for each candidate and the cost of each extra
parameter. For normal use, the [public workflow](README.md) runs conversion,
records diagnostics and handles exports.

## Find a solver

Open the linked file and search for the symbol in the middle column.
The [math guide](docs/theory.rst) explains the objectives.

| Public setting | Source and entry point | What changes during the fit |
| --- | --- | --- |
| `ridge` (default) | [ridge.py](PyRth/identification/ridge.py) / `select_ridge_penalty`, `ridge_fit` | Nonnegative resistance on fixed time constants. The noise estimate selects the base penalty unless supplied. |
| `bounded_refit` | [bounded_refit.py](PyRth/identification/bounded_refit.py) / `bounded_refit` | Start with bounded ridge. Move occupied bands and refit the total. The slowest allowed pole is at the record duration. |
| `compact_foster` | [compact_foster.py](PyRth/identification/compact_foster.py) / `compact_fit` | Optimize a small number of locations, solving for positive weights at each trial. |
| `poles_or_line` | [poles_or_line.py](PyRth/identification/poles_or_line.py) / `fit_poles_or_line` and [movable_poles.py](PyRth/identification/movable_poles.py) / `fit_movable_poles` | Grow, split and prune discrete modes. Compare with uniform, two-section and [tapered diffusion lines](PyRth/identification/tapered_line.py). [Selection math](docs/theory/algorithms/poles_or_line.rst) |
| `smooth_cauer` | [direct_cauer.py](PyRth/identification/direct_cauer.py) / `fit_smooth_cauer` | Vary a smooth log capacity density and total R on a 48-rung ladder. |
| `generalized_cauer` (experimental) | [direct_cauer.py](PyRth/identification/direct_cauer.py) / `fit_generalized_cauer` | The same ladder can add up to two jumps. [Ladder math and sensitivities](docs/theory/algorithms/direct_cauer.rst) |
| `bayesian` | [transient_engine.py](PyRth/transient_engine.py) / `solve_bayesian` | Redistribute a positive spectrum using the measured log-time slope. The accelerated path uses FFTs with an optional [FFTW kernel](PyRth/_bayesian_fftw.c). |
| `fourier` | [transient_core.py](PyRth/transient_core.py) / `fft_time_spec` and [frequency windows](PyRth/transient_filter_functions.py) | Invert the slope in frequency space with a window. |
| `lasso`, `adaptive_lasso` | [transient_core.py](PyRth/transient_core.py) / `z_fit_lasso` | Fit sparse weights to step heights. The adaptive route weights the penalty using a Bayesian spectrum. |

**Derivative options.** Start in [derivative.py](PyRth/identification/derivative.py)
at `differentiate` for the LOWESS/SURE call into
[transient_engine.derivative](PyRth/transient_engine.py). For correlated noise
and monotone fitting, open [smoothing.py](PyRth/identification/smoothing.py)
at `covariance_lowess` or `monotone_spline`. Direct network fits use the
analytic slope of the same network that predicts the step.

## Follow one fitted network

1. [dispatch.fit_direct](PyRth/identification/dispatch.py) passes arrays into
   the chosen solver. [StructureFunction.z_fit_direct](PyRth/transient_core.py)
   publishes the result. Inspect `step_fit_choice`, `step_fit_evaluations`
   and `step_fit_converged` when available.
2. [response.step_kernels](PyRth/identification/response.py) evaluates each
   pole. With `u = t / tau`, one branch gives `R * (1 - exp(-u))` in the
   step and `R * u * exp(-u)` in its log-time slope. Sum over branches.
   `total_resistance` is the sum of retained R. `reconstruction_rmse`
   checks the step at the input timestamps.
3. [network.from_cauer](PyRth/identification/network.py) derives equivalent
   poles by singular value decomposition and checks the total resistance.
   [run_cauer_conversion](PyRth/_workflows.py) keeps a native ladder when
   available. Otherwise it calls the selected converter. Inspect
   `structure_source` to see which path ran.
4. For **Lanczos** read [lanczos_inner](PyRth/transient_engine.py).
   For **de Boor-Golub, polynomial long division, Sobhy and Khatwani**
   start in [transient_mpfr_utils.py](PyRth/transient_mpfr_utils.py).
   [StructureFunction._finalize_cauer](PyRth/transient_core.py) forms
   the structure arrays. See [Foster synthesis](docs/theory/algorithms/foster_network.rst).

| Coordinates | Paired values |
| --- | --- |
| `time` in s | Supplied `impedance` in K/W for impedance input |
| `response_log_time` in ln(s) | Direct fit slope `imp_deriv_interp` and requested backward outputs |
| `log_time_pad` in ln(s) | `time_spec` in K/W per branch or bin, `sum_time_spec` cumulative |
| `int_cau_res` in K/W | `int_cau_cap` in J/K |

These arrays can have different lengths. A 500-cell representation of a
two-section diffusion line still has only four fitted parameters.

### Where a changing cross-section enters

`poles_or_line` selects the model. Only its movable-pole candidate
fits Foster branches. The diffusion candidates fit the supplied step
using a continuous heat path. Follow one tapered fit in this order.

1. [The diffusion line fitter](PyRth/identification/diffusion_lines.py) tries
   a uniform path, one abrupt change and a gradual change in radius.
   [The taper equations](PyRth/identification/tapered_line.py) predict the
   step and how resistance, capacity and outlet-to-inlet radius ratio
   change it. They use the step inversion contour in `transient_engine.py`.
2. [The selector](PyRth/identification/poles_or_line.py) compares the
   residuals on the same sample clock, charging for the three fitted
   quantities. A winning taper sets `step_fit_choice="tapered_diffusion_line"` and
   supplies `taper_radius_ratio`.
3. `cell_totals` integrates inverse area and area on each interval.
   The shared mesh supplies a ladder to [from_cauer](PyRth/identification/network.py).
   This preserves the fitted structure and computes its equivalent spectrum.

[Independent mode series and port checks](tests/test_tapered_line.py)
exercise the continuum solution and finite ladder separately.

## Workflow and validation

| Question | Where to read |
| --- | --- |
| How do arguments reach a solver? | [Evaluation](PyRth/transient_scripts.py), [defaults and validation](PyRth/transient_defaults.py), [input conversion](PyRth/utils/transient_utils.py) |
| Where are runs planned and executed? | [Public plans](PyRth/_public_workflows.py), [executor](PyRth/_execution.py), [shared standard stages](PyRth/_workflows.py), [immutable graph requests](PyRth/_evaluation_graph.py) |
| How are models reused? | [Estimator projections](PyRth/_estimator_strategies.py), [sweeps, bootstrap and comparisons](PyRth/_ensemble_workflows.py), [theory, optimization and prediction](PyRth/_model_workflows.py) |
| Where are the RC-line and optimizer equations? | [rc_line_response](PyRth/transient_engine.py), [distributed fitting](PyRth/transient_optimizer.py), [comparison metrics](PyRth/utils/optimizer_utils.py) |
| What gets written? | [IO manager](PyRth/exporter/transient_io_manager.py) routes enabled handlers to [CSV](PyRth/exporter/transient_csv_exporter.py) and [figures](PyRth/exporter/transient_figure_exporter.py). |
| What checks the math? | [Model selection tests](tests/test_poles_or_line.py), [ladder tests](tests/test_direct_cauer.py), [step estimators](tests/test_step_estimators.py), [end-to-end contracts](tests/test_identification_workflow.py) |
| How do we check physical recovery? | [Benchmark runner](benchmarks/standard_step/six_case.py), [supplementary truth panels](benchmarks/standard_step/six_case_panels.py), [scoring and run commands](docs/theory/algorithms/six_case_benchmark.rst) |

To add a direct solver, keep numerical code independent of `Evaluation`.
Return a [FosterFit](PyRth/identification/response.py) or an
[IdentifiedNetwork](PyRth/identification/network.py) if the original
ladder or selected model needs to travel with the spectrum. Register the
route in the dispatcher, update the parameter description, regenerate the
parameter table and test both the public and snapshot workflows.

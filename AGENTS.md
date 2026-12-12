# PyRth Agent Instructions

## Architecture & Flow
- Use `PyRth/transient_scripts.py` as the public façade: each module method (`standard`, `standard_module_set`, `optimization`, `bootstrap`, `comparison`, `temperature_prediction`, `theoretical`) merges args via `validate_and_merge_defaults`, then instantiates `StructureFunction`.
- `StructureFunction` (in `transient_core.py`) inherits `StructureParameters`, runs `make_z` (t3ster/temp/volt/impedance ingest), handles deconvolution (`z_fit_deriv`, `perform_bayesian_deconvolution`, `z_fit_lasso`, FFT filters), Foster/Cauer conversions, and structure-method switches (`sobhy`, `lanczos`, `boor_golub`, `polylong`, `khatwani`).
- Heavy math lives in `transient_engine.py`, `transient_filter_functions.py`, and `transient_mpfr_utils.py`; honor module-specific `gmpy2` precision for MPFR workflows.
- `transient_optimizer.py` plus `utils/optimizer_utils.py` provide the forward/back transforms, L2 norms, and helper metrics used by optimization, comparison, and bootstrap flows.
- Output is coordinated via `exporter/transient_io_manager.py`: every `StructureFunction` populates `data_handlers`, which gate CSV/figure exporter hooks.

## Parameter & Data Model
- Defaults live in `transient_defaults.py` (`EvalDefaults`, `OutputDefaults`, `StructureParameters`); extend via `doc_field` so `docs/generate_eval_param_table.py` stays accurate.
- Always copy/merge parameters with `validate_and_merge_defaults` (supports dicts + dataclasses, logs non-defaults). Do not mutate `Evaluation.parameters` manually.
- Most inputs are two-column NumPy arrays (`[time, value]`); `input_mode="volt"` additionally requires `calib` arrays `[temps, voltages]`. Enforce `lower_fit_limit/upper_fit_limit` before enabling extrapolation.
- `precision` controls MPFR context; update it (and related high-precision helpers) if you introduce routines that need different settings.
- Module `label` drives folder names under `output/` and uniqueness is enforced via `_add_module_to_eval_dict`; keep labels deterministic for test comparisons.

## Algorithmic Building Blocks
- When working on PyRth algorithms or `docs/theory/`, check the local [reference index](_references/index.tsv) for relevant papers and consult Nils J. Ziegeler's dissertation, [*Thermal Equivalence Networks for Analysis of Transient Thermography*](_references/2022-ziegeler-dissertation-thermal-equivalence-networks.pdf), for the underlying theory. These references are Git-ignored and may be absent in other checkouts.
- `transient_engine` owns FFT windows, derivation, spectrum generation, and Bayesian backend; treat it as the single source of numerical truth when adding algorithms.
- `transient_filter_functions` defines named filters referenced by `filter_name`; add options there plus `validate_and_merge_defaults` doc strings.
- High-precision conversions reside in `transient_mpfr_utils` (Foster/Lanczos math); reuse helpers instead of rolling new MPFR loops.
- `utils/transient_utils.py` covers conversions (volt→temp, temp→Zth), extrapolation, Gaussian fitting, iterator helpers, and the global `numba_preloader`—import lazily to keep CLI latency low.

## Evaluating standard-step identification methods

The main research question is how accurately a method recovers the full-resolution Cauer structure and total thermal resistance from supplied thermal impedance. A study of impedance fitting or differentiation has its own outcome. Report which methods perform best for each quantity and in which regimes.

### Inputs and fair comparisons

- Start with the full noisy, log-sampled step. Fit the supplied Zth levels at their original timestamps with the physical zero at the step origin. For the secondary early-cut case, mask only a realistic electrical switching interval and preserve the original clock and retained levels. Treat a record ending at five times the slowest time constant as a separate duration study. Linear and gapped sampling are outside this comparison.
- Give competing methods the same structures, noise realizations, observations and output queries, including the actual endpoints. Tune on independent development data. Any per-trace choice must use information available to a real caller.
- Include zero-at-origin adaptive passive ridge and tuned, repaired LOWESS/SURE + Bayesian inversion as end-to-end references. Document the ridge penalty and weighting, LOWESS support and SURE noise settings, Bayesian update count, and Foster-to-Cauer converter as applicable. A LOWESS support chosen by simply halving a default is not a tuned reference.
- When investigating a derivative change, use the same downstream inverse and converter. When investigating Bayesian updates after ridge, compare the same ridge fit before and after the updates and include the added runtime. Compare complete pipelines when grading the final structure.
- Distinguish native measurements, requested log-time or Foster grid size, retained Foster poles and Cauer rungs. For dense resolution studies, keep the 8,000 native measurements fixed while varying grid resolution, including 1,000 and 4,000. For an adaptive method, show which settings it actually selected by regime and noise level.

### Scores and evidence

- On known physical references, report published structure error (m_S), signed and absolute total Rth error, and cumulative Foster spectrum error (m_R). State the integration domain, interpolation, normalization if any, and whether a score describes individual fits or a median curve. A recovered curve can score well over the resistance interval it covers and still end at the wrong total. Report coverage and count failed or invalid outputs. [Metric definitions](docs/theory/optimization_techniques.rst)
- Score Zth and its log-time derivative, dZth/dln(t), separately against clean truth. Inspect endpoint oscillations, weak peaks and Cauer interfaces. On the 84 canonical measured folds, report held Zth prediction error, runtime, fit availability and Cauer curves by device. Measured traces supply no derivative, spectrum or structure ground truth.
- State the number of distinct physical curves, noise levels and independent draws per fixed curve and level. The earlier high-depth noise study used 2,000 draws per curve and nonzero level as its scientific target. Report the depth actually achieved. For uncertainty across structures, keep paired draws within their physical reference. Group measured folds by device.
- Label supplementary scores and diagnostics. The 5-90% truth-defined resistance interval, missing-coverage penalty, 0.10 superiority margin and +0.05 routine-log guardrail belong to the structure protocol that defined them. Keep that fixed-domain loss distinct from published m_S. Exact-derivative, exact-pole and converter checks help identify the source of error.

### Figures and final qualification

- Plot m_S and m_R versus noise separately for published Structures 1-3, with total Rth error alongside. For broader synthetic sets, show results by family and noise. Plot end-to-end runtime versus structure accuracy so methods can be compared at matched m_S.
- For the same noisy realization, show Zth and its log-time derivative side by side, plus the cumulative Foster spectrum versus time constant and the cumulative Cauer capacitance versus resistance. Overlay the noisy input where applicable, the clean response, the true spectrum and the physical Cauer curve. Use consistent method colors across panels. Add a short caption below each figure defining the input, fit and settings for each approach.
- Reserve the two-hour benchmark for final qualification after the research is finished. Freeze methods, settings, scoring rules and independent qualification cases before inspecting results. The runtime target covers the final run through verified scores and plots. Research and tuning use separate development cases.

### Approved reusable synthetic benchmark tiers

The current **matched-strength six-case benchmark** runs from the repository root with `python -m benchmarks.standard_step.six_case --tier quick --out output/six-case-quick`. Use the ordinary full step plus the split fast mode, relocated fast modes, weak middle mode, diffusion-line interface and terminal resistance contrasts. Per background, calibrate each pair to 1, 3 and 9 mK/W clean-step RMS before adding noise. All methods receive identical native samples. Keep noise at 0.05%, 0.10%, 0.20%, 0.50%, 1.00%, 1.60% and 3.20% of true total resistance, with one additional clean control. Use one background and one draw per nonzero level for quick (248 logical requests per method), and eight independent backgrounds and three draws for development (5,456 per method). Report distinct fits and include the generated example attachment. For final qualification, predeclare fresh backgrounds, seed, settings and scoring before inspecting results. See the [benchmark math and run instructions](docs/theory/algorithms/six_case_benchmark.rst).

The earlier **equal-count family roster** below is preserved for reproducing historical comparisons.

Use the same six families, 8,000 native log-time samples, scoring and plots in each tier. Pair all methods on the same full noisy steps. Include one clean control per structure and seven independent Gaussian noise levels. Their standard deviations are **0.05%, 0.10%, 0.20%, 0.50%, 1.00%, 1.60% and 3.20% of true total thermal resistance**. These approved levels supersede the earlier 0.025%-1.60% calibration grid.

| Purpose | Wall time per method | Structures (per family) | Draws per structure per nonzero level | Fits per method |
| --- | ---: | ---: | ---: | ---: |
| Quick implementation check | 1 min | 12 (2) | 1 | 96 |
| Method development | 15 min | 96 (16) | 3 | 2,112 |
| Final qualification after research | 2 h | 240 (40) | 12 | 20,400 |

Balance lumped ladders, weak interfaces, graded ladders, distributed lines, single fast modes and close fast pairs. Reuse the scratch runner under `research-milestones/middle-development` and the matching design lock when applicable. Keep seed groups separate between tiers. Include fitting, conversion, scoring and figures in the time budget. Freeze the final methods, settings and fresh seeds at the end of research. Report the actual noise grid and achieved coverage when citing earlier results.

### Example attachment for every tier review

Whenever a 1-minute, 15-minute or 2-hour benchmark is used, include a downloadable example-case attachment with the review. Draw its cases from that run's scored inputs. Keep the aggregate score and failure tables alongside it.

| Tier | Cases for the attachment |
| --- | --- |
| 1 minute | Show a fixed ordinary case as a visual smoke check. If a method fails or a clear regression appears, include that case too. |
| 15 minutes | Show a fixed ordinary case plus informative gains and losses across families or noise levels, including the strongest counterexample to the recommendation when one occurs. |
| 2 hours | Freeze the ordinary case IDs or selection rule and the rules for highlighting gains, regressions and failures before scoring. Apply them to the independent qualification run and retain the outcomes they select. |

For each case, use the four panels above: Zth with noisy samples and clean truth, dZth/dln(t) with its analytic reference, the cumulative Foster spectrum and the cumulative Cauer structure. Overlay the methods being compared on the same realization and include physical truth for the synthetic tiers. Label the run/tier, family, reference, noise level, draw and reason for selection. Give the method settings or a reference to their lock, the matching score row (including m_S, m_R and signed total Rth error), and any missing output. Label previous-run examples as historical illustrations when included. Count generation of the review plots in the existing tier budget.

## Export & IO Patterns
- CSV/figure generation flows through `IOManager.exporter_output`, which maps each `data_handlers` flag to a method on `transient_csv_exporter` / `transient_figure_exporter` / `transient_figures`.
- Add new visualizations by registering a handler name in `IOManager.handlers` and implementing the corresponding exporter methods.
- Tests expect artifacts under the configured `output_dir` but never commit them; treat `output/` as disposable scratch unless fixtures explicitly read from it.
- `manual_tests/` and `tests/data/` contain reference CSVs used by parameterized suites—preserve file names when updating data.

## Developer Workflows
- Python 3.12+ is required (see `pyproject.toml`); core deps: `numpy>=2.2,<3`, `scipy>=1.16,<2`, `matplotlib>=3.10,<4`, `numba>=0.63,<1`, `gmpy2>=2.2.2,<3`, `scikit-learn>=1.8,<2`.
- Run focused tests to keep runtimes reasonable, e.g.:
  ```powershell
  pytest tests/cases/test_standard_module.py -k MOSFET_bayesian
  pytest tests/test_transient_base.py -k bootstrap
  ```
- After editing `transient_defaults.py`, regenerate docs before building HTML:
  ```powershell
  python docs/generate_eval_param_table.py
  .\\docs\\make.bat html
  ```
- `tests/test_transient_base.py` drives most end-to-end scenarios; inspect failing parameter sets in `tests/cases/` for context.

## Conventions & Gotchas
- Maintain ASCII-only source unless interfacing with external Unicode data (plots tolerate Unicode, defaults/docs do not).
- Keep `StructureFunction` accepting both dicts and dataclass instances—many external scripts still pass dicts.
- Do not bypass the logging pipeline; use `PyRthLogger` (`info` for parameter deviations, `warning` for user-facing issues) to keep CLI and tests quiet.
- Many routines are CPU-bound; favor vectorized NumPy/scipy usage over Python loops and gate optional work behind config flags (`only_make_z`, `calc_struc`).
- `temperature_prediction_module` requires `power_data` and reuses whichever evaluation type produced the impulse response—ensure those prerequisites are met before calling.

Have suggestions or need clarification on a subsystem (e.g., optimizer internals vs. exporter wiring)? Ping the maintainers so this playbook stays accurate.

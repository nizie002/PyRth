# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - Unreleased

### Identification architecture

- Compare movable Foster branches with uniform, two-section and tapered
  diffusion lines using `poles_or_line`. This replaces the development name
  `adaptive_foster`. Read `step_fit_choice` for the selected model. For
  `tapered_diffusion_line`,
  `taper_radius_ratio` reports its effective outlet-to-inlet radius ratio.
- Fit a positive ladder directly with `smooth_cauer` or the experimental
  `generalized_cauer`. Keep the fitted ladder for the structure function.
- Read `total_resistance`, `reconstruction_rmse`, `step_fit_choice` and
  `structure_source` from the standard result. Ridge remains the default.
- Find the numerical solvers under `PyRth/identification/` using the
  algorithm guide in `ALGORITHMS.md`. Private module paths changed. Refit
  from the original observations if a 1.x pickle references a removed module.
- Add graded, device-shaped and heat-spreading synthetic benchmark panels.

### Added

- Follow a runnable example from thermal impedance to a Cauer ladder.
  Export the four views with `look_at_network=True`. Cumulative structure
  plots preserve the data range and interpolate before log scaling.
- Review benchmark errors and paired changes by family. Select families
  with `--focus` during development and inspect individual Foster weights.

- Reuse a completed identification or optimization result for temperature prediction on multiple power profiles.
- Add an opt-in bounded free-total Foster refit for standard steps (`deconv_mode="bounded_refit"`).
- Accelerate Bayesian FFT inversion with optional system FFTW on Linux, retaining the portable SciPy implementation.
- Add a reproducible six-case matched-strength benchmark with physical reference curves, paired scores and example plots.
- Add dense and observability-weighted passive ridge, covariance-aware LOWESS, integrated monotone splines and compact Foster step fits.
- Add an offline standard-step benchmark with licensed measurements, synthetic controls and a trace gallery.
- Document measured Foster-to-Cauer runtime, accuracy, and precision, with differential structure-function plots.
- Optional direct RC-line step-response fitting with analytic sensitivities (`opt_method="trf"`). Set `opt_max_nfev` to control its residual-evaluation budget.

### Changed

- Use 100,000 Bayesian updates in the development and qualification structure comparisons. Quick runs use 1,000. The benchmark accepts `--bay-steps` and records the count in fit rows, figures and the design lock.
- Select native FFTW automatically on supported mid-sized uniform Bayesian grids, including the usual 250-bin case.
- Standard evaluation defaults to `deconv_mode="ridge"`. With `ridge_penalty=None`, the fit selects 0.002 or 0.006 from the input noise. A positive numeric penalty fixes its value. `ridge_observability_weighted=True` applies branch weights independently of penalty selection.
- LOWESS/SURE is the automatic derivative estimator for Bayesian deconvolution, Fourier deconvolution and Bayesian-weighted LASSO. Select it explicitly with `derivative_method="lowess_sure"`. The local support defaults to 12 samples, and `expected_var` takes the noise standard deviation in impedance units. Bayesian inversion selects its backend automatically.
- Rename Bayesian-weighted LASSO to `deconv_mode="adaptive_lasso"`.
- Ridge fits supplied thermal impedance at its original timestamps with zero model impedance at the step origin. This preserves the observed level after an early cut.
- Default to Lanczos Foster-to-Cauer conversion.

### Fixed

- Preserve the LOWESS fit center when a log-time query rounds one floating-point step past an isolated native knot.
- Sample the Fourier deconvolution kernel at signed log-time lags so a common rescaling of the physical clock preserves the recovered resistance.
- Compute the plain LASSO log-time derivative directly from its fitted Foster branches, including the response endpoints.
- Preserve Lanczos impedance for widely separated time constants and remove the fixed capacitance cutoff.
- Combine repeated Foster poles before polynomial conversion to avoid spurious Cauer rungs.
- Compare bootstrap spectra using the pointwise median of the cumulative resistance across runs.
- Refresh the RC-line solver cache when the log-time grid changes.
- Include both FFT cutoff bins and preserve DC for single-bin windows.
- Use the published theoretical and recovered resistance bounds for the structure-function score.

### Removed

- Remove Lanczos rung grouping.
- Remove `deconv_mode="auto"`.
- Remove the previous LOWESS selectors and the half-width bounds, width increment, minimum window size and minimum index options.
- Remove `opt_recalc_forward`, `total_calls`, and `fig_total_calls` from evaluation parameters.

### Migrating existing configurations

- For the old automatic ridge fit, omit `deconv_mode` or set it to `"ridge"`. If the old automatic route used a specific derivative method for Bayesian inversion, set `deconv_mode="bayesian"` and select the derivative estimator.
- Replace either former LOWESS selector with `derivative_method="lowess_sure"` and remove the retired window settings. Use `lowess_minimum_support` to set the minimum sample count explicitly.
- To reproduce the old implicit fixed ridge presets, set `ridge_penalty=0.002` and `ridge_observability_weighted=False` for unweighted ridge. For weighted ridge, set `ridge_penalty=0.006` and `ridge_observability_weighted=True`.
- Replace `deconv_mode="adaptive"` with `deconv_mode="adaptive_lasso"`. Delete `opt_recalc_forward`, `total_calls`, and `fig_total_calls` from saved configurations.

## [1.3.0] - 2025-12-22

### Added

- Agent instructions covering architecture, parameters, and workflows
- Pylint configuration with max line length and logging f-string interpolation disabled

### Changed

- Refined evaluation and bootstrap defaults with clearer time/impedance names, tuned base_num_fine, and improved parameter merging and label handling
- Standardized optimizer utilities and TransientOptimizer naming, expanded docstrings, adopted trapezoid integration, and removed the global_weight argument
- Refactored transient core/utils/mpfr/engine/filter/scripts for clearer docstrings, streamlined imports, improved logging, and cleaner MPFR arithmetic and variable naming
- Upgraded exporter stack (CSV/Figure/IO/base/figures) to return saved filenames, track failures, and log save outcomes with better resource handling
- Refreshed tests and fixtures: pytest parameterization helpers, run_evaluation_test usage, richer lasso/adaptive/bayesian cases, log_time_size/repetition tweaks, removal of MOSFET_TIM_DATA dependency, and clearer logging
- Documentation and build updates: expanded optimization techniques guidance, pytest-focused installation docs, streamlined evaluation parameter table generation, ReadTheDocs on Python 3.12, and dependency bumps in pyproject.toml

### Fixed

- UTF-8 file handling for measurements/logs, figure cleanup in StructureFigure/transient_figures, and tighter FigureExporter error handling
- Early Zth handling and bootstrap optimization flow logging made more consistent

### Removed

- global_weight optimization argument and unused MPFR utility code plus redundant comments/blank lines in transient modules
- parameterized testing dependency in favor of pytest-based parameterization

## [1.2.0] - 2025-07-21

### Added

- CHANGELOG and CONTRIBUTING documentation files
- Right sidebar table of contents for improved documentation navigation
- DeepWiki badge to README
- Support for adaptive deconvolution mode in Evaluation class
- Cross-validation support for Lasso deconvolution with `lasso_cv_folds` parameter
- Enhanced Lasso deconvolution parameters: alpha, max iterations, tolerance, and cross-validation settings
- Support for saving non-numeric data in CSV format via CSVExporter
- Scikit-learn and numba to intersphinx mapping in documentation
- Secondary y-axis for differences in BackwardsImp figures
- Weighted Lasso support in adaptive mode processing

### Changed

- Enhanced documentation structure and styling throughout
- Improved README and changelog.rst for better clarity
- Updated documentation dependencies and removed obsolete requirements files
- Corrected extra_requirements syntax in .readthedocs.yaml
- Reorganized classifiers in pyproject.toml
- Refactored user guide structure with new sections: "Getting Started", "Usage", and "Troubleshooting"
- Removed outdated user guide sections: "Advanced Workflows", "Calibration Guide", "Data Extraction", and "Data Preparation"
- Enhanced installation instructions for clarity
- Increased DPI for saved figures to improve quality via FigureExporter
- Reorganized figure registry with prefixes for improved ordering and clarity in filenames
- Changed marker style to 'x' for BackwardsImpFigure plot
- Reduced linewidth in BackwardsImpDerivFigure and BackwardsImpFigure for improved visibility
- Updated BackwardsImp figures titles and labels to reflect differences and improve clarity
- Improved overlap handling in data plotting
- Enhanced error handling in tests with better directory cleanup for permission errors
- Updated deconvolution parameters and methods for MOSFET tests
- Refined alpha range and adaptive mode bay_steps for improved performance
- Updated time constant calculation in TransientOptimizer to scale with theoretical log time
- Lasso deconvolution tolerance adjusted from 1e-4 to 1e-5 for improved convergence

### Fixed

- Preserve the reference ridge level policy when bootstrapping converted temperature or voltage data.
- DOI badge link in README.md now points to the latest identifier
- Corrected LaTeX formatting in y-axis label of DiffStrucFigure
- Added missing scikit-learn dependency in pyproject.toml
- Corrected typo from 'gaus_curve' to 'gauss_curve' in Evaluation class
- Bootstrap comparison time variable name changed from 'boot_imp_time' to 'boot_deriv_time'
- Renamed LED_lasso to TEMP_lasso in test cases for clarity
- Updated pyproject.toml license format to use modern PEP 639 SPDX format

### Removed

- instructions.md file to streamline documentation and reduce redundancy
- Obsolete requirements files

## [1.1.0] - 2025-05-03

### Added

- Support for Lasso deconvolution method using scikit-learn

### Changed

- Improved documentation organization
- Enhanced plotting capabilities
- conv_mode renamed to input_mode
- deconvolution is now controlled via deconv_mode parameter with "bayesian", "fourier", and "lasso"

### Fixed

- Various bug fixes and figure cleanup
- Multiple module in one evaluation now plot into the same window
- T3ster import mode works now

## [1.0.0] - 2025-03-02

### Added

- Initial release
- Support for thermal transient data analysis
- Network Identification by Deconvolution (NID) methods
- Structure function calculation methods: Sobhy, Lanczos, De Boor-Golub, Khatwani, and polynomial long division
- Support for Bayesian and Fourier deconvolution
- Multiple evaluation modules: Standard, Evaluation Set, Bootstrap, Optimization, Theoretical, Comparison
- CSV and image export capabilities

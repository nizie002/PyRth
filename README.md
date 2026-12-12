# PyRth 2.0

<img src="assets/images/logo.png" alt="PyRth" width="300"/>

PyRth estimates how a device heats up or cools down after a change in power.
It represents the heat path with thermal resistances and heat capacities.
It can estimate a Foster spectrum and convert it into a Cauer ladder, or fit
the ladder directly. Both give a step response, a derivative, a spectrum and
cumulative and differential structure functions. You can also use a fitted network to predict the
junction temperature under a varying power input.

[Documentation](https://pyrth.readthedocs.io/en/latest/) · [PyPI](https://pypi.org/project/PyRth/) · [Software DOI](https://doi.org/10.5281/zenodo.14965793) · [Changelog](CHANGELOG.md)

**[Explore the algorithms in the source](ALGORITHMS.md)** for the solver
inventory, equations, tests and a map of the execution path.

## Installation and first fit

Install the published package with `python -m pip install PyRth` (Python 3.12
or later). For the unreleased 2.0 code, run `python -m pip install -e .` from the
repository root.

The example fits a synthetic impedance trace with a fast and a slow thermal
response. For measured data, supply the time in seconds and thermal impedance
in K/W in the same two-column layout.

```python
import numpy as np
from PyRth import Evaluation

time = np.geomspace(1e-5, 10.0, 200)
impedance = -0.6 * np.expm1(-time / 0.008) - 1.4 * np.expm1(-time / 0.7)

analysis = Evaluation()
model = analysis.standard_module({
    "data": np.column_stack((time, impedance)),
    "input_mode": "impedance",
})
level, slope = model.predict_step(time)  # Zth and dZth/dln(t)
print(model.total_resistance, model.reconstruction_rmse)  # Both in K/W
print(model.step_fit_choice, model.structure_source)
print(model.cau_res)  # Thermal resistance of each Cauer section in K/W
```

[Run a worked example](docs/examples/first_steps.py) with two known time
constants. [Follow the numbers](docs/first_steps.rst) from the supplied
step to the thermal network. To export this view for your own data, set
`"look_at_network": True` in the dictionary and call `analysis.save_figures()`.

![Two time constants produce one broad slope peak and two equal steps in the cumulative spectrum](docs/_static/first-step-network.png)

Choose a physical description by adding one `deconv_mode` to the dictionary.

| What PyRth fits first | Mode | When to try it |
| --- | --- | --- |
| Foster spectrum | `ridge` (default) | Fit nonnegative resistances on fixed time constants. |
| Foster spectrum | `bounded_refit` | Move occupied bands and refit the total resistance. Limit time constants to the record duration. |
| Foster spectrum | `compact_foster` | Limit the number of branches for a small circuit. |
| Choice of model | `poles_or_line` | Compare movable Foster poles with uniform, two-section and tapered diffusion lines. |
| Cauer ladder | `smooth_cauer` | Fit a ladder whose heat capacity per unit resistance changes gradually. |
| Cauer ladder | `generalized_cauer` (experimental) | Allow up to two jumps in that smooth profile. |
| Log-time slope | `bayesian` | Smooth the step with LOWESS/SURE and invert the slope to estimate a Foster spectrum. |

The standard workflow also accepts temperature, calibrated voltage, and
T3Ster recordings. It uses passive ridge with a noise-selected penalty and
Lanczos Foster-to-Cauer conversion by default. The
[user guide](docs/user_guide/usage.rst) shows how to choose between
full-resolution structures, classical deconvolution and a small Foster
network. It also covers input formats, parameter sweeps, bootstrap,
optimization, prediction and exports.
The [theory guide](docs/theory.rst) describes the estimators and converters.
For the tested strengths and limitations of each route, see [Choosing a method by the quantity you need](docs/theory/method_evidence.rst).

### Following a widening heat path

With `deconv_mode="poles_or_line"`, inspect `model.step_fit_choice` to
see which description won. If it is `"tapered_diffusion_line"`, the fit estimated how
the radius changes along a diffusion line. A `model.taper_radius_ratio`
of 2 means the effective radius doubles from source to sink. The line
determines the Cauer ladder, which in turn supplies the equivalent
Foster spectrum. Other choices return `None` for the ratio.
[See how a changing area affects the step and structure](docs/theory/algorithms/poles_or_line.rst#a-heat-path-that-widens-or-narrows).

## Reproducing the benchmark

The public benchmark includes 28 measured semiconductor step responses from
14 devices and two acquisition sources. It scores predictions on held-out
time bands using the same standard fit as the example above.
Run the offline smoke check from this checkout with `python -m benchmarks.measured_transients smoke`.

[Trace inventory and attribution](benchmarks/measured_transients/INVENTORY.md) · [Benchmark commands and gallery](benchmarks/measured_transients/README.md) · [Measured results](docs/theory/algorithms/standard_step_benchmark.rst)

The six-case synthetic benchmark measures recovery of known Cauer structures,
Foster spectra, and total resistance. Run the quick tier from this checkout:

```bash
python -m benchmarks.standard_step.six_case --tier quick --out output/six-case-quick
```

It compares the default ridge fit, the opt-in bounded free-total refit
(`deconv_mode="bounded_refit"`), and LOWESS/SURE with Bayesian inversion
(`deconv_mode="bayesian", derivative_method="lowess_sure"`).
The output includes per-fit scores, paired physical changes, family-by-noise
plots and example curves. [Case definitions, scores and tiers](docs/theory/algorithms/six_case_benchmark.rst)

To compare the new methods alongside those references, run

```bash
python -m benchmarks.standard_step.six_case --tier quick --panel six_case \
  --methods poles_or_line smooth_cauer generalized_cauer bounded_refit ridge lowess_sure \
  --out output/v2-six
```

Open `structure-examples.pdf` for the four views of each selected fit
and `individual-resistances.pdf` for its individual Foster weights.
Use `focus-scores.pdf` for errors by family, `paired-changes.pdf` for
recovery of each physical change, and `family-noise.pdf` for the noise
curves and timing comparison. The `focus/` directory contains PNGs.
For a smaller comparison add `--focus weak line_interface` to the six-case
command and choose a new output directory.

Repeat the full command with `--panel graded`, `--panel device` or `--panel spreading` and a
different output directory for each. These are separate synthetic checks.

## Benchmark data wanted

We welcome measured semiconductor thermal step responses, especially from
independent laboratories and devices. We also welcome repeat acquisitions
on the same device so we can test how well a fit predicts a second recording.
To suggest a dataset, [open an issue](https://github.com/nizie002/PyRth/issues/new)
with a link to the data and the following details.

- **Measurement.** Identify the device, the controlled heating step or
  step-off from thermal equilibrium, how junction temperature was measured
  electrically, and how the thermal boundary was held stable during the trace.
- **Numerical record.** Point to the original time and thermal impedance
  columns (seconds and K/W). For temperature or voltage records, include the
  power step and any calibration needed to recover K/W. Preserve the recorded
  timestamps and describe any filtering, resampling or time shift.
- **Grouping and rights.** Identify the lab, physical devices, repeats and
  interface conditions. Link the dataset version, requested attribution and
  terms permitting redistribution of the numerical files and their extracts
  (for example, CC BY 4.0 or CC0).

The [measurement inventory](benchmarks/measured_transients/INVENTORY.md#admission-and-attribution)
shows accepted records and how paired measurements are grouped.

## Development and licensing

Install the development dependencies with `python -m pip install -e '.[dev]'`
and run `python -m pytest tests`. On Linux, compare workflow timings across
two checkouts with `python benchmarks/workflow_performance.py --base ../baseline --candidate . --output timings.json`. See the [contribution guide](CONTRIBUTING.md).
PyRth code uses the [MIT license](LICENSE.txt). The measured fixtures have
[separate data licenses](benchmarks/measured_transients/INVENTORY.md).

## Publications

1. N. J. Ziegeler and S. Schweizer, "Simplified Thermal Transient Testing: Unlocking Affordable, Open-Source Solutions," 2025 31st International Workshop on Thermal Investigations of ICs and Systems (THERMINIC), Naples, Italy, 2025, pp. 1-6, [doi: 10.1109/THERMINIC65879.2025.11216930](https://doi.org/10.1109/THERMINIC65879.2025.11216930)

2. N. J. Ziegeler and S. Schweizer, "Lanczos-based Foster-to-Cauer Transformation for Network Identification by Deconvolution," 2024 30th International Workshop on Thermal Investigations of ICs and Systems (THERMINIC), Toulouse, France, 2024, pp. 1-6, [doi: 10.1109/THERMINIC62015.2024.10732055](https://doi.org/10.1109/THERMINIC62015.2024.10732055).

3. N. J. Ziegeler, P. W. Nolte, and S. Schweizer, "Tridiagonal Approaches for Network Identification by Deconvolution," 2023 29th International Workshop on Thermal Investigations of ICs and Systems (THERMINIC), Budapest, Hungary, 2023, pp. 1-6, [doi: 10.1109/THERMINIC60375.2023.10325879](https://doi.org/10.1109/THERMINIC60375.2023.10325879).

4. N. J. Ziegeler, P. W. Nolte, and S. Schweizer, "Accuracy Comparison of T3ster-Master and Optimization-based Network Identification," 2023 29th International Workshop on Thermal Investigations of ICs and Systems (THERMINIC), Budapest, Hungary, 2023, pp. 1-6, [doi: 10.1109/THERMINIC60375.2023.10325681](https://doi.org/10.1109/THERMINIC60375.2023.10325681).

5. N. J. Ziegeler, P. W. Nolte, and S. Schweizer, "J-Fraction Approach for Calculating Thermal Structure Functions," 2022 28th International Workshop on Thermal Investigations of ICs and Systems (THERMINIC), Dublin, Ireland, 2022, pp. 1-4, [doi: 10.1109/THERMINIC57263.2022.9950656](https://doi.org/10.1109/THERMINIC57263.2022.9950656).

6. N. J. Ziegeler, P. W. Nolte, and S. Schweizer, "Optimization-Based Network Identification for Thermal Transient Measurements," _Energies_, vol. 14, no. 22, p. 7648, Nov. 2021, [doi: 10.3390/en14227648](https://doi.org/10.3390/en14227648).

7. N. J. Ziegeler, P. W. Nolte, and S. Schweizer, "Quantitative Performance Comparison of Thermal Structure Function Computations," _Energies_, vol. 14, no. 21, p. 7068, Oct. 2021, [doi: 10.3390/en14217068](https://doi.org/10.3390/en14217068).

## Contact and acknowledgements

Nils J. Ziegeler · ziegeler.nilsjonas@fh-swf.de

I would like to express my sincere gratitude to the Faculty of Electrical Power Engineering at the South Westphalia University of Applied Sciences (Fachhochschule Südwestfalen) in Soest for their academic support. My appreciation also extends to the Fraunhofer Application Center for Inorganic Phosphors in Soest, part of the Fraunhofer Institute for Microstructure of Materials and Systems IMWS, for their research collaboration. Additionally, I thank HELLA GmbH & Co. KGaA, now part of FORVIA, for their practical insights and support.

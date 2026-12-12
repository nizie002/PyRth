# Checking the adaptive ridge default

Run the following command from the repository root to compare the standard
package default with the fixed ridge penalties 0.002 and 0.006 on synthetic
networks with known thermal properties.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.standard_step.ridge_default --out ridge-results
```

The seeded check uses 64 reference networks, two sampling densities and four
noise levels. It compares zero-at-origin ridge fits to supplied impedance
on 512 paired inputs, scoring Foster spectra and Cauer structure functions.
A separate low-noise control uses LOWESS/SURE and
Bayesian inversion with the injected noise level supplied to the estimator.
The command writes per-fit rows, timings, summaries and source fingerprints.
Use the [estimator guide](../../../../docs/theory/algorithms/step_estimators.rst)
for the penalty rule and the [benchmark guide](../../../../docs/theory/algorithms/synthetic_step_benchmark.rst)
for the reference networks, scores and paired intervals.

[Grid and noise summary](summary.csv) · [Paired effects](paired-effects.csv) ·
[Low-noise control](low-noise-summary.csv) · [Run metadata](run.json)

The archived tables and their run metadata were recorded before the explicit
deconvolution settings. The replay uses the same adaptive ridge rule and
uses Bayesian inversion with the recorded 35-sample support and injected noise
standard deviation for the LOWESS/SURE control. New runs
record their own source fingerprints.

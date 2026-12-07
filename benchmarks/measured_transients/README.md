# Measured semiconductor thermal steps

Use this benchmark to check how well the standard PyRth fit predicts a gap in
a measured thermal impedance trace. The fixture contains 28 electrical thermal
transients from 14 devices at two laboratories. It runs offline with the
installed package. The [inventory](INVENTORY.md) identifies every device,
interface condition, source archive, transformation and data license. The
[manifest](manifest.json) pins the inputs and protocol.

## Run from the repository root

```sh
python -m benchmarks.measured_transients smoke
python -m benchmarks.measured_transients full --out measured-results
python -m benchmarks.measured_transients.gallery --out gallery
```

Smoke predicts the middle band of one trace per source. Full fits all 84
trace/band pairs. Use a new directory for each output. A missing or
checksum-mismatched fixture stops the run (exit 2). A failed fit keeps its
row in the report and gives the run exit status 1.

## Read the results

The fitter is `Evaluation.standard_module` with `input_mode="impedance"`
and its default estimator. Each fold holds out an inclusive interval spanning
20–32%, 45–57% or 70–82% of the log-time range. For a band with fewer than
four samples, the protocol uses a contiguous sample-index band. Training uses
distinct native samples nearest to 160 log-spaced times outside that band.
The fitter receives their original seconds and K/W. Every sample in the
withheld band is scored.

`fits.csv` gives the band endpoints, counts, held RMS in K/W and as a
percentage of the absolute median of the last five training values (floor
1e-8 K/W). It includes CPU time, measurement offset, fitted Foster resistances
and time constants. `groups.csv` and `bands.csv` give device and device/band
summaries. `run.json` records the fixture manifest and numerical environment.
For comparisons across sources, average bands within a trace, then conditions
within a device, then devices within a source. Repeated interface measurements
on one device share a group. With only two sources these results describe
within-trace interpolation. Physical layer locations need independent evidence.

The offline `gallery/gallery.html` shows native measurements, the full-trace
fit, the three held-band predictions, the fitted log-time derivative, and
cumulative and differential Cauer structure functions. Its CSV ZIP contains
native times, measurements, predictions, slopes and fitted network elements.
Fold IDs 0–2 identify the withheld predictions. A value of -1 marks a time
outside all three bands.

## Rebuild the fixtures

Obtain the exact Gong workbook and Delft chapter 5 archive from the
[versioned deposits](INVENTORY.md#admission-and-attribution), then run
`python -m benchmarks.measured_transients.convert gong.xlsx ch5.zip rebuilt-fixtures`.
The converter verifies the input digests before writing either extract.

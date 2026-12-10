# Quantitative ECG filter signal-quality pilot

## Run

From the `ml` directory:

```powershell
python scripts/evaluate_filter_signal_quality.py
```

The run configuration is [`configs/filter_quality_analysis.json`](../configs/filter_quality_analysis.json).
The analysis selects a fixed, hash-ranked, dataset-balanced sample from the
M4 **train** split (30 Shaoxing patients, 30 PTB-XL patients, and all available
Leipzig train patients), one record per dataset-scoped patient. No model or
filter outcome is used to choose records. Every filter is applied to the same
original source window; source ECG files are read only.

Outputs are placed in a new timestamped folder under
`paper_support/generated_filter_quality/run_<UTC timestamp>/`:

- `analysis_report.md`: paper-oriented method and limitations.
- `sample_manifest.csv`: exact records, dataset-scoped patient IDs, source
  headers, and deterministic selection hashes.
- `record_lead_metrics.csv`: signal-level measurements for every selected
  record, lead, and RAW/F0/F1/F2 representation.
- `quality_summary.csv`: per-dataset and pooled patient-macro means, medians,
  and patient-cluster bootstrap 95% confidence intervals.
- `paired_filter_differences.csv`: filter-vs-RAW changes with paired
  patient-cluster bootstrap intervals.
- `filter_failures.csv`: explicit filter failures, if any.
- PNG plots for PRD, QRS duration change, QRS morphology correlation, and QRS
  amplitude retention.

## Definitions and scope

- Baseline-wander component RMS is estimated from periodogram power in
  0.1–0.5 Hz. Reduction in dB is `20 log10(RMS_RAW / RMS_filtered)`.
- High-frequency component RMS uses 40–100 Hz. This band can contain ECG
  content as well as noise and is not treated as a pure noise reference.
- PRD is `100 sqrt(sum((filtered - raw)^2) / sum(raw^2))`. It measures
  difference from raw, not diagnostic quality.
- R peaks are matched to RAW detections within 50 ms. QRS morphology correlation
  uses R-aligned ±120 ms snippets; amplitude retention uses a ±80 ms peak-to-
  peak window. QRS duration and detection success use the existing project
  detector and are exploratory estimates.
- Absolute SNR is not estimated because there is no clean reference ECG or
  independent noise-only recording. The filter residual is not assumed to be
  noise.
- PR and QT are not estimated: the feature pipeline has no validated P/T-wave
  delineator or matching reference annotations. Such intervals need manual or
  expert validation before they are reported as measurements.

Results are exploratory and cannot establish clinical preservation or prove
that a filter is diagnostically superior. Shaoxing `patient_id` remains a
record-ID proxy, so true repeated-patient clustering cannot be verified for
that dataset. The balanced pilot does not represent the natural dataset
prevalence.

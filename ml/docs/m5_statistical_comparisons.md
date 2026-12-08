# M5 paired statistical comparisons

This analysis compares the frozen F0/F1/F2 × XGBoost/LightGBM/RandomForest
test predictions using the same patient-level test cohort. It does not train,
tune, choose, or serialize models.

## Reproduce the analysis

From the `ml` directory, run:

```powershell
python scripts/analyze_m5_paired_significance.py
```

The analysis inputs and pinned run IDs are in
[`configs/m5_statistical_comparisons.json`](../configs/m5_statistical_comparisons.json).
Each run creates a new directory under
`reports/m5_statistical_comparisons/run_<UTC timestamp>/`; existing outputs are
never overwritten.

## Statistical method

- Primary outcome: Macro-F1, computed separately for each classification task.
- Comparable class set: classes with test support and training support in all
  nine compared runs. A class absent from the test cohort cannot contribute to
  the estimand; `class_support.csv` records all class support and exclusions.
- Pairing: the script verifies identical dataset/sample IDs, record IDs,
  patient IDs, and true labels across all runs before inference.
- Resampling unit: `(dataset, patient_id)`. All test records/windows from one
  patient are kept together in each bootstrap draw.
- Uncertainty: 5,000 paired percentile bootstrap replicates and 95% intervals
  for each model's Macro-F1 and each paired difference.
- Effect size: absolute paired Macro-F1 difference, reported both as a fraction
  and percentage points. Positive values favor comparison A.
- Hypothesis test: two-sided centered paired-bootstrap test. Holm step-down
  correction is applied across the 108 task-level pairwise contrasts.
- Random seed: fixed in the JSON configuration.

The inference is conditional on the trained checkpoints and this one fixed
test split. It captures patient-sampling uncertainty, not training-set or
random-seed variability. A non-significant result does not demonstrate
equivalence. Sparse classes should be interpreted with the support table and
wide confidence intervals; avoid class-specific inferential claims when very
few patients support that class. M4 uses `record_id` as the Shaoxing
`patient_id` proxy, so true repeated Shaoxing patients cannot be clustered by
this analysis; if one person contributes multiple ECG records, the reported
intervals may underestimate uncertainty for that dataset.

## Outputs

- `model_metric_estimates.csv`: per-task Macro-F1 and patient-cluster bootstrap
  95% confidence intervals for each of the nine configurations.
- `paired_comparisons.csv`: within-algorithm filter comparisons and
  within-filter algorithm comparisons, paired differences, 95% intervals,
  unadjusted and Holm-adjusted p-values, and significance flags.
- `cohort_alignment.csv`: audit proving identical test cohorts for each task
  and run.
- `class_support.csv`: test record/window and patient support by class, plus
  inclusion in the comparable Macro-F1 class set.
- `analysis_config.json`: exact copy of the settings used for the run.
- `README.md`: run-specific method, cohort integrity, significance summary,
  and interpretation limits.

This analysis uses stored test predictions only. It does not modify source ECG,
feature matrices, M4 split assignments, checkpoints, or prior M5 reports.

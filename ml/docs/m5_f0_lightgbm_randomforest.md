# M5 — F0 LightGBM and Random Forest

These entry points reuse the F0 M5 validation, preprocessing, label handling,
patient split, train-only imputation, class weighting, grouped SFS, metrics,
predictions, and confusion-matrix pipeline used by F0 + XGBoost. Each run has
its own configuration and checkpoint directory. Smoke runs use train and
validation samples only; they do not use test labels.

Run each smoke check first, then launch the full run separately:

```powershell
python scripts/train_m5_f0_lightgbm.py --smoke-test
python scripts/train_m5_f0_lightgbm.py

python scripts/train_m5_f0_randomforest.py --smoke-test
python scripts/train_m5_f0_randomforest.py
```

The default configs are:

- `configs/m5_f0_lightgbm.json`
- `configs/m5_f0_randomforest.json`

Each full run creates a timestamped directory under
`checkpoints/m5_f0_lightgbm/` or `checkpoints/m5_f0_randomforest/`.
Validation and test metrics are published separately, with one model per
directory:

```text
reports/validation_metrics/F0/<algorithm>/<timestamp>.csv
reports/test_metrics/F0/<algorithm>/<timestamp>.csv
reports/m5_confusion_matrices_<run-id>/F0/<algorithm>/<task>_<split>.csv
```

The run-local `validation_metrics.csv` and `test_metrics.csv` remain complete
task-level files as well. Each published metrics CSV contains all six tasks
for exactly one condition, algorithm, and run; metrics are never merged
across model runs.

Install the optional LightGBM dependency from `requirements-training.txt`
before invoking the LightGBM entry point.

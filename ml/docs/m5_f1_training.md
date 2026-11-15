# M5 — F1 model training

The F1 entry points use the full F1 feature matrix and existing M4 patient
split. They share the same condition-aware trainer as F0: exact manifest and
filter provenance checks, train-only median imputation, class weighting,
patient-grouped SFS, six task metrics, prediction export, model serialization,
and confusion matrices.

Run a smoke check before each full training:

```powershell
python scripts/train_m5_f1_xgboost.py --smoke-test
python scripts/train_m5_f1_xgboost.py

python scripts/train_m5_f1_lightgbm.py --smoke-test
python scripts/train_m5_f1_lightgbm.py

python scripts/train_m5_f1_randomforest.py --smoke-test
python scripts/train_m5_f1_randomforest.py
```

Each script has a separate explicit configuration under `configs/m5_f1_*.json`
and writes its own timestamped checkpoint directory.

Published metrics follow the established hierarchy:

```text
reports/validation_metrics/F1/<algorithm>/<timestamp>.csv
reports/test_metrics/F1/<algorithm>/<timestamp>.csv
reports/m5_confusion_matrices_<run-id>/F1/<algorithm>/<task>_<split>.csv
```

The F1 full feature extraction contains the M4 record population. It does not
currently have a filter-specific Leipzig VT episode-window feature matrix;
the existing supplemental VT matrix is F0-only and is intentionally not
reused for F1. Therefore Rhythm VT may be unsupported in these F1 runs. The
run's class distribution and experiment manifest identify unsupported
classes. A controlled F0-versus-F1 VT comparison requires F1-specific VT
window features extracted from F1 signals.

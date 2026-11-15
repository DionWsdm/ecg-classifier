# M5 — F2 model training

The F2 entry points use the full F2 feature matrix and existing M4 patient
split. They share the condition-aware trainer used for F0/F1: exact manifest
and filter provenance checks, train-only median imputation, class weighting,
patient-grouped SFS, six task metrics, prediction export, model serialization,
and confusion matrices.

Run each smoke check before its full training run:

```powershell
python scripts/train_m5_f2_xgboost.py --smoke-test
python scripts/train_m5_f2_xgboost.py

python scripts/train_m5_f2_lightgbm.py --smoke-test
python scripts/train_m5_f2_lightgbm.py

python scripts/train_m5_f2_randomforest.py --smoke-test
python scripts/train_m5_f2_randomforest.py
```

The explicit model configs are under `configs/m5_f2_*.json`. Each run writes
to a separate timestamped directory under `checkpoints/m5_f2_<algorithm>/`.

Metrics use the established condition/model layout:

```text
reports/validation_metrics/F2/<algorithm>/<timestamp>.csv
reports/test_metrics/F2/<algorithm>/<timestamp>.csv
reports/m5_confusion_matrices_<run-id>/F2/<algorithm>/<task>_<split>.csv
```

No F2-specific Leipzig VT episode-window feature matrix is available. The F0
supplement is not reused, so Rhythm VT may be unsupported for F2. The run
metadata records classes without training support. A controlled comparison
of VT across filters requires F2-specific VT-window features.

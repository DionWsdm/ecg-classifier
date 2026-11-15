# M5 F0 + XGBoost: commands and progress

Run these commands from the project root in PowerShell. They are instructions only; they have not been executed as part of this code change.

```powershell
# 1. Create the M5 label/window manifest only if it does not already exist.
if (-not (Test-Path datasets/splits/m5_raw_training_windows.jsonl.gz)) {
    python scripts/prepare_m5_windows.py
}

# 2. Generate a separate supplemental F0 feature matrix for true Leipzig VT episode windows.
# This reads original WFDB source samples and does not modify any M4 feature matrix.
python scripts/prepare_m5_f0_vt_features.py

# 3. Smoke fit all six heads using train/validation only; no test set is accessed.
python scripts/train_m5_f0_xgboost.py --smoke-test

# 4. If the smoke test succeeds, run the full F0 + XGBoost training/evaluation.
python scripts/train_m5_f0_xgboost.py
```

The VT feature generator prints `F0 Leipzig VT windows: current/total`. During training, SFS prints `SFS step current/total` for each task, followed by a completion line per head. Model fitting runs only after its SFS loop. Run IDs create separate output directories; existing runs are not overwritten.

Rhythm uses the compact active class order NSR, sinus tachycardia, sinus bradycardia, SVT, VT, AFib. The model maps M4 codes `[0,1,2,3,4,6]` to this order; VFib code 5 is excluded from fitting and metrics. Mobitz-II remains AV-block M4 code 3; Shaoxing `2AVB2` (SNOMED CT `28189009`) maps to it. If that diagnosis conflicts with a different AV-block class on a record, the M5 target remains UNKNOWN. Leipzig VT rows are separate segment samples and keep their parent record, patient, and M4 split.

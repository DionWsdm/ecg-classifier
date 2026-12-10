# ECG Classifier — Machine Learning Workspace

This folder contains the ECG data preparation, feature extraction, classical machine-learning experiments, evaluation outputs, and supporting documentation. The project classifies 12-lead ECGs from extracted features using XGBoost, LightGBM, and Random Forest.

This README is both a project guide and a command-line runbook. Run the commands from this folder (`D:\ecg-classifier\ml`) unless stated otherwise.

## 1. What the project does

The workflow converts ECG recordings into per-lead features, joins those features with reviewed diagnosis labels and patient-level assignments, and trains one estimator for each classification task. It evaluates three filtering conditions independently:

| Condition | Filter |
|---|---|
| F0 | Zero-phase IIR Butterworth |
| F1 | FIR with a Blackman window |
| F2 | Zero-phase IIR Chebyshev Type II |

The raw feature matrix is retained as a reference condition. The current training scripts cover F0, F1, and F2; they do not mix features from different conditions in one experiment.

Each filter and model combination trains six separate tasks:

| Task | Target |
|---|---|
| Rhythm | Active model class space: NSR, sinus tachycardia, sinus bradycardia, SVT, VT, and AFib. VFib is excluded from current experiments. |
| PVC/VES | Absent or present |
| PAC/SVES | Absent or present |
| BBB | None, RBBB, or LBBB |
| AV block | None, first-degree, Mobitz I, Mobitz II, or complete block |
| ST elevation | Absent or present |

An unknown or unavailable target is encoded as `-1`. It is excluded from that task's fitting and evaluation; it is never treated as a negative diagnosis. Shaoxing `2AVB2` maps to Mobitz II. Leipzig VT training examples are complete annotated episode windows and are stored in a condition-specific supplemental feature matrix.

## 2. Feature and training method

The approved feature schema contains 168 numeric predictors: 14 signal-derived features for each of 12 leads. They include amplitude statistics (mean, standard deviation, minimum, maximum, peak-to-peak, and RMS) and waveform summaries (R-peak count, heart rate, RR statistics, valid QRS beat count, and median QRS duration). A failed or unavailable waveform measurement remains missing; it is not changed to zero.

The training pipeline:

1. Checks feature schema, labels, record and patient IDs, condition provenance, extraction status, and patient-level split integrity.
2. Excludes unknown targets separately for each classification task.
3. Fits median imputation on known-label training rows only. Validation and test rows use those same fitted values. Features entirely missing in training are excluded for that task and recorded.
4. Calculates inverse-frequency class weights from the labeled training rows. It does not automatically over- or undersample records.
5. Runs train-only Sequential Feature Selection (SFS). The configured grouped cross-validation uses two folds and dataset-scoped patient IDs; validation and test records do not select features.
6. Fits the selected estimator, uses validation data for model selection, and evaluates the final run on the independent patient-level test subset.

All settings—including random seed, model parameters, class space, missing-value handling, and SFS—are stored in JSON configuration files. Filter parameters are in `configs/filter_config.yaml`.

## 3. Repository map

| Path | Purpose |
|---|---|
| `configs/` | Preprocessing, filter, split, and per-experiment configuration. |
| `datasets/raw/` | Locally supplied source ECG datasets and metadata. |
| `datasets/processed/` | Resampled/segmented ECGs and full filtered feature extraction outputs. |
| `datasets/feature_matrices/` | Raw reference feature matrix and related prepared tables. |
| `datasets/splits/` | Saved patient assignment and ECG window manifests. Reuse the approved manifests for comparisons. |
| `src/ecg_classifier/` | Label rules, preprocessing utilities, feature dataset loading, and classical training/evaluation logic. |
| `src/preprocessing/filters.py` | Independent F0, F1, and F2 filter implementations and validation. |
| `scripts/` | Command-line tools for dataset audit, preprocessing, feature extraction, dataset preparation, training, and evaluation. |
| `tests/` | Unit tests for labels, filters, feature preparation, split integrity, and classical training. |
| `paper_support/` | Paper-oriented examples, tables, plots, and feature previews. |
| `docs/` | Technical notes and run guides. |
| `reports/` | Data audits, schemas, metrics, confusion matrices, and analysis reports. |
| `checkpoints/` | Locally generated models and per-run artifacts. This folder is ignored by Git; new training runs still write here. |

Useful entry points:

- `scripts/audit_datasets.py` — inspect locally available dataset files.
- `scripts/preprocess_datasets.py` — resample/segment and prepare ECG records under the configured preprocessing rules.
- `scripts/extract_ecg_features.py` — extract features from original ECG signals.
- `scripts/extract_filtered_feature_variants.py` — create the fixed small filter pilot.
- `scripts/prepare_m4_feature_datasets.py` — prepare raw reference features, schema, label audit, and reusable assignments from existing feature outputs.
- `scripts/prepare_m5_windows.py` — build the labeled window manifest, including complete Leipzig VT episode windows.
- `scripts/extract_filtered_feature_variants_full.py` — extract full-corpus F0/F1/F2 features in resumable batches.
- `scripts/prepare_m5_f0_vt_features.py` — generate Leipzig VT supplemental features for a selected filter condition.
- `src/ecg_classifier/m5/classical_training.py` — shared data checks, imputation, SFS, estimator fitting, metrics, and report publishing.

## 4. Install the Python environment

Python 3.10 or newer is recommended. In PowerShell:

```powershell
cd D:\ecg-classifier\ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-training.txt
```

The training dependency file includes WFDB, XGBoost, LightGBM, scikit-learn, and joblib. PyTorch is not required for the current feature-based training pipeline.

## 5. Confirm the data inputs

Training uses prepared feature files; it does not extract features again. For the F0 + XGBoost configuration, the following files must be present:

```text
datasets/processed/m5_full_filtered_v1/matrices/m4_f0_features.csv.gz
datasets/processed/m5_full_filtered_v1/extraction_status.csv.gz
datasets/processed/m5_full_filtered_v1/supplemental/m5_f0_leipzig_vt_features.csv.gz
datasets/splits/m4_feature_dataset_patient_split.jsonl
datasets/splits/m5_raw_training_windows.jsonl.gz
datasets/feature_matrices/m4_raw_features.csv.gz
reports/m4_feature_schema.csv
```

Check them in PowerShell:

```powershell
$required = @(
  "datasets/processed/m5_full_filtered_v1/matrices/m4_f0_features.csv.gz",
  "datasets/processed/m5_full_filtered_v1/extraction_status.csv.gz",
  "datasets/processed/m5_full_filtered_v1/supplemental/m5_f0_leipzig_vt_features.csv.gz",
  "datasets/splits/m4_feature_dataset_patient_split.jsonl",
  "datasets/splits/m5_raw_training_windows.jsonl.gz",
  "datasets/feature_matrices/m4_raw_features.csv.gz",
  "reports/m4_feature_schema.csv"
)
$required | ForEach-Object {
  [PSCustomObject]@{ Exists = Test-Path $_; Path = $_ }
} | Format-Table -AutoSize
```

If any required input is missing, stop and obtain or regenerate that artifact using the preparation scripts below. Do not create a replacement patient split just to make training run. Raw datasets and generated matrices may have separate access/license terms; do not add restricted source data to Git.

The inventory currently records Shaoxing, Leipzig, and PTB-XL as locally available and MIMIC-IV-ECG as absent. The commands should only target datasets whose required source files are available.

## 6. Run a training experiment

Start with a smoke test. It fits on a bounded subset, checks train/validation behavior, and skips full SFS and test evaluation:

```powershell
python scripts/train_m5_f0_xgboost.py --smoke-test
```

If the smoke test succeeds, run the complete F0 + XGBoost experiment:

```powershell
python scripts/train_m5_f0_xgboost.py
```

Progress is printed during longer feature-selection and fitting steps. The default output is a new timestamped folder under `checkpoints/m5_f0_xgboost/`. Use `--run-dir` to specify a different new output folder, or `--config` to select another JSON configuration. A run does not overwrite an existing run directory.

### Run another filter/model combination

There is one script and one JSON configuration for every supported combination. Each script trains all six tasks for its condition/model pair.

| Condition | XGBoost | LightGBM | Random Forest |
|---|---|---|---|
| F0 | `python scripts/train_m5_f0_xgboost.py` | `python scripts/train_m5_f0_lightgbm.py` | `python scripts/train_m5_f0_randomforest.py` |
| F1 | `python scripts/train_m5_f1_xgboost.py` | `python scripts/train_m5_f1_lightgbm.py` | `python scripts/train_m5_f1_randomforest.py` |
| F2 | `python scripts/train_m5_f2_xgboost.py` | `python scripts/train_m5_f2_lightgbm.py` | `python scripts/train_m5_f2_randomforest.py` |

Smoke-test the specific combination before its full run by adding `--smoke-test`, for example:

```powershell
python scripts/train_m5_f1_lightgbm.py --smoke-test
python scripts/train_m5_f1_lightgbm.py
```

Do not compare only aggregate accuracy. Review per-class precision/recall/F1, support, confusion matrices, and unavailable metrics, especially for rare diagnoses.

## 7. Prepare features from source ECGs (optional)

Only run this section when rebuilding missing preparation outputs from local source data. These jobs may take a long time and several scripts refuse to overwrite existing files. Preserve the current manifests and extraction outputs before rebuilding them.

### Inspect, preprocess, and keep patient assignments fixed

```powershell
python scripts/audit_datasets.py

python scripts/preprocess_datasets.py --dataset shaoxing
python scripts/preprocess_datasets.py --dataset leipzig
python scripts/preprocess_datasets.py --dataset ptb_xl
```

The preprocessing configuration defines the resampling, 10-second segmentation, quality checks, and normalization behavior. For a new source-data preparation, follow `docs/M3_PREPROCESSING.md` for the required order of creating a split and fitting normalization statistics. The split generator reads the processed-record manifests; the report script fits per-lead statistics from training patients only:

```powershell
python scripts/create_patient_split.py
python scripts/report_normalization.py
```

After a valid patient assignment file and processed-record manifests exist, create the label-enriched source manifest used by the later feature steps:

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_m4_baseline.py
```

These are rebuild commands, not routine training steps. Some preparation scripts refuse to overwrite existing reports, while split/preprocessing commands can rewrite their outputs. Do not rerun them over approved data for an ordinary model rerun; changing split assignments changes the experiment population.

### Extract raw and pilot features, then prepare shared tables

```powershell
$env:PYTHONPATH = "src"

# Raw per-lead and waveform features; run only if these outputs are missing.
python scripts/extract_ecg_features.py --dataset all --workers 8

# Small fixed pilot; run only if its output directory is absent.
python scripts/extract_filtered_feature_variants.py

# Create the window manifest from the existing patient assignment and annotations.
python scripts/prepare_m5_windows.py

# Combine existing outputs into feature tables and write the approved schema/split copy.
python scripts/prepare_m4_feature_datasets.py
```

### Extract full filtered features

The full runner processes F0, F1, and F2 from the configured records and writes batched outputs under `datasets/processed/m5_full_filtered_v1/`.

```powershell
# Start a new full extraction only when the output does not already exist.
python scripts/extract_filtered_feature_variants_full.py --batch-size 512

# Resume an interrupted extraction using its existing output and batch state.
python scripts/extract_filtered_feature_variants_full.py --batch-size 512 --resume
```

Create the Leipzig VT supplemental matrix for each condition that will be trained:

```powershell
python scripts/prepare_m5_f0_vt_features.py --filter-variant F0
python scripts/prepare_m5_f0_vt_features.py --filter-variant F1
python scripts/prepare_m5_f0_vt_features.py --filter-variant F2
```

For complete artifact dependencies and provenance, see `docs/m5_f0_xgboost_run.md` and the reports created by the preparation scripts.

## 8. Find the outputs

Each completed experiment writes a timestamped run directory, for example:

```text
checkpoints/m5_f0_xgboost/run_<timestamp>/
```

It contains serialized models, selected-feature lists, predictions, configuration and input hashes, audit summaries, validation metrics, test metrics, and confusion matrices.

Published metrics are separated by split, condition, model, and run:

```text
reports/validation_metrics/F0/XGBoost/<timestamp>.csv
reports/test_metrics/F0/XGBoost/<timestamp>.csv
reports/m5_confusion_matrices_<run-id>/F0/XGBoost/
```

The generated reports and checkpoints are ignored by the repository's Git configuration. They remain available locally and are not deleted when ignored. Keep or back up results that need to be submitted or shared.

## 9. Run the unit tests

From the `ml` folder in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

This runs the unit tests only; it does not launch a full-dataset extraction or model-training job.

## 10. Reproducibility and limitations

- Keep the checked-in experiment configurations and the approved patient assignment files unchanged across comparisons.
- Each condition/model run uses an explicit random seed and a new timestamped output path.
- Training, imputation, class weighting, and feature selection use training data only. Validation is for model selection; the test set is reserved for final evaluation.
- Unknown targets remain unknown. The known-label row count can differ between tasks and splits.
- The project’s Shaoxing patient identifier is currently a record-ID proxy. The split prevents proxy-ID overlap, but it cannot prove that multiple recordings from one real person were linked.
- MIMIC-IV-ECG is not present in the current local inventory. Do not assume it is included in a run unless its data and prepared features are supplied.
- Filtered features are not evidence by themselves that a filter improves diagnostic quality. Report signal-quality measures and classification results separately.

## Related documentation

- `PLAN.md` — approved research goals, feature and label definitions, and evaluation requirements.
- `CODEX.md` — implementation constraints and project conventions.
- `INVENTORY.md` — local dataset structure and availability notes.
- `docs/` — dataset, preprocessing, filter, and training notes.

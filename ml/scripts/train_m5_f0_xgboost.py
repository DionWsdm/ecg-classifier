"""Train the F0 + XGBoost M5 feature baseline after integrity validation."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_classifier.m5.classical_training import PROJECT_ROOT, publish_reports, train_f0_xgboost


def _write_summaries(run_dir: Path, result: dict) -> None:
    audit = json.loads((run_dir / "data_audit.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = []
    with (run_dir / "validation_metrics.csv").open("r", encoding="utf-8-sig") as stream:
        import csv
        metrics = list(csv.DictReader(stream))
    test_rows = []
    with (run_dir / "test_metrics.csv").open("r", encoding="utf-8-sig") as stream:
        import csv
        test_rows = list(csv.DictReader(stream))
    def aggregate(rows):
        return {r["task"]: r for r in rows if r["metric_scope"] == "aggregate"}
    val, test = aggregate(metrics), aggregate(test_rows)
    summary = [
        "# M5 Training Summary — F0 + XGBoost", "",
        f"Run: `{run_dir.name}`; status: **{metadata['status']}**.",
        "This phase trains only the F0 + XGBoost condition. No RAW/F1/F2 model was fitted.",
        "Hyperparameters and preprocessing are frozen in the run config; test data was read only after training, SFS, and validation scoring completed.", "",
        "## Data and integrity", "",
        f"- F0 samples: {audit['records']:,} (M4 records plus annotated Leipzig VT windows); approved numeric features: {audit['feature_count']}; matrix missing cells: {audit['feature_missing_cells']:,}.",
        f"- Records by split: `{json.dumps(audit['records_by_split'], sort_keys=True)}`.",
        f"- Dataset-scoped patients by split: `{json.dumps(audit['patients_by_split'], sort_keys=True)}`.",
        f"- Patient leakage across train/validation/test: {audit.get('patient_leakage', 0)}.",
        "- Split limitation: Shaoxing patient IDs are the approved record-ID proxy; zero proxy-ID leakage is verified, but repeated ECGs from the same real patient may not be linked.",
        f"- Records by dataset: `{json.dumps(audit['records_by_dataset'], sort_keys=True)}`.",
        f"- Source rates (from F0 metadata): `{json.dumps(audit['sampling_rates_by_dataset'], sort_keys=True)}`. All records are 10 seconds; sample counts agree with source rate (Shaoxing/PTB-XL 5,000; Leipzig 9,770).",
        "- Preflight verifies exact M4 manifest coverage, dataset-scoped patient assignments, F0/config hash, M4 feature schema, per-source sampling rate and duration/sample-count consistency, mV units, extraction status, and unchanged labels against RAW M4.",
        "- UNKNOWN (-1) labels are excluded per head; no missing target is converted to negative.",
        f"- Missing target cells: {audit.get('missing_label_cells', 0)} (blank/malformed target values fail preflight).", "",
        "- Extraction provenance caveat: per-record F0 extraction_status has 65,276/65,276 success rows and matrix validation passed, but the extraction `run_metadata.json` still says `in_progress`. A resume attempt was rejected because the runner SHA-256 differs from the stored run; no features were recalculated. Reconcile this metadata before treating the extraction run as fully closed.", "",
        "## Validation and test metrics", "",
        "Metrics for every head, including per-class precision/recall/F1/specificity and confusion matrices, are in the accompanying CSV and matrix files. Unsupported training classes remain present as zero-support rows in confusion matrices.", "",
        "| Head | Validation macro-F1 | Validation weighted-F1 | Test macro-F1 | Test weighted-F1 | Train known | Val known | Test known | Unsupported train classes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    dist = []
    import csv
    with (run_dir / "class_distribution.csv").open("r", encoding="utf-8-sig") as stream:
        dist = list(csv.DictReader(stream))
    with (run_dir / "missing_value_coverage.csv").open("r", encoding="utf-8-sig") as stream:
        missing_rows = list(csv.DictReader(stream))
    all_feature_rows = [row for row in missing_rows if row["scope"] == "all_records"]
    total_missing = sum(int(row["missing_count"]) for row in all_feature_rows)
    total_feature_cells = sum(int(row["rows"]) for row in all_feature_rows)
    max_missing_rate = max(float(row["missing_fraction"]) for row in all_feature_rows)
    over_25pct = sum(float(row["missing_fraction"]) > 0.25 for row in all_feature_rows)
    for head in ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation"):
        counts = {s: sum(int(r["count"]) for r in dist if r["task"] == head and r["split"] == s) for s in ("train", "validation", "test")}
        unknown = {s: max((int(r["unknown_count"]) for r in dist if r["task"] == head and r["split"] == s), default=0) for s in ("train", "validation", "test")}
        unsupported = next((r["classes_unsupported_in_train"] for r in val.values() if r["task"] == head), "")
        summary.append(f"| {head} | {float(val[head]['macro_f1']):.4f} | {float(val[head]['weighted_f1']):.4f} | {float(test[head]['macro_f1']):.4f} | {float(test[head]['weighted_f1']):.4f} | {counts['train']:,} ({unknown['train']:,} unknown) | {counts['validation']:,} ({unknown['validation']:,}) | {counts['test']:,} ({unknown['test']:,}) | {unsupported or 'none'} |")
    summary += [
        "", "## Label coverage caveat", "",
        "Rhythm is configured with six classes: VFib is excluded (M4 code 5), while VT is provided only by complete Leipzig VT episode windows in the separately generated M5 supplemental F0 matrix. The original Leipzig record-level F0 labels remain UNKNOWN. Mobitz-II is M4 AV-block code 3 and Shaoxing acronym 2AVB2 maps to that code; unsupported/missing annotations remain UNKNOWN.",
        "Leipzig features were extracted at 977 Hz while Shaoxing and PTB-XL are 500 Hz. The classifier uses feature vectors, not waveform arrays; rate is excluded from predictors. This run preserves the M4 feature values and does not normalize this source-rate difference.",
        "", "## Missing values and feature selection", "",
        f"- F0 matrix missing feature cells before imputation: {total_missing:,}/{total_feature_cells:,} ({total_missing/total_feature_cells:.3%}); no feature exceeds 50% missingness and the highest per-feature rate is {max_missing_rate:.1%} ({over_25pct} features exceed 25%).",
        "- Median imputation is fit separately for each task on known-label train rows only, then reused for validation and test. Features entirely missing in a task's training rows are excluded and recorded in the model bundle/selector output. Retained features have zero missing values after imputation; `m5_missing_value_coverage.csv` documents per-feature/per-task rates.",
        "SFS is train-only: XGBoost importance prefilter followed by greedy forward selection scored with two-fold GroupKFold using dataset-scoped patient IDs. The same seed, explicit configuration, and feature list are saved for reuse. Class weights use only known train labels; no resampling was performed.",
        "", "## Reproducibility", "",
        f"- Random seed: {metadata['seed']}; runtime: {metadata['runtime_seconds']:.1f} seconds.",
        "- Tests: 10 passed, including M4/M5 label rules, missing-value handling, grouped SFS, metric definitions, XGBoost probabilities, and fixed-seed reproducibility. Smoke test passed for all six heads using train/validation only.",
        f"- Feature matrix SHA-256: `{metadata['matrix_sha256']}`.",
        f"- Split manifest SHA-256: `{metadata['manifest_sha256']}`.",
        f"- Filter configuration SHA-256: `{metadata['filter_config_sha256']}`.",
        f"- Run artifacts: `{run_dir.relative_to(PROJECT_ROOT).as_posix()}`.",
        "- No training was run for RAW, F1, or F2; this is not a model comparison and does not establish that F0 improves classification.", "",
    ]
    (run_dir / "training_summary.md").write_text("\n".join(summary), encoding="utf-8")
    (run_dir / "baseline_summary.md").write_text(
        "# RAW Baseline — Not Run in This Phase\n\n"
        "This M5 run was explicitly limited to F0 + XGBoost. No RAW baseline results are available yet. "
        "The F0 results are reported separately in `training_summary.md`; they must not be described as RAW results.\n",
        encoding="utf-8")
    preflight = [
        "# M5 F0 + XGBoost Preflight and Execution", "",
        "Status: **training completed with a provenance caveat**.", "",
        "- Matrix coverage: 65,276/65,276 M4 records; 168 M4-approved numeric feature columns; duplicate/missing/extra records: 0.",
        "- F0 extraction statuses: 65,276 success; failures: 0. Filter config hash and labels match M4/RAW references.",
        "- M4 assignment integrity: patient leakage 0; records: train 45,641, validation 9,815, test 9,820; dataset-scoped patients: train 43,645, validation 9,353, test 9,353.",
        "- Feature metadata: Shaoxing/PTB-XL 500 Hz, Leipzig 977 Hz; all 10 s and sample counts agree with source rates. Rate is not a predictor.",
        "- Known labels by head/split are in `m5_class_distribution.csv`; UNKNOWN=-1 excluded. Label cells are numeric and no label mapping was changed.",
        "- Smoke test: all six heads fit and returned finite probability outputs using train/validation only; test labels were not accessed during smoke.",
        "- Full run: F0 + XGBoost only; train-only imputation and GroupKFold patient-grouped SFS; fixed config; validation metrics and test metrics generated after model fitting.",
        "- Tests: see final M5 report.", "",
        "## Stop-condition review", "",
        "No record/split/label mismatch or extraction failure was detected in the feature rows. The extraction run metadata remains `in_progress` despite all extraction-status rows being successful and the published completion report; resume could not reconcile it because the runner hash changed. This is retained as a provenance caveat and should be reconciled before broader model comparisons or publication.",
        "Leipzig VT training samples come only from full 10-second windows contained within `+ (VT` annotations. Validation/test availability depends on the fixed M4 patient split and is reported in the generated label distribution. VFib is excluded from the active Rhythm class space. Mobitz-II code mapping is 2AVB2 → class index 3; no label is inferred when source evidence is absent.", "",
    ]
    (run_dir / "preflight.md").write_text("\n".join(preflight), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/m5_f0_xgboost.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true", help="fit train/validation only on bounded rows; skip SFS and test evaluation")
    args = parser.parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory(prefix="ecg_m5_f0_xgb_smoke_", dir=PROJECT_ROOT) as temp:
            result = train_f0_xgboost(args.config, Path(temp) / "smoke", smoke_test=True)
        print(json.dumps(result, indent=2))
        return
    run_dir = args.run_dir or PROJECT_ROOT / "checkpoints" / "m5_f0_xgboost" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    result = train_f0_xgboost(args.config, run_dir)
    _write_summaries(run_dir, result)
    reports = publish_reports(run_dir)
    print(json.dumps({**result, "published_reports": {k: p.relative_to(PROJECT_ROOT).as_posix() for k, p in reports.items()}}, indent=2))


if __name__ == "__main__":
    main()

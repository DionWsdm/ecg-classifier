"""Recompute frozen-run metrics from saved predictions; performs no fitting."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecg_classifier.m4.feature_dataset import CLASS_COUNTS, HEADS
from ecg_classifier.m5.classical_training import _write_csv, evaluate_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    label_names = config["label_space"]
    outputs: dict[str, list[dict]] = {"validation": [], "test": []}
    for split in outputs:
        for head in HEADS:
            pred_path = run_dir / "predictions" / f"F0_XGBoost_{head}_predictions.csv"
            with pred_path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            rows = [row for row in rows if row["split"] == split]
            if not rows:
                raise ValueError(f"missing saved {split} predictions for {head}")
            old_metrics_path = run_dir / f"{split}_metrics.csv"
            with old_metrics_path.open("r", encoding="utf-8-sig", newline="") as stream:
                all_metrics = list(csv.DictReader(stream))
            task_row = next(row for row in all_metrics if row["task"] == head and row["metric_scope"] == "aggregate")
            supported = [int(value) for value in task_row["classes_supported_in_train"].split(";") if value]
            y_true = [int(row["y_true"]) for row in rows]
            y_pred = [int(row["y_pred"]) for row in rows]
            probs = [[float(row[f"prob_{i}_{label_names[head][i]}"]) for i in supported] for row in rows]
            import numpy as np
            evaluated, matrix = evaluate_task(np.asarray(y_true), np.asarray(y_pred), np.asarray(probs), np.asarray(supported), CLASS_COUNTS[head])
            base = {key: task_row[key] for key in ("experiment_id", "condition", "algorithm", "task", "split", "known_support", "unknown_excluded", "feature_count_input", "feature_count_after_imputer", "selected_feature_count", "classes_supported_in_train", "classes_unsupported_in_train")}
            outputs[split].append({**base, "metric_scope": "aggregate", "class_index": "", "class_name": "", **evaluated["aggregate"]})
            for entry in evaluated["per_class"]:
                index = entry["class_index"]
                outputs[split].append({**base, "metric_scope": "per_class", "class_name": label_names[head][index], **entry})
    # Preserve the first report version, then make the main run metrics use the corrected definition.
    for split in outputs:
        original = run_dir / f"{split}_metrics.csv"
        initial = run_dir / f"{split}_metrics_pre_specificity_fix.csv"
        if not initial.exists():
            shutil.copy2(original, initial)
    _write_csv(run_dir / "validation_metrics_final_v2.csv", outputs["validation"])
    _write_csv(run_dir / "test_metrics_final_v2.csv", outputs["test"])
    for split in outputs:
        (run_dir / f"{split}_metrics.csv").write_bytes((run_dir / f"{split}_metrics_final_v2.csv").read_bytes())
        (ROOT / "reports" / f"m5_{split}_metrics.csv").write_bytes((run_dir / f"{split}_metrics.csv").read_bytes())
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_m5_f0_xgboost import _write_summaries
    _write_summaries(run_dir, {})
    with (run_dir / "experiment_manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        experiments = list(csv.DictReader(stream))
    for experiment in experiments:
        head = experiment["task"]
        experiment["validation_metrics_json"] = json.dumps(next(row for row in outputs["validation"] if row["task"] == head and row["metric_scope"] == "aggregate"), sort_keys=True)
        experiment["test_metrics_json"] = json.dumps(next(row for row in outputs["test"] if row["task"] == head and row["metric_scope"] == "aggregate"), sort_keys=True)
    if not (run_dir / "experiment_manifest_pre_metrics.csv").exists():
        shutil.copy2(run_dir / "experiment_manifest.csv", run_dir / "experiment_manifest_pre_metrics.csv")
    _write_csv(run_dir / "experiment_manifest_final.csv", experiments)
    (run_dir / "experiment_manifest.csv").write_bytes((run_dir / "experiment_manifest_final.csv").read_bytes())
    for report, target_name in (("training_summary.md", "m5_training_summary.md"),
                                ("baseline_summary.md", "m5_raw_baseline_summary.md"),
                                ("preflight.md", "m5_f0_xgboost_preflight.md")):
        target = ROOT / "reports" / target_name
        target.write_bytes((run_dir / report).read_bytes())
    (ROOT / "reports" / "m5_experiment_manifest.csv").write_bytes((run_dir / "experiment_manifest.csv").read_bytes())
    summary = {
        "run_id": run_dir.name,
        "evaluation": "recomputed from frozen saved predictions; no model fitting, tuning, or threshold selection",
        "binary_specificity": "TN/(TN+FP) with Present as positive class",
        "metrics": {split: {head: next(row for row in rows if row["task"] == head and row["metric_scope"] == "aggregate") for head in HEADS} for split, rows in outputs.items()},
    }
    (run_dir / "metric_recalculation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": "metrics_recomputed", "run_dir": str(run_dir), "test_specificity": {head: summary["metrics"]["test"][head]["specificity"] for head in ("pvc", "pac", "st_elevation")}}, indent=2))


if __name__ == "__main__":
    main()

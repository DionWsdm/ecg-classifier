#!/usr/bin/env python3
"""Paired patient-cluster bootstrap analysis of frozen M5 test predictions.

This script does not train models, modify M4/M5 artifacts, or select models.
It reads the explicitly pinned run IDs in configs/m5_statistical_comparisons.json
and writes each analysis to a new timestamped reports directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALGORITHM_SLUG = {
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "RandomForest": "randomforest",
}
CONDITIONS = ("F0", "F1", "F2")
ALGORITHMS = ("XGBoost", "LightGBM", "RandomForest")
REQUIRED_PREDICTION_COLUMNS = {
    "dataset", "record_id", "sample_id", "patient_id", "split", "task", "y_true", "y_pred"
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_PREDICTION_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing prediction columns {sorted(missing)}")
        return list(reader)


def _read_run_manifest(run_dir: Path, condition: str, algorithm: str) -> tuple[list[dict[str, str]], str]:
    path = run_dir / "experiment_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run manifest not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty run manifest: {path}")
    if any(row.get("status") != "complete" for row in rows):
        raise ValueError(f"Run is incomplete: {path}")
    if any(row.get("condition") != condition or row.get("algorithm") != algorithm for row in rows):
        raise ValueError(f"Condition/algorithm mismatch in {path}")
    hashes = {row.get("split_manifest_sha256", "") for row in rows}
    if len(hashes) != 1 or not next(iter(hashes)):
        raise ValueError(f"Inconsistent or missing split manifest hash in {path}")
    return rows, next(iter(hashes))


def _load_run_predictions(config: dict[str, Any]) -> tuple[dict[tuple[str, str, str], list[dict[str, str]]], str]:
    loaded: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    split_hashes: set[str] = set()
    for condition in CONDITIONS:
        for algorithm in ALGORITHMS:
            run_id = config["runs"][condition][algorithm]
            run_dir = PROJECT_ROOT / "checkpoints" / f"m5_{condition.lower()}_{ALGORITHM_SLUG[algorithm]}" / f"run_{run_id}"
            _manifest, split_hash = _read_run_manifest(run_dir, condition, algorithm)
            split_hashes.add(split_hash)
            for task in config["tasks"]:
                filename = f"{condition}_{algorithm}_{task}_predictions.csv"
                rows = _read_csv(run_dir / "predictions" / filename)
                selected = [row for row in rows if row.get("split") == config["split"] and row.get("task") == task]
                if not selected:
                    raise ValueError(f"No {config['split']} predictions for {condition}/{algorithm}/{task}")
                loaded[(condition, algorithm, task)] = selected
    if len(split_hashes) != 1:
        raise ValueError(f"Runs do not share one M4 split manifest: {sorted(split_hashes)}")
    return loaded, next(iter(split_hashes))


def _sample_key(row: dict[str, str]) -> tuple[str, str]:
    return (row["dataset"].strip().upper(), row["sample_id"].strip())


def _validate_aligned_cohort(
    config: dict[str, Any], predictions: dict[tuple[str, str, str], list[dict[str, str]]]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    task_rows: dict[str, list[dict[str, Any]]] = {}
    alignment_rows: list[dict[str, Any]] = []
    for task in config["tasks"]:
        reference_key = (CONDITIONS[0], ALGORITHMS[0], task)
        reference = predictions[reference_key]
        reference_map: dict[tuple[str, str], dict[str, Any]] = {}
        for row in reference:
            key = _sample_key(row)
            if key in reference_map:
                raise ValueError(f"Duplicate sample key in {reference_key}: {key}")
            if not row["patient_id"].strip():
                raise ValueError(f"Missing patient ID in {reference_key}: {key}")
            reference_map[key] = {
                "dataset": key[0], "sample_id": key[1], "record_id": row["record_id"],
                "patient_id": row["patient_id"].strip(), "y_true": int(row["y_true"]),
            }

        for (condition, algorithm, item_task), rows in predictions.items():
            if item_task != task:
                continue
            current_map: dict[tuple[str, str], dict[str, str]] = {}
            for row in rows:
                key = _sample_key(row)
                if key in current_map:
                    raise ValueError(f"Duplicate sample key in {(condition, algorithm, task)}: {key}")
                current_map[key] = row
            missing = set(reference_map) - set(current_map)
            extra = set(current_map) - set(reference_map)
            metadata_mismatch = 0
            for key in set(reference_map) & set(current_map):
                baseline = reference_map[key]
                candidate = current_map[key]
                if (candidate["record_id"] != baseline["record_id"]
                        or candidate["patient_id"].strip() != baseline["patient_id"]
                        or int(candidate["y_true"]) != baseline["y_true"]):
                    metadata_mismatch += 1
            alignment_rows.append({
                "task": task, "condition": condition, "algorithm": algorithm,
                "reference_condition": CONDITIONS[0], "reference_algorithm": ALGORITHMS[0],
                "reference_rows": len(reference_map), "candidate_rows": len(current_map),
                "missing_samples": len(missing), "extra_samples": len(extra),
                "patient_or_label_mismatches": metadata_mismatch,
                "aligned": not missing and not extra and metadata_mismatch == 0,
            })
        if not all(row["aligned"] for row in alignment_rows if row["task"] == task):
            raise ValueError(f"Test cohort is not aligned across all runs for task {task}")

        normalized = []
        for key, row in reference_map.items():
            true_label = row["y_true"]
            if true_label < 0:
                raise ValueError(f"Unknown label found in test predictions for {task}: {key}")
            normalized.append({**row, "cluster": f"{row['dataset']}::{row['patient_id']}"})
        task_rows[task] = normalized
    return task_rows, alignment_rows


def _fixed_class_set(
    config: dict[str, Any], task: str, rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str, str], list[dict[str, str]]],
) -> list[int]:
    labels_in_test = {int(row["y_true"]) for row in rows}
    supported_by_run: list[set[int]] = []
    for condition in CONDITIONS:
        for algorithm in ALGORITHMS:
            run_id = config["runs"][condition][algorithm]
            run_dir = PROJECT_ROOT / "checkpoints" / f"m5_{condition.lower()}_{ALGORITHM_SLUG[algorithm]}" / f"run_{run_id}"
            with (run_dir / "experiment_manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
                manifest_rows = list(csv.DictReader(stream))
            task_row = next((item for item in manifest_rows if item.get("task") == task), None)
            if task_row is None:
                raise ValueError(f"Missing task {task} in manifest {run_dir}")
            counts = json.loads(task_row.get("training_class_counts_json") or "{}")
            supported_by_run.append({int(label) for label, count in counts.items() if int(count) > 0})
    common_training_classes = set.intersection(*supported_by_run) if supported_by_run else set()
    eligible = sorted(labels_in_test & common_training_classes)
    if len(eligible) < 2:
        raise ValueError(f"Task {task} has fewer than two comparable classes: {eligible}")
    expected = len(config["tasks"][task])
    if any(label < 0 or label >= expected for label in eligible):
        raise ValueError(f"Task {task} has class index outside configured schema: {eligible}")
    return eligible


def _confusions_by_cluster(
    labels: list[int], rows: list[dict[str, Any]], predictions: dict[tuple[str, str, str], list[dict[str, str]]],
    task: str,
) -> tuple[list[str], dict[tuple[str, str], np.ndarray]]:
    class_to_index = {label: index for index, label in enumerate(labels)}
    clusters = sorted({row["cluster"] for row in rows})
    cluster_to_index = {cluster: index for index, cluster in enumerate(clusters)}
    n_classes = len(labels)
    matrices = {
        (condition, algorithm): np.zeros((len(clusters), n_classes, n_classes + 1), dtype=np.int64)
        for condition in CONDITIONS for algorithm in ALGORITHMS
    }
    for condition in CONDITIONS:
        for algorithm in ALGORITHMS:
            rows_by_key = {_sample_key(row): row for row in predictions[(condition, algorithm, task)]}
            for base_row in rows:
                pred_row = rows_by_key[(base_row["dataset"], base_row["sample_id"])]
                true = int(pred_row["y_true"])
                pred = int(pred_row["y_pred"])
                if true not in class_to_index:
                    continue
                pred_index = class_to_index.get(pred, n_classes)
                matrices[(condition, algorithm)][cluster_to_index[base_row["cluster"]], class_to_index[true], pred_index] += 1
    return clusters, matrices


def _macro_f1_from_confusion(matrix: np.ndarray) -> float:
    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    # The last column collects predictions outside the shared eligible class set.
    # Such predictions count as false negatives for their true class, but do not
    # create false positives for any eligible class.
    predicted = matrix[:, : len(tp)].sum(axis=0).astype(np.float64)
    denominator = 2.0 * tp + (support - tp) + (predicted - tp)
    f1 = np.divide(2.0 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(f1.mean())


def _bootstrap_metrics(
    cm_by_cluster: dict[tuple[str, str], np.ndarray], clusters: list[str],
    config: dict[str, Any], task: str,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], float]]:
    replicates = int(config["bootstrap_replicates"])
    seed = int(config["seed"])
    rng = np.random.default_rng(seed + sum(ord(char) for char in task))
    keys = [(condition, algorithm) for condition in CONDITIONS for algorithm in ALGORITHMS]
    observed = {key: _macro_f1_from_confusion(cm_by_cluster[key].sum(axis=0)) for key in keys}
    boot = {key: np.empty(replicates, dtype=np.float64) for key in keys}
    batch_size = 64
    n_clusters = len(clusters)
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        sample_weights = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=stop - start)
        for key in keys:
            matrices = np.einsum("bp,pij->bij", sample_weights, cm_by_cluster[key], optimize=True)
            boot[key][start:stop] = [_macro_f1_from_confusion(matrix) for matrix in matrices]
    return boot, observed


def _comparison_pairs() -> list[dict[str, str]]:
    pairs = []
    for algorithm in ALGORITHMS:
        for index, condition_a in enumerate(CONDITIONS):
            for condition_b in CONDITIONS[index + 1:]:
                pairs.append({"comparison_type": "filter", "condition_a": condition_a, "algorithm_a": algorithm,
                              "condition_b": condition_b, "algorithm_b": algorithm})
    for condition in CONDITIONS:
        for index, algorithm_a in enumerate(ALGORITHMS):
            for algorithm_b in ALGORITHMS[index + 1:]:
                pairs.append({"comparison_type": "algorithm", "condition_a": condition, "algorithm_a": algorithm_a,
                              "condition_b": condition, "algorithm_b": algorithm_b})
    return pairs


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    total = len(p_values)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (total - rank) * float(p_values[original_index]))
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted.tolist()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create empty CSV: {path}")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_analysis(config_path: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    predictions, split_hash = _load_run_predictions(config)
    task_rows, alignment_rows = _validate_aligned_cohort(config, predictions)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = PROJECT_ROOT / "reports" / "m5_statistical_comparisons" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    metric_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    pairs = _comparison_pairs()
    alpha = float(config["alpha"])
    ci_alpha = 1.0 - float(config["confidence_level"])

    for task, rows in task_rows.items():
        labels = _fixed_class_set(config, task, rows, predictions)
        clusters, cm_by_cluster = _confusions_by_cluster(labels, rows, predictions, task)
        boot, observed = _bootstrap_metrics(cm_by_cluster, clusters, config, task)
        class_names = config["tasks"][task]
        test_support = {label: sum(int(row["y_true"]) == label for row in rows) for label in range(len(class_names))}
        test_patient_support = {
            label: len({row["cluster"] for row in rows if int(row["y_true"]) == label})
            for label in range(len(class_names))
        }
        for label, name in enumerate(class_names):
            class_rows.append({"task": task, "class_index": label, "class_name": name,
                               "test_support": test_support[label], "test_patient_support": test_patient_support[label],
                               "included_in_macro_f1": label in labels,
                               "exclusion_reason": "" if label in labels else (
                                   "no test support" if test_support[label] == 0 else "not supported in training across all compared runs")})

        for condition in CONDITIONS:
            for algorithm in ALGORITHMS:
                key = (condition, algorithm)
                ci_low, ci_high = np.quantile(boot[key], [ci_alpha / 2.0, 1.0 - ci_alpha / 2.0])
                metric_rows.append({
                    "task": task, "condition": condition, "algorithm": algorithm,
                    "split": config["split"], "test_samples": len(rows), "test_patients": len(clusters),
                    "eligible_classes": ";".join(str(item) for item in labels),
                    "macro_f1": observed[key], "ci_level": config["confidence_level"],
                    "macro_f1_ci_low": float(ci_low), "macro_f1_ci_high": float(ci_high),
                    "bootstrap_replicates": config["bootstrap_replicates"], "bootstrap_unit": "dataset-scoped patient",
                })

        task_contrasts = []
        for pair in pairs:
            key_a = (pair["condition_a"], pair["algorithm_a"])
            key_b = (pair["condition_b"], pair["algorithm_b"])
            estimate_a = observed[key_a]
            estimate_b = observed[key_b]
            difference = estimate_a - estimate_b
            delta_boot = boot[key_a] - boot[key_b]
            delta_low, delta_high = np.quantile(delta_boot, [ci_alpha / 2.0, 1.0 - ci_alpha / 2.0])
            centered_null = delta_boot - difference
            p_value = (int(np.count_nonzero(np.abs(centered_null) >= abs(difference))) + 1) / (len(centered_null) + 1)
            task_contrasts.append({
                "task": task, **pair, "split": config["split"],
                "test_samples": len(rows), "test_patients": len(clusters),
                "eligible_classes": ";".join(str(item) for item in labels),
                "macro_f1_a": estimate_a, "macro_f1_b": estimate_b,
                "difference_a_minus_b": difference, "difference_percentage_points": 100.0 * difference,
                "difference_ci_low": float(delta_low), "difference_ci_high": float(delta_high),
                "difference_ci_low_percentage_points": 100.0 * float(delta_low),
                "difference_ci_high_percentage_points": 100.0 * float(delta_high),
                "effect_size": "absolute paired Macro-F1 difference",
                "p_value_paired_bootstrap_centered": p_value,
                "bootstrap_replicates": config["bootstrap_replicates"],
                "bootstrap_unit": "dataset-scoped patient",
            })
        task_contrasts = sorted(task_contrasts, key=lambda row: row["p_value_paired_bootstrap_centered"])
        adjusted = _holm_adjust([row["p_value_paired_bootstrap_centered"] for row in task_contrasts])
        for row, p_adjusted in zip(task_contrasts, adjusted):
            row["p_value_holm_global"] = p_adjusted
            row["significant_after_holm"] = p_adjusted < alpha
            comparison_rows.append(row)

    _write_csv(output_dir / "model_metric_estimates.csv", metric_rows)
    _write_csv(output_dir / "paired_comparisons.csv", comparison_rows)
    _write_csv(output_dir / "cohort_alignment.csv", alignment_rows)
    _write_csv(output_dir / "class_support.csv", class_rows)
    (output_dir / "analysis_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# M5 Paired Statistical Comparisons",
        "",
        f"- Analysis run: `{output_dir.name}`",
        f"- Split: `{config['split']}`; split manifest SHA-256: `{split_hash}`",
        f"- Statistic: Macro-F1 per task; classes with test support and training support in every compared run.",
        f"- Bootstrap: {config['bootstrap_replicates']:,} paired patient-cluster resamples; seed `{config['seed']}`; percentile {100 * config['confidence_level']:.0f}% intervals.",
        f"- Multiplicity: Holm step-down over all {len(comparison_rows)} task-level pairwise contrasts.",
        "- Test predictions are read from frozen runs; no model is fitted, tuned, or selected here.",
        "- Pairwise effect size is the absolute difference in Macro-F1 (also reported in percentage points).",
        "- P-values are two-sided centered paired-bootstrap tests. They quantify test-cohort uncertainty conditional on these fitted models; they do not capture training-set or seed variability.",
        "- Centered-bootstrap p-value: `(1 + count(|delta* - delta_observed| >= |delta_observed|)) / (B + 1)`; Holm-adjusted p-values use the full 108-test family.",
        "",
        "## Cohort integrity",
        "",
        f"All {len(alignment_rows)} task/run cohort checks passed with identical sample IDs, labels, record IDs, and dataset-scoped patient IDs.",
        "",
        "## Significance summary",
        "",
        "| Task | Pairwise contrasts | Significant after global Holm correction |",
        "|---|---:|---:|",
    ]
    for task in config["tasks"]:
        task_rows_out = [row for row in comparison_rows if row["task"] == task]
        significant_count = sum(bool(row["significant_after_holm"]) for row in task_rows_out)
        report_lines.append(f"| {task} | {len(task_rows_out)} | {significant_count} |")
    report_lines.extend([
        "",
        "## Interpretation limits",
        "",
        "These comparisons are conditional on the one fixed patient-level test split and the fitted checkpoints. Shaoxing patient IDs in M4 are record-ID proxies, so this analysis cannot verify whether multiple Shaoxing records belong to the same real person; intervals may therefore be too narrow if such repeated patients exist. A nonsignificant result is not proof of equivalence. Rare classes with few test patients have limited inferential power; consult `class_support.csv` and avoid class-specific superiority claims where support is sparse.",
        "",
        "No raw ECG, feature matrices, M4 split assignments, or existing M5 run artifacts were modified.",
    ])
    report_path = output_dir / "README.md"
    report_path.open("x", encoding="utf-8").write("\n".join(report_lines) + "\n")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "m5_statistical_comparisons.json")
    args = parser.parse_args()
    output = _run_analysis(args.config.resolve())
    print(f"Paired statistical analysis complete: {output}", flush=True)


if __name__ == "__main__":
    main()

"""Reproducible feature-based M5 training for isolated ECG conditions."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GroupKFold

from ecg_classifier.m4.feature_dataset import CLASS_COUNTS, HEADS
from ecg_classifier.m5.labels import labels_for_m5

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "validation", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _read_schema(path: Path) -> tuple[str, ...]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        fields = tuple(row["feature_column"] for row in csv.DictReader(stream)
                       if row["included_in_matrix"].strip().lower() == "true")
    if len(fields) != 168 or len(set(fields)) != len(fields):
        raise ValueError(f"expected 168 unique approved M4 features, found {len(fields)}")
    return fields


def _numeric(value: str, key: str, field: str) -> float:
    raw = (value or "").strip()
    if not raw:
        return float("nan")
    try:
        number = float(raw)
    except ValueError as exc:
        raise ValueError(f"non-numeric feature {field}={raw!r} at {key}") from exc
    return number if math.isfinite(number) else float("nan")


def load_and_validate_filter(config: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Read one filtered matrix, assert exact M4 alignment, and keep IDs outside X."""

    condition = str(config.get("condition", "")).upper()
    if condition not in {"F0", "F1", "F2"}:
        raise ValueError(f"unsupported filtered condition: {condition!r}")

    schema_path = root / config["schema"]
    manifest_path = root / config["split_manifest"]
    matrix_path = root / config["matrix"]
    raw_path = root / config["raw_reference_matrix"]
    status_path = root / config["status_manifest"]
    for path in (schema_path, manifest_path, matrix_path, raw_path, status_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    feature_columns = _read_schema(schema_path)

    assignments: dict[tuple[str, str], dict[str, str]] = {}
    for row in _read_jsonl(manifest_path):
        key = (row["dataset"].upper(), str(row["record_id"]))
        if key in assignments:
            raise ValueError(f"duplicate M4 assignment: {key}")
        assignments[key] = row
    if len(assignments) != 65276:
        raise ValueError(f"unexpected M4 manifest population: {len(assignments)} != 65,276")
    windows_path = root / config.get("window_manifest", "")
    source_label_rows: dict[tuple[str, str], dict[str, Any]] = {}
    if windows_path.is_file():
        with gzip.open(windows_path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                window = json.loads(line)
                key = (window["dataset"].upper(), str(window["record_id"]))
                # Non-Leipzig rows represent the original M4 feature window and carry source codes.
                # Leipzig rows are separate event windows handled by the supplemental feature matrix.
                if window["dataset"].upper() != "LEIPZIG":
                    source_label_rows.setdefault(key, window)
    split_patients: dict[tuple[str, str], str] = {}
    for key, row in assignments.items():
        patient_key = (key[0], str(row["patient_id"]))
        prior = split_patients.setdefault(patient_key, row["split"])
        if prior != row["split"]:
            raise ValueError(f"patient split leakage in manifest: {patient_key}")

    raw_labels: dict[tuple[str, str], tuple[str, ...]] = {}
    with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"dataset", "record_id", *(f"label_{h}" for h in HEADS)}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("RAW reference matrix is missing M4 label columns")
        for row in reader:
            key = (row["dataset"].upper(), row["record_id"])
            if key in assignments:
                if key in raw_labels:
                    raise ValueError(f"duplicate RAW reference row: {key}")
                raw_labels[key] = tuple(row[f"label_{h}"] for h in HEADS)
    if set(raw_labels) != set(assignments):
        raise ValueError(f"RAW label reference coverage mismatch: {len(raw_labels)} vs {len(assignments)}")

    status_counts: Counter[str] = Counter()
    status_records: dict[str, set[tuple[str, str]]] = defaultdict(set)
    with gzip.open(status_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["condition"].upper() != condition:
                continue
            key = (row["dataset"].upper(), row["record_id"])
            if key not in assignments:
                raise ValueError(f"{condition} extraction status outside M4 manifest: {key}")
            status_counts[row["status"]] += 1
            status_records[row["status"]].add(key)
    if status_counts != Counter({"success": len(assignments)}) or status_records["success"] != set(assignments):
        raise ValueError(f"{condition} extraction status is not exactly successful for the manifest: {dict(status_counts)}")

    xs: list[list[float]] = []
    labels: dict[str, list[int]] = {head: [] for head in HEADS}
    metadata: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    dataset_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    sampling_rates: dict[str, Counter[str]] = defaultdict(Counter)
    feature_missing = np.zeros(len(feature_columns), dtype=np.int64)
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        required = set(feature_columns) | {"filter_variant", "filter_config_sha256", "dataset", "record_id", "patient_id", "patient_id_source", "split", "record_valid", "sampling_rate_hz", "window_duration_seconds", "sample_count", "units"} | {f"label_{h}" for h in HEADS}
        if not required.issubset(fields):
            raise ValueError(f"{condition} matrix missing required fields: {sorted(required-fields)[:20]}")
        expected_filter_hash = _sha256(root / config["filter_config"])
        for row in reader:
            key = (row["dataset"].upper(), row["record_id"])
            if key in seen:
                raise ValueError(f"duplicate {condition} feature row: {key}")
            if key not in assignments:
                raise ValueError(f"{condition} row is not assigned in M4 split manifest: {key}")
            seen.add(key)
            assignment = assignments[key]
            for name in ("patient_id", "split"):
                if str(row[name]) != str(assignment[name]):
                    raise ValueError(f"{condition} {name} mismatch for {key}: {row[name]} != {assignment[name]}")
            if row["filter_variant"] != condition or row["filter_config_sha256"] != expected_filter_hash:
                raise ValueError(f"filter condition/config mismatch for {key}")
            if row["record_valid"].strip().lower() != "true":
                raise ValueError(f"manifest record marked invalid in {condition} matrix: {key}")
            rate = float(row["sampling_rate_hz"])
            duration = float(row["window_duration_seconds"])
            sample_count = int(float(row["sample_count"]))
            expected_rates = {"SHAOXING": 500.0, "LEIPZIG": 977.0, "PTB_XL": 500.0}
            if not math.isfinite(rate) or rate <= 0 or rate != expected_rates.get(key[0]):
                raise ValueError(f"unknown or inconsistent sampling rate for source {key[0]} at {key}: {rate}")
            if duration != 10.0 or sample_count != int(round(rate * duration)):
                raise ValueError(f"unexpected {condition} duration/sample count at {key}: {rate} Hz, {duration} sec, {sample_count}")
            if row["units"] != "mV":
                raise ValueError(f"unexpected {condition} signal units at {key}: {row['units']}")
            actual_labels = tuple(row[f"label_{h}"] for h in HEADS)
            if actual_labels != raw_labels[key]:
                raise ValueError(f"M4 label changed in {condition} output for {key}")
            values = [_numeric(row[column], f"{key[0]}/{key[1]}", column) for column in feature_columns]
            feature_missing += np.isnan(values)
            xs.append(values)
            effective_labels = dict(zip(HEADS, (int(value) for value in actual_labels)))
            source_row = source_label_rows.get(key)
            if source_row is not None:
                # Apply owner-approved M5 evidence rules on a copy; the M4 matrices stay untouched.
                overlay, conflicts = labels_for_m5({**source_row, "dataset": key[0], "labels": effective_labels})
                if "av_block" in conflicts:
                    overlay["av_block"] = -1
                effective_labels = overlay
            for head, raw in effective_labels.items():
                label = int(raw)
                if label != -1 and not 0 <= label < CLASS_COUNTS[head]:
                    raise ValueError(f"invalid M4 label {head}={label} for {key}")
                labels[head].append(label)
            metadata.append({"dataset": key[0], "record_id": key[1], "sample_id": key[1], "patient_id": str(row["patient_id"]), "split": row["split"], "sample_kind": "m4_record"})
            dataset_counts[key[0]] += 1
            split_counts[row["split"]] += 1
            sampling_rates[key[0]][row["sampling_rate_hz"]] += 1
    if seen != set(assignments):
        missing = sorted(set(assignments)-seen)
        raise ValueError(f"{condition} matrix is missing {len(missing)} M4 records; first={missing[:5]}")

    X = np.asarray(xs, dtype=np.float64)
    y = {head: np.asarray(values, dtype=np.int64) for head, values in labels.items()}
    # Add separately generated feature rows for complete, annotated Leipzig VT windows.
    # They are M5-only samples; the M4 feature matrices and labels remain untouched.
    supplementary_paths = [root / path for path in config.get("supplemental_feature_matrices", [])]
    supplemental_matrix_hashes: dict[str, str] = {}
    expected_vt_segments: dict[str, dict[str, Any]] = {}
    if supplementary_paths:
        if not windows_path.is_file():
            raise FileNotFoundError(f"M5 window manifest required for supplemental rows: {windows_path}")
        with gzip.open(windows_path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                window = json.loads(line)
                if window["dataset"].upper() == "LEIPZIG" and int(window["labels"]["rhythm"]) == 4:
                    record_key = ("LEIPZIG", str(window["record_id"]))
                    assignment = assignments.get(record_key)
                    if assignment is None:
                        raise ValueError(f"Leipzig VT window record is absent from the approved M4 manifest: {record_key}")
                    if (str(assignment["patient_id"]) != str(window["patient_id"])
                            or assignment["split"] != window["split"]):
                        raise ValueError(f"Leipzig VT window patient/split differs from the approved M4 assignment: {window['segment_id']}")
                    expected_vt_segments[window["segment_id"]] = window
        found_vt_segments: set[str] = set()
        expected_filter_hash = _sha256(root / config["filter_config"])
        for extra_path in supplementary_paths:
            if not extra_path.is_file():
                raise FileNotFoundError(f"run scripts/prepare_m5_f0_vt_features.py --filter-variant {condition} first; supplemental matrix missing: {extra_path}")
            with gzip.open(extra_path, "rt", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                required = set(feature_columns) | {"filter_variant", "filter_config_sha256", "dataset", "record_id", "segment_id", "patient_id", "split", "window_start_seconds", *(f"label_{h}" for h in HEADS)}
                if not required.issubset(reader.fieldnames or ()):
                    raise ValueError(f"supplemental VT feature schema is incomplete: {extra_path}")
                for row in reader:
                    segment = row["segment_id"]
                    if segment in found_vt_segments or segment not in expected_vt_segments:
                        raise ValueError(f"unexpected or duplicate Leipzig VT segment {segment}")
                    window = expected_vt_segments[segment]
                    if row["filter_variant"] != condition or row["filter_config_sha256"] != expected_filter_hash:
                        raise ValueError(f"supplemental filter provenance mismatch for {segment}")
                    if row["dataset"].upper() != "LEIPZIG" or row["record_id"] != window["record_id"] or row["patient_id"] != window["patient_id"] or row["split"] != window["split"]:
                        raise ValueError(f"supplemental segment metadata differs from M5 window manifest: {segment}")
                    values = [_numeric(row[column], f"LEIPZIG/{segment}", column) for column in feature_columns]
                    X = np.vstack((X, np.asarray(values, dtype=np.float64)))
                    labels_for_segment = {}
                    for head in HEADS:
                        raw_code = int(row[f"label_{head}"])
                        allowed = config["label_codes"][head]
                        if raw_code != -1 and raw_code not in allowed:
                            raise ValueError(f"M5 code {raw_code} for {head} is excluded or invalid at {segment}")
                        labels_for_segment[head] = raw_code
                        y[head] = np.append(y[head], raw_code)
                    if labels_for_segment["rhythm"] != 4 or any(labels_for_segment[h] != -1 for h in HEADS if h != "rhythm"):
                        raise ValueError(f"supplemental row must label VT only: {segment}")
                    metadata.append({"dataset": "LEIPZIG", "record_id": row["record_id"], "sample_id": segment,
                                     "patient_id": row["patient_id"], "split": row["split"],
                                     "window_start_seconds": row["window_start_seconds"], "sample_kind": "leipzig_vt_episode_window"})
                    dataset_counts["LEIPZIG"] += 1
                    split_counts[row["split"]] += 1
                    found_vt_segments.add(segment)
            supplemental_matrix_hashes[extra_path.relative_to(root).as_posix()] = _sha256(extra_path)
        if found_vt_segments != set(expected_vt_segments):
            raise ValueError(f"Leipzig VT feature coverage mismatch: expected {len(expected_vt_segments)}, got {len(found_vt_segments)}")
    meta = tuple(metadata)
    # Convert M4 categorical codes into the compact model indices configured for this run.
    for head in HEADS:
        code_order = config["label_codes"][head]
        remap = {int(code): index for index, code in enumerate(code_order)}
        remapped = []
        for value in y[head]:
            value = int(value)
            if value == -1:
                remapped.append(-1)
            elif value in config.get("excluded_label_codes", {}).get(head, []):
                remapped.append(-1)
            elif value in remap:
                remapped.append(remap[value])
            else:
                raise ValueError(f"label code {value} for {head} is unsupported by configured class order")
        y[head] = np.asarray(remapped, dtype=np.int64)
    indices = {split: np.asarray([i for i, row in enumerate(meta) if row["split"] == split], dtype=np.int64) for split in SPLITS}
    if any(len(indices[split]) == 0 for split in SPLITS):
        raise ValueError(f"one or more M4 splits have no {condition} rows")
    return {
        "X": X, "y": y, "metadata": meta, "feature_columns": feature_columns,
        "indices": indices, "manifest": assignments, "dataset_counts": dict(dataset_counts),
        "split_counts": dict(split_counts), "sampling_rates": {k: dict(v) for k, v in sampling_rates.items()}, "patient_counts": {
            split: len({(meta[i]["dataset"], meta[i]["patient_id"]) for i in ix}) for split, ix in indices.items()
        }, "patient_leakage": 0, "feature_missing_counts": feature_missing, "matrix_sha256": _sha256(matrix_path),
        "supplemental_matrix_hashes": supplemental_matrix_hashes,
        "schema_sha256": _sha256(schema_path), "manifest_sha256": _sha256(manifest_path),
        "filter_config_sha256": expected_filter_hash, "condition": condition,
    }


def load_and_validate_f0(config: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Backward-compatible F0 loader."""
    if str(config.get("condition", "")).upper() != "F0":
        raise ValueError("load_and_validate_f0 requires condition=F0")
    return load_and_validate_filter(config, root)


def class_distribution(data: dict[str, Any], label_space: dict[str, list[str]],
                       algorithm: str = "XGBoost", condition: str = "F0") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        indices = data["indices"][split]
        for head in HEADS:
            labels = data["y"][head][indices]
            counts = Counter(int(x) for x in labels if x >= 0)
            for index, name in enumerate(label_space[head]):
                rows.append({"condition": condition, "algorithm": algorithm, "split": split, "task": head,
                             "class_index": index, "class_name": name, "count": counts[index],
                             "unknown_count": int(np.sum(labels == -1)), "known_count": int(np.sum(labels >= 0))})
    return rows


def _new_xgb(n_classes: int, params: dict[str, Any], seed: int):
    from xgboost import XGBClassifier
    config = dict(params)
    config.update({"random_state": int(seed), "n_estimators": int(params["n_estimators"]), "verbosity": 0})
    config["objective"] = "binary:logistic" if n_classes == 2 else "multi:softprob"
    config["eval_metric"] = "logloss" if n_classes == 2 else "mlogloss"
    if n_classes > 2:
        config["num_class"] = int(n_classes)
    return XGBClassifier(**config)


def _new_estimator(algorithm: str, n_classes: int, params: dict[str, Any], seed: int):
    """Build a binary or multiclass estimator from the centralized config."""
    if algorithm == "XGBoost":
        return _new_xgb(n_classes, params, seed)
    if algorithm == "LightGBM":
        from lightgbm import LGBMClassifier
        config = dict(params)
        config.update({
            "objective": "binary" if n_classes == 2 else "multiclass",
            "random_state": int(seed),
            "n_jobs": int(params.get("n_jobs", 1)),
            "verbosity": -1,
        })
        if n_classes > 2:
            config["num_class"] = int(n_classes)
        return LGBMClassifier(**config)
    if algorithm == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        config = dict(params)
        config.update({"random_state": int(seed), "n_jobs": int(params.get("n_jobs", 1))})
        return RandomForestClassifier(**config)
    raise ValueError(f"unsupported M5 algorithm: {algorithm}")


def _model_prediction(model: Any, method: str, values: np.ndarray) -> np.ndarray:
    """Call sklearn-style prediction while suppressing LightGBM's benign ndarray-name warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"X does not have valid feature names, but LGBMClassifier was fitted with feature names",
            category=UserWarning,
        )
        return getattr(model, method)(values)


def _balanced_sample_weights(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    counts = Counter(int(v) for v in y)
    k = len(classes)
    return np.asarray([len(y) / (k * counts[int(v)]) for v in y], dtype=np.float64)


def _class_indices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.asarray(sorted(set(int(v) for v in y)), dtype=np.int64)
    encoded = np.searchsorted(classes, y)
    return classes, encoded.astype(np.int64)


def _train_only_impute(X_train: np.ndarray, X_other: np.ndarray) -> tuple[np.ndarray, np.ndarray, SimpleImputer, np.ndarray]:
    observed = ~np.all(np.isnan(X_train), axis=0)
    if not np.any(observed):
        raise ValueError("all approved features are missing for this task's training records")
    imputer = SimpleImputer(strategy="median")
    train_values = imputer.fit_transform(X_train[:, observed])
    other_values = imputer.transform(X_other[:, observed])
    if not np.isfinite(train_values).all() or not np.isfinite(other_values).all():
        raise ValueError("imputation produced a non-finite model input")
    return train_values, other_values, imputer, observed


def _feature_prefilter(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int,
                       candidate_count: int, algorithm: str = "XGBoost") -> np.ndarray:
    classes, encoded = _class_indices(y)
    estimator = _new_estimator(algorithm, len(classes), params, seed)
    estimator.fit(X, encoded, sample_weight=_balanced_sample_weights(encoded, np.arange(len(classes))))
    importance = np.asarray(estimator.feature_importances_, dtype=float)
    # Stable ordering resolves equal/zero gain by the approved M4 schema order.
    ranking = np.lexsort((np.arange(len(importance)), -importance))
    return np.sort(ranking[:min(candidate_count, X.shape[1])])


def _grouped_forward_sfs(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, candidate_indices: np.ndarray,
    n_select: int, params: dict[str, Any], seed: int,
    algorithm: str = "XGBoost",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Greedy forward SFS on training rows, scored with patient-grouped folds."""

    if len(set(groups.tolist())) < 2:
        raise ValueError("SFS requires at least two dataset-scoped training patients")
    classes, encoded = _class_indices(y)
    n_splits = min(2, len(set(groups.tolist())))
    folds = list(GroupKFold(n_splits=n_splits).split(X, encoded, groups))
    selected: list[int] = []
    remaining = list(int(i) for i in candidate_indices)
    trace: list[dict[str, Any]] = []
    target = min(n_select, len(remaining))
    for step in range(target):
        scored: list[tuple[float, int]] = []
        for candidate in remaining:
            subset = selected + [candidate]
            scores = []
            for train_ix, valid_ix in folds:
                model = _new_estimator(algorithm, len(classes), params, seed)
                model.fit(X[train_ix][:, subset], encoded[train_ix],
                          sample_weight=_balanced_sample_weights(encoded[train_ix], np.arange(len(classes))))
                pred = _model_prediction(model, "predict", X[valid_ix][:, subset]).astype(int)
                scores.append(f1_score(encoded[valid_ix], pred, labels=np.arange(len(classes)), average="macro", zero_division=0))
            scored.append((float(np.mean(scores)), candidate))
        scored.sort(key=lambda item: (-item[0], item[1]))
        score, best = scored[0]
        selected.append(best)
        remaining.remove(best)
        trace.append({"step": step + 1, "feature_index": best, "cv_macro_f1": score,
                      "candidates_evaluated": len(scored), "folds": n_splits})
        print(f"SFS step {step + 1}/{target}: feature_index={best}, grouped_cv_macro_f1={score:.5f}", flush=True)
    return np.asarray(selected, dtype=np.int64), trace


def _safe_auc(y_true: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, binary: bool) -> tuple[float | None, float | None]:
    if len(np.unique(y_true)) < 2:
        return None, None
    if binary:
        pos = int(classes[-1])
        y_binary = (y_true == pos).astype(int)
        pos_col = int(np.where(classes == pos)[0][0])
        if not np.isfinite(probabilities[:, pos_col]).all():
            return None, None
        try:
            roc = float(roc_auc_score(y_binary, probabilities[:, pos_col]))
            pr = float(average_precision_score(y_binary, probabilities[:, pos_col]))
            return (roc if math.isfinite(roc) else None,
                    pr if math.isfinite(pr) else None)
        except ValueError:
            return None, None
    # Multiclass OVR AUC is undefined if any modeled class has no positive validation/test example.
    if any(not np.any(y_true == class_code) for class_code in classes):
        return None, None
    if not np.isfinite(probabilities).all():
        return None, None
    try:
        roc = float(roc_auc_score(y_true, probabilities, labels=classes, multi_class="ovr", average="macro"))
    except ValueError:
        roc = None
    if roc is not None and not math.isfinite(roc):
        roc = None
    return roc, None


def evaluate_task(y_true: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray,
                  supported_classes: np.ndarray, total_classes: int) -> tuple[dict[str, Any], np.ndarray]:
    labels = np.arange(total_classes, dtype=np.int64)
    matrix = confusion_matrix(y_true, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=labels, zero_division=0
    )
    per_class = []
    for i in range(total_classes):
        tp = int(matrix[i, i]); fn = int(matrix[i, :].sum() - tp); fp = int(matrix[:, i].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        specificity = tn / (tn + fp) if tn + fp else None
        metric_defined = int(support[i]) > 0 and i in set(supported_classes.tolist())
        per_class.append({"class_index": i, "precision": float(precision[i]) if metric_defined else None,
                          "recall_sensitivity": float(recall[i]) if metric_defined else None,
                          "f1": float(f1[i]) if metric_defined else None,
                          "specificity": specificity if metric_defined else None, "support": int(support[i]),
                          "supported_in_train": bool(i in set(supported_classes.tolist()))})
    roc, pr = _safe_auc(y_true, probabilities, supported_classes, total_classes == 2)
    supported_eval = [i for i in range(total_classes) if support[i] > 0 and i in set(supported_classes.tolist())]
    tn = int(matrix[0, 0]) if total_classes == 2 else 0
    fp = int(matrix[0, 1]) if total_classes == 2 else 0
    fn = int(matrix[1, 0]) if total_classes == 2 else 0
    tp = int(matrix[1, 1]) if total_classes == 2 else 0
    aggregate = {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_f1": float(np.mean(f1[supported_eval])) if supported_eval else None,
        "macro_f1_all_schema_classes": float(f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predicted, labels=supported_classes, average="weighted", zero_division=0)),
        "sensitivity": tp / (tp + fn) if total_classes == 2 and tp + fn else None,
        "specificity": tn / (tn + fp) if total_classes == 2 and tn + fp else None,
        "roc_auc": roc, "pr_auc": pr, "known_support": int(len(y_true)),
        "unsupported_train_class_count": int(total_classes - len(supported_classes)),
    }
    return {"aggregate": aggregate, "per_class": per_class}, matrix


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _write_confusion(path: Path, matrix: np.ndarray, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["true\\predicted", *names])
        for name, row in zip(names, matrix):
            writer.writerow([name, *row.tolist()])


def train_classical_condition(config_path: Path, run_dir: Path, algorithm: str,
                              *, smoke_test: bool = False) -> dict[str, Any]:
    """Train one configured F0/F1/F2 feature condition with a classical estimator."""
    config_path = config_path.resolve(); run_dir = run_dir.resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite run directory {run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    condition = str(config.get("condition", "")).upper()
    if condition not in {"F0", "F1", "F2"} or config.get("algorithm") != algorithm:
        raise ValueError(f"expected an F0/F1/F2 + {algorithm} config, found {condition} + {config.get('algorithm')}")
    data = load_and_validate_filter(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "data_audit.json").write_text(json.dumps({
        "records": int(len(data["metadata"])), "records_by_dataset": data["dataset_counts"],
        "records_by_split": data["split_counts"], "patients_by_split": data["patient_counts"],
        "sampling_rates_by_dataset": data["sampling_rates"],
        "patient_leakage": data["patient_leakage"],
        "feature_count": len(data["feature_columns"]), "feature_missing_cells": int(data["feature_missing_counts"].sum()),
        "missing_label_cells": 0,
        "matrix_sha256": data["matrix_sha256"], "schema_sha256": data["schema_sha256"],
        "split_manifest_sha256": data["manifest_sha256"], "filter_config_sha256": data["filter_config_sha256"],
    }, indent=2), encoding="utf-8")
    seed = int(config["seed"])
    label_space: dict[str, list[str]] = config["label_space"]
    class_counts = {head: len(label_space[head]) for head in HEADS}
    dist = class_distribution(data, label_space, algorithm, condition)
    run_started = time.perf_counter()
    metric_rows: dict[str, list[dict[str, Any]]] = {"validation": [], "test": []}
    missing_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        ix = data["indices"][split]
        missing = np.isnan(data["X"][ix]).sum(axis=0)
        for col, name in enumerate(data["feature_columns"]):
            missing_rows.append({"condition": condition, "split": split, "scope": "all_records", "task": "",
                                 "feature": name, "rows": int(len(ix)), "missing_count": int(missing[col]),
                                 "missing_fraction": float(missing[col] / len(ix)) if len(ix) else None})
    distribution_rows = dist
    experiment_rows: list[dict[str, Any]] = []
    predictions_root = run_dir / "predictions"
    matrices_root = run_dir / "confusion_matrices" / condition / algorithm
    models_root = run_dir / "models"
    models_root.mkdir(); predictions_root.mkdir(); matrices_root.mkdir(parents=True)
    for head in HEADS:
        task_start = time.perf_counter()
        target = data["y"][head]
        train_ix = data["indices"]["train"]
        train_ix = train_ix[target[train_ix] >= 0]
        if len(train_ix) == 0:
            raise ValueError(f"no known labels in train for {head}; stopping before training")
        y_train_original = target[train_ix]
        supported, y_train = _class_indices(y_train_original)
        if len(supported) < 2:
            raise ValueError(f"fewer than two train classes for {head}; stopping before training")
        X_train_raw = data["X"][train_ix]
        validation_ix = data["indices"]["validation"]
        validation_ix = validation_ix[target[validation_ix] >= 0]
        test_ix = data["indices"]["test"]
        test_ix = test_ix[target[test_ix] >= 0]
        if len(validation_ix) == 0:
            raise ValueError(f"no known labels in validation for {head}; stopping before training")
        X_val_raw = data["X"][validation_ix]
        X_test_raw = data["X"][test_ix]
        X_train, X_val, imputer, observed = _train_only_impute(X_train_raw, X_val_raw)
        X_test = imputer.transform(X_test_raw[:, observed]) if len(test_ix) else np.empty((0, int(observed.sum())))
        if len(test_ix) and not np.isfinite(X_test).all():
            raise ValueError(f"non-finite imputed test matrix for {head}")
        for split_name, raw_matrix, known_count in (
            ("train", X_train_raw, len(train_ix)), ("validation", X_val_raw, len(validation_ix)),
            ("test", X_test_raw, len(test_ix)),
        ):
            missing = np.isnan(raw_matrix).sum(axis=0)
            for j, feature_index in enumerate(np.flatnonzero(observed)):
                missing_rows.append({"condition": condition, "split": split_name, "scope": "known_label_task_rows",
                                     "task": head, "feature": data["feature_columns"][feature_index],
                                     "rows": known_count, "missing_count": int(missing[j]),
                                     "missing_fraction": float(missing[j] / known_count) if known_count else None,
                                     "missing_after_train_fitted_imputation": 0,
                                     "excluded_all_missing_in_train": False})
            for feature_index in np.flatnonzero(~observed):
                missing_rows.append({"condition": condition, "split": split_name, "scope": "known_label_task_rows",
                                     "task": head, "feature": data["feature_columns"][feature_index],
                                     "rows": known_count, "missing_count": int(known_count),
                                     "missing_fraction": 1.0 if known_count else None,
                                     "missing_after_train_fitted_imputation": "excluded",
                                     "excluded_all_missing_in_train": True})
        if smoke_test:
            # Small, explicit train/validation-only smoke fitting; never touches test labels.
            rng = np.random.default_rng(seed)
            pieces = []
            for class_index in range(len(supported)):
                available = np.flatnonzero(y_train == class_index)
                pieces.append(rng.choice(available, size=min(4, len(available)), replace=False))
            smoke_train = np.sort(np.concatenate(pieces))
            model = _new_estimator(algorithm, len(supported), config["model"], seed)
            model.fit(X_train[smoke_train], y_train[smoke_train], sample_weight=_balanced_sample_weights(y_train[smoke_train], np.arange(len(supported))))
            if len(X_val):
                probs = _model_prediction(model, "predict_proba", X_val[:min(128, len(X_val))])
                if probs.shape[1] != len(supported) or not np.isfinite(probs).all():
                    raise ValueError(f"smoke probability output mismatch for {head}")
            print(f"smoke passed: {head}, train_rows={len(smoke_train)}, known_validation={len(validation_ix)}, classes={supported.tolist()}", flush=True)
            continue

        patient_groups = np.asarray([f"{data['metadata'][i]['dataset']}::{data['metadata'][i]['patient_id']}" for i in train_ix])
        sfs_cfg = config["sfs"]
        print(
            f"{condition}/{algorithm}/{head}: starting train-only grouped SFS; "
            f"training_rows={len(train_ix)}, patient_groups={len(set(patient_groups))}, "
            f"steps={int(sfs_cfg['selected_features'])}",
            flush=True,
        )
        prefilter = _feature_prefilter(X_train, y_train, sfs_cfg["estimator"], seed,
                                       int(sfs_cfg["prefilter_features"]), algorithm)
        selected_local, sfs_trace = _grouped_forward_sfs(
            X_train, y_train, patient_groups, prefilter, int(sfs_cfg["selected_features"]),
            sfs_cfg["estimator"], seed, algorithm,
        )
        selected_local = np.asarray(selected_local, dtype=int)
        selected_matrix_columns = np.flatnonzero(observed)[selected_local]
        selected_names = [data["feature_columns"][i] for i in selected_matrix_columns]
        final_model = _new_estimator(algorithm, len(supported), config["model"], seed)
        train_weights = _balanced_sample_weights(y_train, np.arange(len(supported)))
        final_model.fit(X_train[:, selected_local], y_train, sample_weight=train_weights)
        model_path = models_root / f"{condition}_{algorithm}_{head}.joblib"
        joblib.dump({"condition": condition, "algorithm": algorithm, "task": head,
                     "feature_names": selected_names, "all_feature_names": list(data["feature_columns"]),
                     "selected_feature_indices": selected_matrix_columns.tolist(),
                     "selected_observed_feature_indices": selected_local.tolist(), "observed_feature_mask": observed,
                     "imputer": imputer, "model": final_model, "class_codes": supported,
                     "class_names": label_space[head], "threshold": float(config["binary_threshold"]),
                     "config": config, "matrix_sha256": data["matrix_sha256"],
                     "supplemental_matrix_hashes": data["supplemental_matrix_hashes"],
                     "split_manifest_sha256": data["manifest_sha256"]}, model_path)
        selection_path = models_root / f"{condition}_{algorithm}_{head}_selected_features.json"
        selection_path.write_text(json.dumps({
            "task": head, "condition": condition, "algorithm": algorithm, "selected_feature_count": len(selected_names),
            "selected_features": selected_names, "candidate_features": [data["feature_columns"][np.flatnonzero(observed)[i]] for i in prefilter],
            "prefilter_ranking_method": f"{algorithm} feature_importances_ fit on labeled training rows only",
            "sfs_method": "greedy forward sequential search on train-only rows; GroupKFold by dataset-scoped patient ID",
            "sfs_cv_trace": sfs_trace, "classes_supported": supported.tolist(),
            "classes_unsupported": [i for i in range(class_counts[head]) if i not in supported],
            "seed": seed, "estimator": sfs_cfg["estimator"],
        }, indent=2), encoding="utf-8")
        all_predictions = []
        for split, indices in (("validation", validation_ix), ("test", test_ix)):
            if len(indices) == 0:
                raise ValueError(f"no known labels in {split} for {head}; cannot produce requested metrics")
            X_split = X_val[:, selected_local] if split == "validation" else X_test[:, selected_local]
            y_original = target[indices]
            y_encoded = np.searchsorted(supported, y_original)
            probabilities_encoded = _model_prediction(final_model, "predict_proba", X_split)
            if class_counts[head] == 2:
                prediction_encoded = (probabilities_encoded[:, 1] >= float(config["binary_threshold"])).astype(np.int64)
            else:
                prediction_encoded = np.argmax(probabilities_encoded, axis=1)
            predictions = supported[prediction_encoded]
            probabilities_full = np.zeros((len(indices), class_counts[head]), dtype=float)
            probabilities_full[:, supported] = probabilities_encoded
            evaluated, cm = evaluate_task(y_original, predictions, probabilities_full[:, supported], supported, class_counts[head])
            aggregate = evaluated["aggregate"]
            row_base = {"experiment_id": f"{run_dir.name}_{head}", "condition": condition, "algorithm": algorithm, "task": head, "split": split,
                        "known_support": int(len(indices)), "unknown_excluded": int(len(data["indices"][split]) - len(indices)),
                        "feature_count_input": len(data["feature_columns"]), "feature_count_after_imputer": int(observed.sum()),
                        "selected_feature_count": len(selected_names), "classes_supported_in_train": ";".join(str(x) for x in supported),
                        "classes_unsupported_in_train": ";".join(str(i) for i in range(class_counts[head]) if i not in supported)}
            metric_rows[split].append({**row_base, "metric_scope": "aggregate", "class_index": "", "class_name": "", **aggregate})
            for class_metric in evaluated["per_class"]:
                idx = class_metric["class_index"]
                metric_rows[split].append({**row_base, "metric_scope": "per_class", "class_name": label_space[head][idx], **class_metric})
            _write_confusion(matrices_root / f"{head}_{split}.csv", cm, label_space[head])
            for pos, index in enumerate(indices):
                metadata = data["metadata"][index]
                pred_row = {**metadata, "task": head, "split": split, "y_true": int(y_original[pos]), "y_pred": int(predictions[pos])}
                for class_index, class_name in enumerate(label_space[head]):
                    pred_row[f"prob_{class_index}_{class_name}"] = float(probabilities_full[pos, class_index])
                all_predictions.append(pred_row)
        _write_csv(predictions_root / f"{condition}_{algorithm}_{head}_predictions.csv", all_predictions)
        counts_by_class = Counter(int(v) for v in y_train_original)
        imbalance_ratio = max(counts_by_class.values()) / min(counts_by_class.values())
        validation_aggregate = next(row for row in metric_rows["validation"] if row["task"] == head and row["metric_scope"] == "aggregate")
        test_aggregate = next(row for row in metric_rows["test"] if row["task"] == head and row["metric_scope"] == "aggregate")
        experiment_rows.append({
            "experiment_id": f"{run_dir.name}_{head}", "condition": condition, "algorithm": algorithm, "task": head,
            "seed": seed, "status": "complete", "matrix_sha256": data["matrix_sha256"], "feature_schema_sha256": data["schema_sha256"],
            "supplemental_matrix_hashes_json": json.dumps(data["supplemental_matrix_hashes"], sort_keys=True),
            "split_manifest_sha256": data["manifest_sha256"], "filter_config_sha256": data["filter_config_sha256"],
            "hyperparameters_json": json.dumps(config["model"], sort_keys=True),
            "missing_value_strategy": config["missing_value_strategy"], "class_imbalance_strategy": config["class_weighting"],
            "training_class_counts_json": json.dumps(dict(sorted(counts_by_class.items())), sort_keys=True),
            "training_imbalance_ratio": imbalance_ratio, "unsupported_classes_json": json.dumps([i for i in range(class_counts[head]) if i not in supported]),
            "validation_metrics_json": json.dumps(validation_aggregate, sort_keys=True),
            "test_metrics_json": json.dumps(test_aggregate, sort_keys=True),
            "selected_feature_count": len(selected_names), "model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
            "runtime_seconds": time.perf_counter() - task_start,
        })
        print(f"completed {condition}/{algorithm}/{head}: train={len(train_ix)}, validation={len(validation_ix)}, test={len(test_ix)}, selected={len(selected_names)}", flush=True)

    if smoke_test:
        return {"status": "smoke_passed", "run_dir": str(run_dir), "tasks_checked": list(HEADS), "test_split_used": False}
    _write_csv(run_dir / "validation_metrics.csv", metric_rows["validation"])
    _write_csv(run_dir / "test_metrics.csv", metric_rows["test"])
    _write_csv(run_dir / "class_distribution.csv", distribution_rows)
    _write_csv(run_dir / "missing_value_coverage.csv", missing_rows)
    _write_csv(run_dir / "experiment_manifest.csv", experiment_rows)
    metadata = {"run_id": run_dir.name, "condition": condition, "algorithm": algorithm, "seed": seed,
                "status": "complete", "test_used_only_after_fixed_config_and_train-only_sfs": True,
                "runtime_seconds": time.perf_counter() - run_started, "records_by_split": data["split_counts"],
                "patients_by_split": data["patient_counts"], "feature_count": len(data["feature_columns"]),
                "matrix_sha256": data["matrix_sha256"], "schema_sha256": data["schema_sha256"],
                "supplemental_matrix_hashes": data["supplemental_matrix_hashes"],
                "manifest_sha256": data["manifest_sha256"], "filter_config_sha256": data["filter_config_sha256"],
                "config_path": config_path.relative_to(PROJECT_ROOT).as_posix(),
                "unsupported_classes": {head: [i for i in range(class_counts[head]) if not np.any(data["y"][head][data["indices"]["train"]] == i)] for head in HEADS}}
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def train_f0_classical(config_path: Path, run_dir: Path, algorithm: str,
                       *, smoke_test: bool = False) -> dict[str, Any]:
    """Backward-compatible F0 entry point for the F0 algorithm scripts."""
    return train_classical_condition(config_path, run_dir, algorithm, smoke_test=smoke_test)


def train_f0_xgboost(config_path: Path, run_dir: Path, *, smoke_test: bool = False) -> dict[str, Any]:
    """Backward-compatible XGBoost entry point."""
    return train_classical_condition(config_path, run_dir, "XGBoost", smoke_test=smoke_test)


def write_classical_summaries(run_dir: Path) -> None:
    """Write concise, algorithm-specific summaries after a completed run."""
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((run_dir / "data_audit.json").read_text(encoding="utf-8"))
    run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))

    def read_aggregates(filename: str) -> dict[str, dict[str, str]]:
        with (run_dir / filename).open("r", encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            return {row["task"]: row for row in rows if row["metric_scope"] == "aggregate"}

    validation = read_aggregates("validation_metrics.csv")
    test = read_aggregates("test_metrics.csv")

    def value(row: dict[str, str], metric: str) -> str:
        raw = row.get(metric, "")
        try:
            number = float(raw)
        except (TypeError, ValueError):
            return "NA"
        return f"{number:.4f}" if math.isfinite(number) else "NA"

    lines = [
        f"# M5 Training Summary — {metadata['condition']} + {metadata['algorithm']}", "",
        f"Run: `{run_dir.name}`; status: **{metadata['status']}**.",
        "All six classification tasks use the approved M4 patient split and feature schema. Training consumes precomputed features; M4 core matrices remain unchanged. Any separate M5 supplemental VT matrix is identified by SHA-256 below.",
        "Median imputation and class weights are fit from known-label training rows only. Sequential feature selection uses train-only GroupKFold by dataset-scoped patient.", "",
        "## Data coverage", "",
        f"- Records: {audit['records']:,}; features before selection: {audit['feature_count']}; missing feature cells: {audit['feature_missing_cells']:,}.",
        f"- Records per split: `{json.dumps(audit['records_by_split'], sort_keys=True)}`.",
        f"- Dataset-scoped patients per split: `{json.dumps(audit['patients_by_split'], sort_keys=True)}`.",
        f"- Patient leakage: {audit['patient_leakage']}.",
        "- Unknown labels remain excluded per task; validation and test are not used to fit imputation or SFS.", "",
        "- Unsupported train classes are recorded in the experiment manifest and run metadata; their per-class metrics remain undefined when validation/test support is zero.",
    ]
    if not run_config.get("supplemental_feature_matrices"):
        lines.append(
            f"- {metadata['condition']} has no condition-specific Leipzig VT episode-window feature matrix configured; features from another filter condition are never reused. Rhythm VT may therefore be unsupported in this condition."
        )
    lines.extend([
        "", "## Validation and test metrics", "",
        "Detailed aggregate and per-class metrics are saved in separate validation and test report trees. Confusion matrices are also separated by condition and algorithm.",
        "| Task | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for head in HEADS:
        lines.append(
            f"| {head} | {value(validation[head], 'accuracy')} | {value(validation[head], 'macro_f1')} | "
            f"{value(test[head], 'accuracy')} | {value(test[head], 'macro_f1')} |"
        )
    lines.extend([
        "", "## Reproducibility", "",
        f"- Seed: {metadata['seed']}; runtime: {metadata['runtime_seconds']:.1f} seconds.",
        f"- Config: `{metadata['config_path']}`.",
        f"- Feature matrix SHA-256: `{metadata['matrix_sha256']}`.",
        f"- Supplemental feature matrix SHA-256: `{json.dumps(metadata.get('supplemental_matrix_hashes', {}), sort_keys=True)}`.",
        f"- M4 split manifest SHA-256: `{metadata['manifest_sha256']}`.",
        f"- Filter config SHA-256: `{metadata['filter_config_sha256']}`.",
        "- This is a baseline run. Test metrics are final evaluation only and are not used for model selection.", "",
    ])
    (run_dir / "training_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "baseline_summary.md").write_text(
        f"# RAW Baseline — Not Run in This Phase\n\n"
        f"This run is {metadata['condition']} + {metadata['algorithm']}; no RAW baseline was fitted.\n",
        encoding="utf-8",
    )
    (run_dir / "preflight.md").write_text(
        f"# M5 Preflight — {metadata['condition']} + {metadata['algorithm']}\n\n"
        "Training completed after exact M4 split alignment, patient-disjointness, approved feature schema, label, filter provenance, and extraction-status validation.\n",
        encoding="utf-8",
    )


def publish_reports(run_dir: Path, reports_dir: Path = PROJECT_ROOT / "reports") -> dict[str, Path]:
    """Publish reports with metrics/confusions separated by run, condition, and model."""

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    condition = str(metadata["condition"])
    algorithm = str(metadata["algorithm"])
    name_map = {
        "m5_training_summary.md": "training_summary.md",
        "m5_raw_baseline_summary.md": "baseline_summary.md",
        f"m5_f0_{algorithm.lower()}_preflight.md": "preflight.md",
        "m5_class_distribution.csv": "class_distribution.csv",
        "m5_missing_value_coverage.csv": "missing_value_coverage.csv",
        "m5_experiment_manifest.csv": "experiment_manifest.csv",
    }
    outputs: dict[str, Path] = {}
    for target_name, source_name in name_map.items():
        target = reports_dir / target_name
        if target.exists():
            target = reports_dir / f"{target.stem}_{condition}_{algorithm}_{run_dir.name}{target.suffix}"
        if target.exists():
            raise FileExistsError(f"refusing to overwrite published report: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((run_dir / source_name).read_bytes())
        outputs[target_name] = target

    run_id = str(metadata.get("run_id", run_dir.name))
    timestamp = run_id[4:] if run_id.startswith("run_") else run_id
    for split, source_name in (("validation", "validation_metrics.csv"), ("test", "test_metrics.csv")):
        target = reports_dir / f"{split}_metrics" / condition / algorithm / f"{timestamp}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite published metrics: {target}")
        target.write_bytes((run_dir / source_name).read_bytes())
        outputs[f"{split}_metrics"] = target

    target_confusions = reports_dir / "m5_confusion_matrices"
    if target_confusions.exists():
        target_confusions = reports_dir / f"m5_confusion_matrices_{run_dir.name}"
    target_confusions.mkdir(parents=True, exist_ok=True)
    for path in (run_dir / "confusion_matrices").rglob("*.csv"):
        destination = target_confusions / path.relative_to(run_dir / "confusion_matrices")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite published confusion matrix: {destination}")
        destination.write_bytes(path.read_bytes())
    outputs["m5_confusion_matrices"] = target_confusions
    return outputs

"""Estimator-neutral access to one isolated ECG feature representation."""

from __future__ import annotations

import csv
import gzip
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


HEADS = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")
CLASS_COUNTS = {"rhythm": 7, "pvc": 2, "pac": 2, "bbb": 3, "av_block": 5, "st_elevation": 2}
VARIANTS = ("RAW", "F0", "F1", "F2")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MATRIX_ROOT = PROJECT_ROOT / "datasets/feature_matrices"
DEFAULT_SCHEMA = PROJECT_ROOT / "reports/m4_feature_schema.csv"


@dataclass(frozen=True)
class FeatureDataset:
    """Wide nullable feature matrix plus labels and provenance metadata.

    ``X`` uses IEEE NaN for missing values and performs no imputation. ``y``
    uses -1 for UNKNOWN. Callers should select a head's ``known_mask`` before
    fitting, and fit any imputer only on the training partition.
    """

    variant: str
    feature_columns: tuple[str, ...]
    X: np.ndarray
    y: dict[str, np.ndarray]
    metadata: tuple[dict[str, str], ...]

    def known_mask(self, head: str) -> np.ndarray:
        _validate_head(head)
        return self.y[head] != -1

    def for_head(self, head: str, known_only: bool = True) -> tuple[np.ndarray, np.ndarray, tuple[dict[str, str], ...]]:
        """Return X, y, metadata for a single task, optionally masking UNKNOWN."""

        _validate_head(head)
        mask = self.known_mask(head) if known_only else np.ones(self.X.shape[0], dtype=bool)
        return self.X[mask], self.y[head][mask], tuple(item for item, keep in zip(self.metadata, mask) if keep)


def load_feature_dataset(
    variant: str,
    split: str | None = None,
    valid_only: bool = True,
    matrix_root: Path = DEFAULT_MATRIX_ROOT,
    schema_path: Path = DEFAULT_SCHEMA,
) -> FeatureDataset:
    """Load exactly one filter condition and preserve missing/unknown values.

    This loader is compatible with estimators accepting NumPy arrays, including
    XGBoost, LightGBM, and Random Forest wrappers. It does not fit estimators,
    impute missing values, scale features, or combine filter conditions.
    """

    condition = variant.strip().upper()
    if condition not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}; got {variant!r}")
    if split is not None and split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split {split!r}")
    schema_path = Path(schema_path)
    matrix_path = Path(matrix_root) / f"m4_{condition.lower()}_features.csv.gz"
    if not schema_path.is_file() or not matrix_path.is_file():
        raise FileNotFoundError(f"feature schema/matrix not found: {schema_path}, {matrix_path}")
    with schema_path.open("r", encoding="utf-8", newline="") as stream:
        feature_columns = tuple(row["feature_column"] for row in csv.DictReader(stream) if row["included_in_matrix"].lower() == "true")
    if not feature_columns:
        raise ValueError("feature schema contains no model features")

    x_rows: list[list[float]] = []
    y_rows: dict[str, list[int]] = {head: [] for head in HEADS}
    metadata: list[dict[str, str]] = []
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [name for name in (*feature_columns, *(f"label_{head}" for head in HEADS), "dataset", "record_id", "patient_id", "split", "record_valid", "filter_variant") if name not in (reader.fieldnames or ())]
        if missing_columns:
            raise ValueError(f"feature matrix is missing required columns: {missing_columns}")
        for row in reader:
            if row["filter_variant"].upper() != condition:
                raise ValueError(f"mixed filter condition in {matrix_path}: found {row['filter_variant']}")
            if split is not None and row["split"] != split:
                continue
            if valid_only and row["record_valid"].strip().lower() != "true":
                continue
            if split is not None and not row["patient_id"]:
                raise ValueError(f"split record has no patient ID: {row['dataset']}/{row['record_id']}")
            values: list[float] = []
            for feature in feature_columns:
                raw = row[feature].strip()
                if not raw:
                    values.append(float("nan"))
                    continue
                try:
                    number = float(raw)
                except ValueError as error:
                    raise ValueError(f"non-numeric model feature {feature}={raw!r}") from error
                if not math.isfinite(number):
                    values.append(float("nan"))
                else:
                    values.append(number)
            x_rows.append(values)
            for head in HEADS:
                target = int(row[f"label_{head}"])
                if target < -1 or target >= CLASS_COUNTS[head]:
                    raise ValueError(f"invalid {head} target {target} for {row['dataset']}/{row['record_id']}")
                y_rows[head].append(target)
            metadata.append({key: row.get(key, "") for key in (
                "filter_variant", "dataset", "record_id", "patient_id", "patient_id_source", "split",
                "split_manifest_match", "record_valid", "sampling_rate_hz", "window_duration_seconds",
                "sample_count", "units", "filter_config_sha256",
            )})
    X = np.asarray(x_rows, dtype=np.float64).reshape((-1, len(feature_columns)))
    y = {head: np.asarray(values, dtype=np.int64) for head, values in y_rows.items()}
    return FeatureDataset(condition, feature_columns, X, y, tuple(metadata))


def _validate_head(head: str) -> None:
    if head not in HEADS:
        raise ValueError(f"unsupported target head {head!r}; choose from {HEADS}")

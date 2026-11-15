"""On-demand loading of unfiltered, standardized 12-lead ECG windows."""

from __future__ import annotations

import json
import gzip
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from ecg_classifier.labels import LabelTargets
from ecg_classifier.preprocessing import load_config, process_record


HEAD_ORDER = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")
TARGET_SHAPE = (12, 5000)


class RawECGDataset:
    """Read source WFDB records and standardize them without filtering.

    The M4 manifest determines record membership, labels, patient IDs, and
    splits. Signal values are always reread from the original source header;
    the filtered M3 ``.npy`` path is retained only as provenance and is never
    used as model input.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str | None = None,
        limit: int | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.project_root = (project_root or Path(__file__).resolve().parents[3]).resolve()
        opener = gzip.open if self.manifest_path.suffix == ".gz" else open
        with opener(self.manifest_path, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if split is not None:
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"unsupported split {split!r}")
            rows = [row for row in rows if row["split"] == split]
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            rows = rows[:limit]
        self.rows = rows
        normalization_path = self.project_root / "configs/preprocessing.json"
        self.base_config = replace(load_config(normalization_path), filter_enabled=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        header = Path(row["source_header_path"])
        if not header.is_absolute():
            header = self.project_root / header
        config = replace(self.base_config, window_start_seconds=float(row.get("window_start_seconds", 0.0)))
        record = process_record(
            header_path=header,
            dataset=row["dataset"].lower(),
            config=config,
            patient_id=row["patient_id"],
        )
        signal = np.asarray(record.signal, dtype=np.float32)
        if signal.shape != TARGET_SHAPE:
            raise ValueError(f"{row['dataset']}/{row['record_id']} has shape {signal.shape}, expected {TARGET_SHAPE}")
        if not np.isfinite(signal).all():
            raise ValueError(f"{row['dataset']}/{row['record_id']} contains non-finite signal values")
        labels = _labels_from_row(row)
        return {
            "signal": signal,
            "labels": np.asarray([getattr(labels, head) for head in HEAD_ORDER], dtype=np.int64),
            "metadata": {
                "dataset": row["dataset"],
                "record_id": row["record_id"],
                "patient_id": row["patient_id"],
                "split": row["split"],
                "signal_representation": "raw_unfiltered",
                "normalization": "fixed_per_lead_training_statistics",
                "preprocessing_config_sha256": record.config_sha256,
                "window_start_seconds": float(row.get("window_start_seconds", 0.0)),
                "sampling_rate_hz": 500,
                "lead_order": row["lead_order"],
            },
        }


def _labels_from_row(row: dict[str, Any]) -> LabelTargets:
    values = row["labels"]
    return LabelTargets(**{head: int(values.get(head, -1)) for head in HEAD_ORDER})


def batch_to_torch(batch: Iterable[dict[str, Any]] | Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Convert collated NumPy batch data to torch tensors when torch is installed."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("Install requirements-training.txt to use PyTorch batches") from error
    if isinstance(batch, Mapping):
        signals = torch.as_tensor(batch["signal"], dtype=torch.float32)
        labels = torch.as_tensor(batch["labels"], dtype=torch.long)
        if signals.ndim != 3 or tuple(signals.shape[1:]) != TARGET_SHAPE or labels.shape != (signals.shape[0], len(HEAD_ORDER)):
            raise ValueError("collated batch must have signal [B,12,5000] and labels [B,6]")
    else:
        items = list(batch)
        signals = torch.as_tensor(np.stack([item["signal"] for item in items]), dtype=torch.float32)
        labels = torch.as_tensor(np.stack([item["labels"] for item in items]), dtype=torch.long)
    return signals, {head: labels[:, index] for index, head in enumerate(HEAD_ORDER)}

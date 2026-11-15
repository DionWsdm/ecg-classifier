"""Training utilities for the reproducible M5 RAW baseline."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ecg_classifier.m4.dataset import HEAD_ORDER, RawECGDataset, batch_to_torch
from ecg_classifier.m4.evaluation import evaluate_multitask
from ecg_classifier.m4.loss import masked_multitask_loss
from ecg_classifier.m4.model import HEAD_OUTPUTS, build_model


def seed_everything(seed: int, torch_num_threads: int = 4) -> None:
    """Set Python, NumPy, and torch RNG seeds."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("Install requirements-training.txt to train") from error
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(torch_num_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op threads can only be set before the runtime starts parallel work.
        pass
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def validate_manifest(manifest_path: Path, m4_manifest_path: Path | None = None) -> dict[str, Any]:
    """Validate split integrity, window contract, and target domains."""

    import gzip

    opener = gzip.open if manifest_path.suffix == ".gz" else open
    rows = []
    with opener(manifest_path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("M5 manifest is empty")
    if m4_manifest_path is None:
        m4_manifest_path = Path(__file__).resolve().parents[3] / "datasets/splits/m4_baseline_raw_patient_split.jsonl"
    m4_assignments: dict[tuple[str, str], str] = {}
    if m4_manifest_path.exists():
        for line in m4_manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            base = json.loads(line)
            m4_assignments[(base["dataset"], base["record_id"])] = base["split"]
    split_patients: dict[tuple[str, str], str] = {}
    patients = {name: set() for name in ("train", "validation", "test")}
    counts = Counter()
    segment_ids = set()
    for row in rows:
        split = row["split"]
        if split not in patients:
            raise ValueError(f"unsupported split {split!r}")
        base_split = m4_assignments.get((row["dataset"], row["record_id"]))
        if m4_assignments and base_split != split:
            raise ValueError(f"M5 window does not preserve M4 assignment: {row['dataset']}/{row['record_id']} ({split} != {base_split})")
        if row.get("shape") != [12, 5000] or row.get("sampling_rate_hz") != 500:
            raise ValueError(f"invalid input contract in {row['dataset']}/{row['segment_id']}")
        patient_key = (row["dataset"], row["patient_id"])
        old_split = split_patients.setdefault(patient_key, split)
        if old_split != split:
            raise ValueError(f"patient leakage: {patient_key} in {old_split} and {split}")
        segment_key = f"{row['dataset']}/{row['segment_id']}"
        if segment_key in segment_ids:
            raise ValueError(f"duplicate segment ID: {segment_key}")
        segment_ids.add(segment_key)
        patients[split].add(patient_key)
        counts[split] += 1
        for head in HEAD_ORDER:
            value = int(row["labels"].get(head, -1))
            class_count = 2 if HEAD_OUTPUTS[head] == 1 else HEAD_OUTPUTS[head]
            if value != -1 and not 0 <= value < class_count:
                raise ValueError(f"invalid {head} target {value} at {segment_key}")
    if any(counts[split] == 0 for split in patients):
        raise ValueError(f"one or more required splits are empty: {dict(counts)}")
    return {
        "rows": len(rows),
        "windows_by_split": dict(counts),
        "patients_by_split": {key: len(value) for key, value in patients.items()},
        "unique_patients": len(split_patients),
        "patient_leakage": 0,
        "m4_assignment_check": "passed" if m4_assignments else "not_available",
    }


def training_class_weights(
    train_dataset: RawECGDataset,
    disabled_classes: Mapping[str, list[int] | tuple[int, ...]],
) -> tuple[dict[str, list[float]], dict[str, dict[int, int]]]:
    """Compute balanced inverse-frequency weights from train labels only."""

    counts_by_head: dict[str, Counter[int]] = {head: Counter() for head in HEAD_ORDER}
    for row in train_dataset.rows:
        for head in HEAD_ORDER:
            target = int(row["labels"].get(head, -1))
            if target >= 0 and target not in set(disabled_classes.get(head, ())):
                counts_by_head[head][target] += 1
    weights: dict[str, list[float]] = {}
    counts = {head: dict(counter) for head, counter in counts_by_head.items()}
    for head in HEAD_ORDER:
        count = 2 if HEAD_OUTPUTS[head] == 1 else HEAD_OUTPUTS[head]
        disabled = set(disabled_classes.get(head, ()))
        supported = [index for index in range(count) if counts_by_head[head][index] > 0 and index not in disabled]
        values = [0.0] * count
        if supported:
            total = sum(counts_by_head[head][index] for index in supported)
            for index in supported:
                values[index] = total / (len(supported) * counts_by_head[head][index])
        weights[head] = values
    return weights, counts


def _collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "signal": torch.from_numpy(np.stack([item["signal"] for item in items])),
        "labels": torch.from_numpy(np.stack([item["labels"] for item in items])),
        "metadata": [item["metadata"] for item in items],
    }


def _initialize_worker(worker_id: int) -> None:
    """Limit per-worker math threads to avoid CPU oversubscription."""

    import torch

    torch.set_num_threads(1)
    random.seed(torch.initial_seed() % (2**32) + worker_id)


def _loader(dataset: RawECGDataset, batch_size: int, shuffle: bool) -> Any:
    from torch.utils.data import DataLoader

    workers = int(getattr(dataset, "num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=_collate,
        worker_init_fn=_initialize_worker if workers else None,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers else None,
    )


def _run_epoch(
    model: Any,
    loader: Any,
    device: Any,
    optimizer: Any | None,
    config: Mapping[str, Any],
    class_weights: Mapping[str, list[float]],
    phase: str,
) -> tuple[float, dict[str, dict[str, Any]]]:
    import torch

    training = optimizer is not None
    model.train(training)
    totals = 0.0
    batches = 0
    logits_by_head: dict[str, list[np.ndarray]] = {head: [] for head in HEAD_ORDER}
    targets_by_head: dict[str, list[np.ndarray]] = {head: [] for head in HEAD_ORDER}
    for batch in loader:
        signal, targets = batch_to_torch(batch)
        signal = signal.to(device)
        targets = {head: value.to(device) for head, value in targets.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs = model(signal)
            loss, _ = masked_multitask_loss(
                outputs,
                targets,
                loss_weights=config["loss_weights"],
                disabled_classes=config["disabled_classes"],
                class_weights={
                    name: torch.as_tensor(value, dtype=torch.float32, device=device)
                    for name, value in class_weights.items()
                },
            )
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config.get("gradient_clip_norm", 5.0)))
                optimizer.step()
        totals += float(loss.detach().cpu())
        batches += 1
        for head in HEAD_ORDER:
            logits_by_head[head].append(outputs[head].detach().cpu().numpy())
            targets_by_head[head].append(targets[head].detach().cpu().numpy())
        if batches % int(config.get("progress_every_batches", 10)) == 0:
            print(f"{phase} batches={batches} loss_mean_so_far={totals / batches:.5f}", flush=True)
    if not batches:
        raise ValueError("cannot run epoch on empty loader")
    metrics = evaluate_multitask(
        {head: np.concatenate(values) for head, values in logits_by_head.items()},
        {head: np.concatenate(values) for head, values in targets_by_head.items()},
        binary_threshold=float(config["binary_logit_threshold_for_initial_evaluation"]),
        disabled_classes=config["disabled_classes"],
    )
    return totals / batches, metrics


def _selection_metric(metrics: Mapping[str, Mapping[str, Any]]) -> float:
    values = [float(metrics[head]["macro_f1_supported"]) for head in HEAD_ORDER if metrics[head]["macro_f1_supported"] is not None]
    return float(np.mean(values)) if values else float("nan")


def _write_metric_rows(path: Path, metrics: Mapping[str, Mapping[str, Any]], epoch: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", "head", "class_name", "precision", "recall_sensitivity", "specificity", "f1", "support", "macro_f1", "macro_f1_supported", "known_support", "unknown_excluded"))
        writer.writeheader()
        for head, result in metrics.items():
            for class_name, class_metrics in result["per_class"].items():
                writer.writerow({"epoch": epoch, "head": head, "class_name": class_name, **class_metrics,
                                 "macro_f1": result["macro_f1"], "macro_f1_supported": result["macro_f1_supported"],
                                 "known_support": result["known_support"], "unknown_excluded": result["unknown_excluded"]})


def train(config_path: Path, manifest_path: Path, run_dir: Path, *, max_epochs: int | None = None, limit_per_split: int | None = None) -> dict[str, Any]:
    """Train without instantiating any test-set dataset or loader."""

    import torch

    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_summary = validate_manifest(manifest_path)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(config["seed"]), int(config.get("torch_num_threads", 4)))
    device_name = config.get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    train_data = RawECGDataset(manifest_path, split="train", limit=limit_per_split)
    validation_data = RawECGDataset(manifest_path, split="validation", limit=limit_per_split)
    if not train_data or not validation_data:
        raise ValueError("training and validation subsets must be non-empty")
    class_weights, train_counts = training_class_weights(train_data, config["disabled_classes"])
    project_root = Path(__file__).resolve().parents[3]
    model_config = project_root / "configs" / config.get("model_config", "m4_model.json")
    model = build_model(model_config).to(device)
    dry_input = torch.zeros((1, 12, 5000), device=device)
    model.eval()
    with torch.no_grad():
        outputs = model(dry_input)
    if {name: tuple(value.shape) for name, value in outputs.items()} != {name: (1, count) for name, count in HEAD_OUTPUTS.items()}:
        raise ValueError("model output shape does not match configured heads")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    epochs = int(config["epochs"] if max_epochs is None else max_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    batch_size = int(config["batch_size"])
    train_data.num_workers = int(config.get("num_workers", 0))
    validation_data.num_workers = int(config.get("num_workers", 0))
    train_loader = _loader(train_data, batch_size, shuffle=True)
    validation_loader = _loader(validation_data, batch_size, shuffle=False)
    history_path = run_dir / "training_history.csv"
    best_path = run_dir / "best_checkpoint.pt"
    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 0
    patience = int(config.get("early_stopping_patience", epochs))
    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = _run_epoch(model, train_loader, device, optimizer, config, class_weights, "train")
        validation_loss, validation_metrics = _run_epoch(model, validation_loader, device, None, config, class_weights, "validation")
        score = _selection_metric(validation_metrics)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss,
                        "train_macro_f1_supported": _selection_metric(train_metrics),
                        "validation_macro_f1_supported": score, "learning_rate": optimizer.param_groups[0]["lr"]})
        with history_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        if score > best_score:
            best_score, best_epoch = score, epoch
            tmp_checkpoint = run_dir / "best_checkpoint.tmp.pt"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(), "config": config, "manifest": str(manifest_path),
                        "manifest_summary": manifest_summary, "class_weights": class_weights, "train_label_counts": train_counts,
                        "validation_metrics": validation_metrics, "selection_metric": score,
                        "normalization_provenance": "configs/preprocessing.json; fixed stats fitted on M3 filtered train signals; applied to unfiltered RAW"}, tmp_checkpoint)
            tmp_checkpoint.replace(best_path)
            _write_metric_rows(run_dir / "best_validation_metrics.csv", validation_metrics, epoch)
        print(f"epoch={epoch}/{epochs} train_loss={train_loss:.5f} val_loss={validation_loss:.5f} val_macro_f1_supported={score:.5f} best_epoch={best_epoch}", flush=True)
        if epoch - best_epoch >= patience:
            print(f"early stopping after {epoch} epochs (patience={patience})", flush=True)
            break
    metadata = {"run_id": run_dir.name, "status": "completed", "seed": config["seed"], "device": str(device),
                "manifest_summary": manifest_summary, "training_count": len(train_data), "validation_count": len(validation_data),
                "test_policy": config["test_access_policy"], "best_epoch": best_epoch, "best_validation_macro_f1_supported": best_score,
                "checkpoint": best_path.as_posix(), "class_weights": class_weights, "train_label_counts": train_counts,
                "config": config, "finished_utc": datetime.now(timezone.utc).isoformat()}
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata

"""Final test evaluation for a frozen M5 best-validation checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.m4.dataset import HEAD_ORDER, RawECGDataset, batch_to_torch
from ecg_classifier.m4.evaluation import evaluate_multitask
from ecg_classifier.m4.model import build_model
from ecg_classifier.m5.training import _collate


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/splits/m5_raw_training_windows.jsonl.gz")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    metadata_path = run_dir / "run_metadata.json"
    checkpoint_path = run_dir / "best_checkpoint.pt"
    if not metadata_path.exists() or not checkpoint_path.exists():
        raise FileNotFoundError("training must finish and freeze a best-validation checkpoint before test evaluation")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise ValueError("test evaluation is only allowed after completed training")
    report_csv = ROOT / "reports/m5_test_metrics.csv"
    confusion_dir = ROOT / "reports/m5_confusion_matrices"
    summary_path = ROOT / "reports/m5_training_summary.md"
    if report_csv.exists() or confusion_dir.exists():
        raise FileExistsError("M5 final evaluation outputs already exist; refusing to overwrite")
    config = metadata["config"]
    test_data = RawECGDataset(args.manifest, split="test")
    device_setting = config.get("device", "auto")
    device = torch.device("cuda" if device_setting == "auto" and torch.cuda.is_available() else ("cpu" if device_setting == "auto" else device_setting))
    model_config = ROOT / "configs" / config.get("model_config", "m4_model.json")
    model = build_model(model_config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = DataLoader(test_data, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0, collate_fn=_collate)
    logits_by_head: dict[str, list[np.ndarray]] = {head: [] for head in HEAD_ORDER}
    targets_by_head: dict[str, list[np.ndarray]] = {head: [] for head in HEAD_ORDER}
    with torch.no_grad():
        for batch in loader:
            signal, targets = batch_to_torch(batch)
            outputs = model(signal.to(device))
            for head in HEAD_ORDER:
                logits_by_head[head].append(outputs[head].cpu().numpy())
                targets_by_head[head].append(targets[head].cpu().numpy())
    logits = {head: np.concatenate(value) for head, value in logits_by_head.items()}
    targets = {head: np.concatenate(value) for head, value in targets_by_head.items()}
    metrics = evaluate_multitask(logits, targets,
        binary_threshold=float(config["binary_logit_threshold_for_initial_evaluation"]),
        disabled_classes=config["disabled_classes"])
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open("x", encoding="utf-8", newline="") as stream:
        fields = ("head", "class_name", "precision", "recall_sensitivity", "specificity", "f1", "support", "macro_f1", "macro_f1_supported", "known_support", "unknown_excluded")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for head, result in metrics.items():
            for class_name, values in result["per_class"].items():
                writer.writerow({"head": head, "class_name": class_name, **values,
                                 "macro_f1": result["macro_f1"], "macro_f1_supported": result["macro_f1_supported"],
                                 "known_support": result["known_support"], "unknown_excluded": result["unknown_excluded"]})
    confusion_dir.mkdir(parents=True)
    for head, result in metrics.items():
        matrix = np.asarray(result["confusion_matrix"], dtype=np.int64)
        with (confusion_dir / f"{head}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual/predicted", *result["class_names"]])
            for class_name, row in zip(result["class_names"], matrix.tolist()):
                writer.writerow([class_name, *row])
    split_summary = metadata["manifest_summary"]
    validation_csv = run_dir / "best_validation_metrics.csv"
    (ROOT / "reports/m5_validation_metrics.csv").write_bytes(validation_csv.read_bytes())
    lines = ["# M5 RAW Baseline Training and Evaluation", "", "## Status", "", "Training completed; best checkpoint selected using validation `mean macro-F1 over supported classes`. Test set was loaded only by this final evaluation script after checkpoint freeze.", "", "## Dataset and split", "",
             f"- M5 windows: {split_summary['rows']:,}; patient leakage: {split_summary['patient_leakage']}",
             f"- Train: {split_summary['windows_by_split']['train']:,} windows / {split_summary['patients_by_split']['train']:,} dataset-scoped patients",
             f"- Validation: {split_summary['windows_by_split']['validation']:,} windows / {split_summary['patients_by_split']['validation']:,} dataset-scoped patients",
             f"- Test: {split_summary['windows_by_split']['test']:,} windows / {split_summary['patients_by_split']['test']:,} dataset-scoped patients",
             f"- Best epoch: {metadata['best_epoch']}; checkpoint: `{checkpoint_path.relative_to(ROOT).as_posix()}`; validation selection score: {metadata['best_validation_macro_f1_supported']:.4f}", "",
             "## Training configuration", "", f"- Seed {config['seed']}; AdamW; batch {config['batch_size']}; learning rate {config['learning_rate']}; weight decay {config['weight_decay']}; max epochs {config['epochs']}; cosine schedule.",
             "- RAW source, no filtering; fixed per-lead normalization from `configs/preprocessing.json` (stats were fitted on filtered M3 train arrays, so RAW scale mismatch remains).",
             "- Train-only inverse-frequency class weighting; UNKNOWN labels masked; Rhythm VFib output index 5 excluded from loss and prediction.",
             "- Binary thresholds use the configured zero-logit threshold; threshold optimization was not performed.", "",
             "## Validation metrics", "", "See `m5_validation_metrics.csv`; selection used only validation. VT has no validation support under the unchanged M4 patient split, so it was not validated for checkpoint choice.", "",
             "## Test metrics", "", "| Head | Macro-F1 | Supported-class Macro-F1 | Known | Unknown excluded |", "|---|---:|---:|---:|---:|"]
    for head, result in metrics.items():
        lines.append(f"| {head} | {result['macro_f1'] if result['macro_f1'] is not None else 'NA'} | {result['macro_f1_supported'] if result['macro_f1_supported'] is not None else 'NA'} | {result['known_support']:,} | {result['unknown_excluded']:,} |")
    lines += ["", "Per-class precision, sensitivity/recall, specificity, support, and six confusion matrices are in `m5_test_metrics.csv` and `m5_confusion_matrices/`.", "", "## Limitations and recommendations", "",
              "- VT is trained from annotation-aligned Leipzig windows, but there are no validation VT windows; final test VT results are descriptive only and must not be used to revise this checkpoint.",
              "- Mobitz II has no training examples. VFib was intentionally skipped. These are unsupported heads/classes, not negative cases.",
              "- Shaoxing patient IDs use the previously owner-directed record-ID proxy, so true within-Shaoxing patient independence cannot be confirmed.",
              "- Normalization statistics were inherited from M3 filtered signals while model input is raw/unfiltered; refit raw train-only statistics before a follow-up comparison if changing preprocessing is authorized.",
              "- M6 should perform frozen-checkpoint error analysis, dataset-wise metrics, validation-only threshold calibration where justified, and document unsupported classes without tuning on test.", ""]
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"test_windows": len(test_data), "best_epoch": metadata["best_epoch"], "test_metrics": metrics, "confusion_matrices": str(confusion_dir)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

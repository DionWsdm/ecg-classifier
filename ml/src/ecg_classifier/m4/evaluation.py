"""NumPy evaluation metrics for independently masked multi-task heads."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .model import HEAD_OUTPUTS


HEAD_CLASS_NAMES = {
    "rhythm": ("NSR", "SINUS_TACHYCARDIA", "SINUS_BRADYCARDIA", "SVT", "VT", "VFIB", "AFIB"),
    "pvc": ("Absent", "Present"),
    "pac": ("Absent", "Present"),
    "bbb": ("None", "RBBB", "LBBB"),
    "av_block": ("None", "First-degree", "Mobitz-I", "Mobitz-II", "Complete"),
    "st_elevation": ("Absent", "Present"),
}


def evaluate_multitask(
    logits: Mapping[str, Any],
    targets: Mapping[str, Any],
    binary_threshold: float = 0.0,
    disabled_classes: Mapping[str, list[int] | tuple[int, ...]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute macro-F1, per-class precision/recall/specificity and confusion.

    Binary logits use a default zero-logit threshold; threshold selection is
    intentionally left to a later validation-only training/evaluation step.
    UNKNOWN targets are excluded from each head's metrics.
    """

    results: dict[str, dict[str, Any]] = {}
    for name, output_count in HEAD_OUTPUTS.items():
        scores = _as_numpy(logits[name])
        truth = _as_numpy(targets[name]).reshape(-1).astype(np.int64)
        if scores.shape[0] != truth.shape[0]:
            raise ValueError(f"{name} prediction and target lengths differ")
        known = truth != -1
        truth = truth[known]
        scores = scores[known]
        class_count = 2 if output_count == 1 else output_count
        if truth.size and np.any((truth < 0) | (truth >= class_count)):
            raise ValueError(f"{name} contains target outside supported class range")
        disabled = set(int(index) for index in (disabled_classes or {}).get(name, ()))
        if any(index < 0 or index >= class_count for index in disabled):
            raise ValueError(f"{name} disabled class index is outside [0, {class_count - 1}]")
        if any(np.any(truth == index) for index in disabled):
            raise ValueError(f"{name} has a labeled target for a disabled class")
        if output_count == 1:
            binary_scores = scores.reshape(-1)
            predicted = (binary_scores >= binary_threshold).astype(np.int64)
            probabilities = _sigmoid(binary_scores)[:, None]
            probabilities = np.concatenate((1.0 - probabilities, probabilities), axis=1)
        else:
            prediction_scores = scores.copy()
            if disabled:
                prediction_scores[:, list(disabled)] = -np.inf
            predicted = prediction_scores.argmax(axis=1).astype(np.int64)
            probabilities = _softmax(scores)
        matrix = np.zeros((class_count, class_count), dtype=np.int64)
        for actual, guess in zip(truth, predicted):
            matrix[actual, guess] += 1
        per_class = {}
        f1s = []
        for index, class_name in enumerate(HEAD_CLASS_NAMES[name]):
            tp = int(matrix[index, index])
            fp = int(matrix[:, index].sum() - tp)
            fn = int(matrix[index, :].sum() - tp)
            tn = int(matrix.sum() - tp - fp - fn)
            precision = _ratio(tp, tp + fp)
            recall = _ratio(tp, tp + fn)
            specificity = _ratio(tn, tn + fp)
            f1 = _ratio(2 * tp, 2 * tp + fp + fn)
            if f1 is None:
                f1 = 0.0
            support = int(matrix[index, :].sum())
            per_class[class_name] = {
                "precision": precision,
                "recall_sensitivity": recall,
                "specificity": specificity,
                "f1": f1,
                "support": support,
            }
            f1s.append(f1)
        roc_auc_by_class = {
            class_name: _roc_auc(truth == index, probabilities[:, index])
            for index, class_name in enumerate(HEAD_CLASS_NAMES[name])
        }
        auprc_by_class = {
            class_name: _average_precision(truth == index, probabilities[:, index])
            for index, class_name in enumerate(HEAD_CLASS_NAMES[name])
        }
        valid_aucs = [value for value in roc_auc_by_class.values() if value is not None]
        valid_auprcs = [value for value in auprc_by_class.values() if value is not None]
        results[name] = {
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "macro_f1_supported": float(np.mean([
                per_class[class_name]["f1"]
                for class_name in HEAD_CLASS_NAMES[name]
                if per_class[class_name]["support"] > 0
            ])) if any(item["support"] > 0 for item in per_class.values()) else None,
            "macro_auroc_ovr": float(np.mean(valid_aucs)) if valid_aucs else None,
            "macro_auprc_ovr": float(np.mean(valid_auprcs)) if valid_auprcs else None,
            "known_support": int(truth.size),
            "unknown_excluded": int((~known).sum()),
            "per_class": per_class,
            "per_class_roc_auc_ovr": roc_auc_by_class,
            "per_class_auprc_ovr": auprc_by_class,
            "confusion_matrix": matrix.tolist(),
            "class_names": list(HEAD_CLASS_NAMES[name]),
        }
    return results


def evaluate_multitask_by_dataset(
    logits: Mapping[str, Any],
    targets: Mapping[str, Any],
    datasets: Any,
    binary_threshold: float = 0.0,
    disabled_classes: Mapping[str, list[int] | tuple[int, ...]] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the same metrics separately for each source dataset."""

    dataset_ids = _as_numpy(datasets).reshape(-1).astype(str)
    if any(_as_numpy(logits[head]).shape[0] != dataset_ids.size for head in HEAD_OUTPUTS):
        raise ValueError("dataset identifiers must align with model output batch size")
    return {
        dataset: evaluate_multitask(
            {head: _as_numpy(value)[dataset_ids == dataset] for head, value in logits.items()},
            {head: _as_numpy(value).reshape(-1)[dataset_ids == dataset] for head, value in targets.items()},
            binary_threshold=binary_threshold,
            disabled_classes=disabled_classes,
        )
        for dataset in sorted(set(dataset_ids.tolist()))
    }


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _sigmoid(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores.astype(np.float64), -700, 700)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(scores: np.ndarray) -> np.ndarray:
    values = scores.astype(np.float64)
    if values.shape[0] == 0:
        return values
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _roc_auc(positive: np.ndarray, scores: np.ndarray) -> float | None:
    positive = np.asarray(positive, dtype=bool)
    positive_count = int(positive.sum())
    negative_count = int((~positive).sum())
    if not positive_count or not negative_count:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)


def _average_precision(positive: np.ndarray, scores: np.ndarray) -> float | None:
    positive = np.asarray(positive, dtype=bool)
    positive_count = int(positive.sum())
    if not positive_count:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_positive = positive[order]
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    area = 0.0
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        true_positive += int(sorted_positive[start:stop].sum())
        false_positive += stop - start - int(sorted_positive[start:stop].sum())
        recall = true_positive / positive_count
        precision = true_positive / (true_positive + false_positive)
        area += (recall - previous_recall) * precision
        previous_recall = recall
        start = stop
    return float(area)

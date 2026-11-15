"""Masked multi-task objective; UNKNOWN (-1) targets never enter a loss."""

from __future__ import annotations

from typing import Any, Mapping

from .model import HEAD_OUTPUTS


def masked_multitask_loss(
    logits: Mapping[str, Any],
    targets: Mapping[str, Any],
    loss_weights: Mapping[str, float] | None = None,
    disabled_classes: Mapping[str, list[int] | tuple[int, ...]] | None = None,
    class_weights: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return weighted mean loss and per-head audit values.

    Each active head is averaged over its own known targets. Active-head means
    are then combined using configurable weights and normalized by the sum of
    weights for heads that have at least one known target.
    """

    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("Install requirements-training.txt to calculate PyTorch loss") from error
    if set(logits) != set(HEAD_OUTPUTS) or set(targets) != set(HEAD_OUTPUTS):
        raise ValueError(f"logits and targets must contain exactly {tuple(HEAD_OUTPUTS)}")
    weights = {name: float((loss_weights or {}).get(name, 1.0)) for name in HEAD_OUTPUTS}
    disabled = {name: set(int(index) for index in (disabled_classes or {}).get(name, ())) for name in HEAD_OUTPUTS}
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("loss weights must be non-negative")

    losses: dict[str, Any] = {}
    valid_counts: dict[str, int] = {}
    weighted_losses = []
    active_weight = 0.0
    for name, output_count in HEAD_OUTPUTS.items():
        target = targets[name].reshape(-1).long()
        output = logits[name]
        if output.shape[0] != target.shape[0] or output.shape[1] != output_count:
            raise ValueError(f"{name} logits/target shapes are inconsistent: {tuple(output.shape)} / {tuple(target.shape)}")
        valid = target.ne(-1)
        valid_count = int(valid.sum().item())
        valid_counts[name] = valid_count
        if valid_count:
            selected = target[valid]
            if name in {"pvc", "pac", "st_elevation"}:
                if torch.any((selected < 0) | (selected > 1)):
                    raise ValueError(f"{name} targets must be -1, 0, or 1")
                head_class_weight = (class_weights or {}).get(name)
                positive_weight = None
                if head_class_weight is not None:
                    values = torch.as_tensor(head_class_weight, dtype=output.dtype, device=output.device).reshape(-1)
                    if values.numel() != 2 or torch.any(values < 0):
                        raise ValueError(f"{name} class weights must contain two non-negative values")
                    positive_weight = (values[1] / values[0].clamp_min(torch.finfo(output.dtype).eps)).reshape(1)
                head_loss = functional.binary_cross_entropy_with_logits(
                    output[valid].reshape(-1),
                    selected.to(output.dtype),
                    pos_weight=positive_weight,
                )
            else:
                if torch.any((selected < 0) | (selected >= output_count)):
                    raise ValueError(f"{name} target is outside its supported class range")
                if any(index < 0 or index >= output_count for index in disabled[name]):
                    raise ValueError(f"{name} disabled class index is outside [0, {output_count - 1}]")
                if any(torch.any(selected == index) for index in disabled[name]):
                    raise ValueError(f"{name} has a labeled target for a disabled class")
                active_indices = [index for index in range(output_count) if index not in disabled[name]]
                if not active_indices:
                    raise ValueError(f"all classes for {name} are disabled")
                remap = {class_index: active_index for active_index, class_index in enumerate(active_indices)}
                reindexed = torch.as_tensor([remap[int(value)] for value in selected.tolist()], device=selected.device)
                head_class_weight = (class_weights or {}).get(name)
                ce_weight = None
                if head_class_weight is not None:
                    values = torch.as_tensor(head_class_weight, dtype=output.dtype, device=output.device).reshape(-1)
                    if values.numel() != output_count or torch.any(values < 0):
                        raise ValueError(f"{name} class weights must have {output_count} non-negative values")
                    ce_weight = values[active_indices]
                if ce_weight is None:
                    head_loss = functional.cross_entropy(output[valid][:, active_indices], reindexed)
                else:
                    per_sample_loss = functional.cross_entropy(
                        output[valid][:, active_indices], reindexed, reduction="none"
                    )
                    sample_weights = ce_weight[reindexed]
                    weight_sum = sample_weights.sum()
                    head_loss = (per_sample_loss * sample_weights).sum() / weight_sum.clamp_min(
                        torch.finfo(output.dtype).eps
                    )
            losses[name] = head_loss
            if weights[name] > 0:
                weighted_losses.append(head_loss * weights[name])
                active_weight += weights[name]
        else:
            losses[name] = None

    if active_weight:
        total = sum(weighted_losses) / active_weight
    else:
        total = sum(output.sum() for output in logits.values()) * 0.0
    return total, {"per_head_loss": losses, "valid_count": valid_counts}

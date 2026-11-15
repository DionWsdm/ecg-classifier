"""Reproducible PyTorch checkpoint helpers for a future M5 run."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def save_checkpoint(
    path: Path,
    model: Any,
    optimizer: Any,
    epoch: int,
    config: Mapping[str, Any],
    best_validation_metrics: Mapping[str, Any] | None = None,
) -> None:
    """Persist model/optimizer state and provenance without overwriting files."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("Install requirements-training.txt to save checkpoints") from error
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": dict(config),
            "best_validation_metrics": dict(best_validation_metrics or {}),
        },
        path,
    )


def load_checkpoint(path: Path, model: Any, optimizer: Any | None = None, map_location: str = "cpu") -> dict[str, Any]:
    """Restore model and optional optimizer state from an existing checkpoint."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("Install requirements-training.txt to load checkpoints") from error
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint

"""Shared 1D ResNet and six independent classification heads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


HEAD_OUTPUTS = {"rhythm": 7, "pvc": 1, "pac": 1, "bbb": 3, "av_block": 5, "st_elevation": 1}


def build_model(config_path: Path | None = None) -> Any:
    """Construct the shared model from the explicit M4 JSON configuration."""

    if config_path is None:
        config_path = Path(__file__).resolve().parents[3] / "configs/m4_model.json"
    model_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    architecture = model_config["architecture"]
    return SharedResNet1D(
        input_leads=int(architecture["input_leads"]),
        base_channels=int(architecture["base_channels"]),
        stage_blocks=tuple(int(value) for value in architecture["stage_blocks"]),
        dropout=float(architecture["dropout"]),
    )

try:
    import torch
    from torch import nn
except ImportError:  # Keep data and audit tooling usable without training extras.
    torch = None
    nn = None


if nn is not None:
    class BasicBlock1D(nn.Module):
        expansion = 1

        def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(in_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm1d(channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm1d(channels)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = (
                nn.Sequential(
                    nn.Conv1d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm1d(channels),
                )
                if stride != 1 or in_channels != channels
                else nn.Identity()
            )

        def forward(self, value: Any) -> Any:
            residual = self.downsample(value)
            value = self.relu(self.bn1(self.conv1(value)))
            value = self.bn2(self.conv2(value))
            return self.relu(value + residual)


    class SharedResNet1D(nn.Module):
        """ResNet-18-style shared encoder for inputs shaped ``[B, 12, 5000]``."""

        def __init__(
            self,
            input_leads: int = 12,
            base_channels: int = 64,
            stage_blocks: tuple[int, int, int, int] = (2, 2, 2, 2),
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            if input_leads != 12 or base_channels <= 0 or len(stage_blocks) != 4 or min(stage_blocks) <= 0:
                raise ValueError("Model requires 12 input leads and four positive ResNet stage depths")
            if not 0 <= dropout < 1:
                raise ValueError("dropout must be in [0, 1)")
            self.input_leads = input_leads
            self.stem = nn.Sequential(
                nn.Conv1d(input_leads, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(base_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            )
            current_channels = base_channels
            stages = []
            for stage_index, (channels, block_count) in enumerate(zip(
                (base_channels, base_channels * 2, base_channels * 4, base_channels * 8), stage_blocks
            )):
                blocks = [BasicBlock1D(current_channels, channels, stride=1 if stage_index == 0 else 2)]
                current_channels = channels
                blocks.extend(BasicBlock1D(current_channels, channels) for _ in range(block_count - 1))
                stages.append(nn.Sequential(*blocks))
            self.stages = nn.Sequential(*stages)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.dropout = nn.Dropout(dropout)
            self.heads = nn.ModuleDict({name: nn.Linear(current_channels, count) for name, count in HEAD_OUTPUTS.items()})

        def forward(self, signal: Any) -> dict[str, Any]:
            if signal.ndim != 3 or signal.shape[1] != 12 or signal.shape[2] != 5000:
                raise ValueError(f"expected [B, 12, 5000] input, received {tuple(signal.shape)}")
            embedding = self.pool(self.stages(self.stem(signal))).squeeze(-1)
            embedding = self.dropout(embedding)
            return {name: head(embedding) for name, head in self.heads.items()}
else:
    class SharedResNet1D:  # pragma: no cover - exercised only without optional dependency
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for SharedResNet1D; install requirements-training.txt")

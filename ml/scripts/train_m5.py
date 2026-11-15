"""Run M5 RAW baseline training or its train/validation-only smoke test."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ecg_classifier.m5.training import train


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="one epoch, at most two records per train/validation split")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/m5_training.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/splits/m5_raw_training_windows.jsonl.gz")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory(prefix="ecg_m5_smoke_", dir=ROOT) as tmp:
            result = train(args.config, args.manifest, Path(tmp) / "smoke", max_epochs=1, limit_per_split=2)
            print(json.dumps({"smoke_test": "passed", "best_epoch": result["best_epoch"], "train_count": result["training_count"], "validation_count": result["validation_count"]}, indent=2))
        return
    run_dir = args.run_dir or ROOT / "checkpoints" / "m5_raw_baseline" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    result = train(args.config, args.manifest, run_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

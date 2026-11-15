"""Run M3 preprocessing for one or more locally available ECG datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from src.ecg_classifier.preprocessing import PreprocessingConfig, load_config, run_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("shaoxing", "leipzig", "ptb_xl", "all"), default="all")
    parser.add_argument("--config", type=Path, default=project_root / "configs" / "preprocessing.json")
    parser.add_argument("--output-root", type=Path, default=project_root / "datasets" / "processed" / "m3")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N headers (useful for a smoke run)")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    config: PreprocessingConfig = load_config(args.config)
    datasets = ("shaoxing", "leipzig", "ptb_xl") if args.dataset == "all" else (args.dataset,)
    results = [run_dataset(name, project_root, args.output_root, config, args.limit) for name in datasets]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

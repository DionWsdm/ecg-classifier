"""Train the F2 + Random Forest M5 feature baseline."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.m5.classical_training import (  # noqa: E402
    PROJECT_ROOT,
    publish_reports,
    train_classical_condition,
    write_classical_summaries,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate F2 + Random Forest on M4 features.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/m5_f2_randomforest.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="fit bounded train/validation samples for all tasks; skip SFS and do not use test labels",
    )
    args = parser.parse_args()
    if args.smoke_test:
        with tempfile.TemporaryDirectory(prefix="ecg_m5_f2_rf_smoke_", dir=PROJECT_ROOT) as temp:
            result = train_classical_condition(args.config, Path(temp) / "smoke", "RandomForest", smoke_test=True)
        print(json.dumps(result, indent=2))
        return
    run_dir = args.run_dir or (
        PROJECT_ROOT / "checkpoints" / "m5_f2_randomforest" /
        datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    )
    result = train_classical_condition(args.config, run_dir, "RandomForest")
    write_classical_summaries(run_dir)
    reports = publish_reports(run_dir)
    print(json.dumps({
        **result,
        "published_reports": {key: path.relative_to(PROJECT_ROOT).as_posix() for key, path in reports.items()},
    }, indent=2))


if __name__ == "__main__":
    main()

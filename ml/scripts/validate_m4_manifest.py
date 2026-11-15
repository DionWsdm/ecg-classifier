"""Validate M4 labels, reusable split assignments, and manifest coverage."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ecg_classifier.labels import LabelTargets, map_source_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEADS = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")


def validate() -> dict[str, Any]:
    manifest = PROJECT_ROOT / "datasets/splits/m4_baseline_raw_patient_split.jsonl"
    source_split = PROJECT_ROOT / "datasets/splits/m3_patient_split_record_id_proxy.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_rows = [json.loads(line) for line in source_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {(row["dataset"], str(row["record_id"])): row for row in expected_rows}
    failures: list[str] = []
    observed: set[tuple[str, str]] = set()
    patient_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    checks = 0
    for row in rows:
        checks += 1
        key = (row["dataset"], str(row["record_id"]))
        if key in observed:
            failures.append(f"duplicate record {key}")
        observed.add(key)
        source = expected.get(key)
        if source is None or source["split"] != row["split"] or str(source["patient_id"]) != str(row["patient_id"]):
            failures.append(f"split/patient assignment mismatch {key}")
        patient_splits[(row["dataset"], str(row["patient_id"]))].add(row["split"])
        labels = row.get("labels", {})
        try:
            checked = LabelTargets(**{head: int(labels[head]) for head in HEADS})
            checks += 1
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"invalid label schema {key}: {error}")
            continue
        if row["dataset"] in {"SHAOXING", "PTB_XL"}:
            mapped = map_source_labels(row["dataset"], row.get("source_label_codes", ())).labels
            if mapped != checked:
                failures.append(f"mapped labels do not reproduce stored targets {key}")
            checks += 1
        elif checked != LabelTargets():
            failures.append(f"Leipzig must remain UNKNOWN pending record-level mapping {key}")
        if row.get("sampling_rate_hz") != 500 or row.get("shape") != [12, 5000]:
            failures.append(f"input shape/rate mismatch {key}")
        checks += 1
    for patient_key, splits in patient_splits.items():
        checks += 1
        if len(splits) != 1:
            failures.append(f"patient leakage {patient_key}: {sorted(splits)}")
    missing = set(expected) - observed
    if missing:
        failures.append(f"missing source split rows: {len(missing)}")
    return {
        "manifest": manifest.relative_to(PROJECT_ROOT).as_posix(),
        "records": len(rows),
        "source_split_records": len(expected_rows),
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }


def main() -> None:
    result = validate()
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

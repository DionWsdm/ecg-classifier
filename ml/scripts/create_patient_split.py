"""Create a reproducible patient-level split from accepted M3 records."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _patient_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    names = ("train", "validation", "test")
    exact = {name: total * ratios[name] for name in names}
    counts = {name: int(exact[name]) for name in names}
    remaining = total - sum(counts.values())
    order = sorted(names, key=lambda name: (exact[name] - counts[name], -names.index(name)), reverse=True)
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def create_split(config_path: Path, output_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ratios = config["ratios"]
    if set(ratios) != {"train", "validation", "test"} or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must define train/validation/test and sum to 1")
    rng = random.Random(int(config["seed"]))
    output_rows: list[dict[str, str]] = []
    summary: dict[str, Any] = {
        "seed": int(config["seed"]),
        "ratios": ratios,
        "split_unit": "patient_id",
        "patient_id_sources": config.get("patient_id_sources", {}),
        "datasets": {},
        "excluded_datasets": {},
    }

    for dataset in config["datasets"]:
        manifest_path = PROJECT_ROOT / "datasets" / "processed" / "m3" / dataset / "manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"M3 manifest not found: {manifest_path}")
        records = _read_jsonl(manifest_path)
        patient_to_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        record_ids: set[str] = set()
        for record in records:
            patient = record.get("patient_id")
            record_id = str(record.get("record_id", ""))
            if patient is None or not str(patient).strip():
                raise ValueError(f"{dataset} record {record_id} has no patient_id; cannot split safely")
            if not record_id or record_id in record_ids:
                raise ValueError(f"{dataset} manifest has empty or duplicate record_id: {record_id!r}")
            record_ids.add(record_id)
            patient_to_records[str(patient)].append(record)

        patients = sorted(patient_to_records)
        rng.shuffle(patients)
        counts = _patient_counts(len(patients), ratios)
        assignments: dict[str, str] = {}
        start = 0
        for split_name in ("train", "validation", "test"):
            stop = start + counts[split_name]
            assignments.update((patient, split_name) for patient in patients[start:stop])
            start = stop
        if len(assignments) != len(patients):
            raise RuntimeError(f"Not all {dataset} patients were assigned")

        split_records: Counter[str] = Counter()
        for patient, patient_records in patient_to_records.items():
            split_name = assignments[patient]
            for record in patient_records:
                output_rows.append(
                    {
                        "dataset": dataset.upper(),
                        "record_id": str(record["record_id"]),
                        "patient_id": patient,
                        "patient_id_source": config.get("patient_id_sources", {}).get(dataset, "source_dataset_metadata"),
                        "split": split_name,
                    }
                )
                split_records[split_name] += 1
        summary["datasets"][dataset] = {
            "record_count": len(records),
            "patient_count": len(patients),
            "patients_by_split": counts,
            "records_by_split": dict(split_records),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in sorted(output_rows, key=lambda item: (item["dataset"], item["record_id"])):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary["manifest"] = output_path.relative_to(PROJECT_ROOT).as_posix()
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/split.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_path = args.output or Path(config.get("output_manifest", "datasets/splits/m3_patient_split.jsonl"))
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    summary = create_split(args.config, output_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

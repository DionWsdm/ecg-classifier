"""Validate that F0/F1/F2 VT supplemental rows use identical M5 windows."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate(root: Path = ROOT) -> tuple[list[dict], dict]:
    windows_path = root / "datasets/splits/m5_raw_training_windows.jsonl.gz"
    split_path = root / "datasets/splits/m4_feature_dataset_patient_split.jsonl"
    schema_path = root / "reports/m4_feature_schema.csv"
    filter_config_path = root / "configs/filter_config.yaml"
    expected = {
        row["segment_id"]: row for row in read_jsonl_gzip(windows_path)
        if row["dataset"].upper() == "LEIPZIG" and int(row["labels"]["rhythm"]) == 4
    }
    if not expected:
        raise ValueError("No Leipzig VT windows found in the approved M5 window manifest")
    assignments = {}
    with split_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            assignments[(row["dataset"].upper(), str(row["record_id"]))] = row
    feature_columns = [
        row["feature_column"] for row in csv.DictReader(schema_path.open("r", encoding="utf-8-sig", newline=""))
        if row["included_in_matrix"].strip().lower() == "true"
    ]
    if len(feature_columns) != 168:
        raise ValueError(f"Expected 168 approved feature columns, got {len(feature_columns)}")
    expected_filter_hash = sha256(filter_config_path)
    expected_sets = set(expected)
    summaries = []
    reference_metadata = None
    for condition in ("F0", "F1", "F2"):
        matrix_path = root / f"datasets/processed/m5_full_filtered_v1/supplemental/m5_{condition.lower()}_leipzig_vt_features.csv.gz"
        if not matrix_path.is_file():
            raise FileNotFoundError(matrix_path)
        with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or ())
            required = set(feature_columns) | {
                "filter_variant", "filter_config_sha256", "dataset", "record_id", "segment_id",
                "patient_id", "split", "window_start_seconds", "source_header_path",
                *(f"label_{head}" for head in ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")),
            }
            if not required.issubset(fields):
                raise ValueError(f"{condition} VT matrix misses columns: {sorted(required - fields)}")
            rows = list(reader)
        found = {row["segment_id"]: row for row in rows}
        if len(found) != len(rows):
            raise ValueError(f"{condition} VT matrix contains duplicate segment IDs")
        if set(found) != expected_sets:
            raise ValueError(
                f"{condition} VT window coverage differs from manifest: "
                f"missing={len(expected_sets - set(found))}, extra={len(set(found) - expected_sets)}"
            )
        metadata = {}
        by_split = defaultdict(lambda: {"window_count": 0, "patients": set(), "records": set()})
        for segment_id, row in found.items():
            window = expected[segment_id]
            key = ("LEIPZIG", str(window["record_id"]))
            assignment = assignments.get(key)
            if assignment is None:
                raise ValueError(f"{segment_id} has no M4 patient-level assignment")
            if (str(assignment["patient_id"]) != str(window["patient_id"])
                    or assignment["split"] != window["split"]):
                raise ValueError(f"{segment_id} differs from the M4 patient/split assignment")
            if (row["filter_variant"] != condition or row["filter_config_sha256"] != expected_filter_hash
                    or row["dataset"].upper() != "LEIPZIG" or row["record_id"] != str(window["record_id"])
                    or row["patient_id"] != str(window["patient_id"]) or row["split"] != window["split"]
                    or not math.isclose(float(row["window_start_seconds"]), float(window["window_start_seconds"]), abs_tol=1e-9)):
                raise ValueError(f"{condition}/{segment_id} has mismatched filter provenance or window metadata")
            for feature in feature_columns:
                value = row[feature].strip()
                if value:
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError(f"Non-finite feature {feature} in {condition}/{segment_id}")
            metadata[segment_id] = (
                row["record_id"], row["patient_id"], row["split"], row["window_start_seconds"],
                row["source_header_path"],
            )
            stats = by_split[row["split"]]
            stats["window_count"] += 1
            stats["patients"].add(row["patient_id"])
            stats["records"].add(row["record_id"])
            if int(row["label_rhythm"]) != 4 or any(
                int(row[f"label_{head}"]) != -1
                for head in ("pvc", "pac", "bbb", "av_block", "st_elevation")
            ):
                raise ValueError(f"{condition}/{segment_id} has unexpected task labels")
        if reference_metadata is None:
            reference_metadata = metadata
        elif metadata != reference_metadata:
            raise ValueError(f"{condition} window metadata does not match the other filter conditions")
        for split in ("train", "validation", "test"):
            stat = by_split[split]
            summaries.append({
                "condition": condition, "split": split, "window_count": stat["window_count"],
                "unique_patient_count": len(stat["patients"]), "unique_record_count": len(stat["records"]),
                "feature_count": len(feature_columns), "alignment_status": "PASS",
            })
    metadata = {
        "window_manifest_sha256": sha256(windows_path), "split_manifest_sha256": sha256(split_path),
        "feature_schema_sha256": sha256(schema_path), "filter_config_sha256": expected_filter_hash,
        "expected_vt_window_count": len(expected),
    }
    return summaries, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-stem", help="optional report stem; existing report files are not overwritten")
    args = parser.parse_args()
    summary_rows, metadata = validate()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = args.report_stem or f"m5_vt_filter_alignment_{stamp}"
    report_csv = ROOT / "reports" / f"{stem}.csv"
    report_md = ROOT / "reports" / f"{stem}.md"
    if report_csv.exists() or report_md.exists():
        raise FileExistsError(f"refusing to overwrite validation reports for {stem}")
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    with report_csv.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    lines = [
        "# M5 Leipzig VT Filter Alignment", "",
        "Validated F0, F1, and F2 supplemental features against the same M5 Leipzig VT window manifest and the approved M4 patient split.", "",
        f"- VT episode windows: **{metadata['expected_vt_window_count']}** per condition.",
        f"- Window manifest SHA-256: `{metadata['window_manifest_sha256']}`.",
        f"- M4 split manifest SHA-256: `{metadata['split_manifest_sha256']}`.",
        f"- Feature schema SHA-256: `{metadata['feature_schema_sha256']}`.",
        f"- Filter configuration SHA-256: `{metadata['filter_config_sha256']}`.",
        "- All conditions have identical segment IDs, patient IDs, source records, window offsets, labels, and split assignments.",
        "- Rhythm VT has no validation windows in the fixed M4 split. Validation metrics for VT therefore remain unavailable; test VT results are final descriptive evaluation only.",
        "", "| Condition | Split | VT windows | Unique patients | Unique records | Features | Alignment |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['condition']} | {row['split']} | {row['window_count']} | {row['unique_patient_count']} | "
            f"{row['unique_record_count']} | {row['feature_count']} | {row['alignment_status']} |"
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report_md": str(report_md), "report_csv": str(report_csv), **metadata}, indent=2))


if __name__ == "__main__":
    main()

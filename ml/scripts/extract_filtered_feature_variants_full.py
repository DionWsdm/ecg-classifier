"""Stream F0/F1/F2 feature extraction over the approved M4 manifest.

This is deliberately separate from the three-record pilot runner. It reads
the M4 RAW matrix/status and original WFDB signals, writes into a new versioned
root, and never modifies the existing RAW or pilot artifacts.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.m4.feature_dataset import CLASS_COUNTS, HEADS  # noqa: E402
from preprocessing.filters import FilterError, apply_filter_variant, load_filter_config  # noqa: E402
from scripts.extract_ecg_features import LEAD_FEATURE_FIELDS, WAVEFORM_FIELDS, _detect_waveform_features, _lead_features  # noqa: E402
from scripts.extract_filtered_feature_variants import _load_raw_record, _sanitize_waveform_features  # noqa: E402


VARIANTS = ("F0", "F1", "F2")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", *(f"V{i}" for i in range(1, 7)))
FEATURES = (
    "mean_amplitude_mv", "standard_deviation_mv", "minimum_amplitude_mv",
    "maximum_amplitude_mv", "peak_to_peak_amplitude_mv", "rms_amplitude_mv",
    "candidate_count", "r_peak_count", "heart_rate_bpm_from_median_rr",
    "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms", "qrs_valid_beat_count",
    "median_qrs_duration_ms",
)
DEFAULT_CONFIG = PROJECT_ROOT / "configs/filter_config.yaml"
DEFAULT_MANIFEST = PROJECT_ROOT / "datasets/splits/m4_feature_dataset_patient_split.jsonl"
DEFAULT_MATRIX_ROOT = PROJECT_ROOT / "datasets/feature_matrices"
DEFAULT_SCHEMA = PROJECT_ROOT / "reports/m4_feature_schema.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets/processed/m5_full_filtered_v1"
DEFAULT_REPORT = PROJECT_ROOT / "reports/m4_full_filtered_extraction.md"
DEFAULT_SUMMARY = PROJECT_ROOT / "reports/m4_full_filtered_extraction_summary.csv"


class ExtractionError(RuntimeError):
    """Raised when the M4 inputs or a resumable output is inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    partial.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv_groups(path: Path, keys: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], list[dict[str, str]]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from groupby(csv.DictReader(stream), key=lambda row: tuple(row[name] for name in keys))


def _manifest_index(path: Path, pilot_keys: set[tuple[str, str]] | None = None) -> tuple[list[dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    source_rows = _read_jsonl(path)
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in source_rows:
        dataset = str(row.get("dataset", "")).strip().upper()
        record_id = str(row.get("record_id", "")).strip()
        patient_id = str(row.get("patient_id", "")).strip()
        split = str(row.get("split", "")).strip()
        header = str(row.get("source_header_path", "")).strip()
        if not all((dataset, record_id, patient_id, split, header)):
            raise ExtractionError(f"M4 manifest row missing required identity/split/source metadata: {row}")
        if split not in {"train", "validation", "test"}:
            raise ExtractionError(f"unsupported split {split!r} for {dataset}/{record_id}")
        key = (dataset, record_id)
        if key in index:
            raise ExtractionError(f"duplicate M4 manifest record: {key}")
        index[key] = {
            "dataset": dataset, "record_id": record_id, "patient_id": patient_id,
            "patient_id_source": str(row.get("patient_id_source", "")), "split": split,
            "source_header_path": header,
        }
    if pilot_keys is not None:
        missing = pilot_keys - set(index)
        if missing:
            raise ExtractionError(f"pilot smoke records are missing from M4 manifest: {sorted(missing)}")
        selected = [row for row in index.values() if (row["dataset"], row["record_id"]) in pilot_keys]
        index = {(row["dataset"], row["record_id"]): row for row in selected}
        source_rows = selected
    return source_rows, index


def _validate_schema(schema_path: Path, matrix_columns: list[str]) -> list[str]:
    with schema_path.open("r", encoding="utf-8", newline="") as stream:
        included = [row["feature_column"] for row in csv.DictReader(stream) if row["included_in_matrix"].lower() == "true"]
    if len(included) != 168 or len(set(included)) != 168:
        raise ExtractionError(f"M4 schema must define exactly 168 unique feature columns; found {len(included)}")
    absent = sorted(set(included) - set(matrix_columns))
    if absent:
        raise ExtractionError(f"M4 RAW matrix is missing approved schema columns: {absent[:8]}")
    return included


def _reference_record(row: dict[str, str], manifest_row: dict[str, str], feature_columns: list[str]) -> dict[str, Any]:
    key = (row["dataset"].strip().upper(), row["record_id"].strip())
    if key != (manifest_row["dataset"], manifest_row["record_id"]):
        raise ExtractionError(f"manifest/matrix record key mismatch: {key}")
    if row["record_valid"].strip().lower() != "true":
        raise ExtractionError(f"QC-invalid row appears in M4 split manifest: {key}")
    for field in ("patient_id", "patient_id_source", "split"):
        if row.get(field, "").strip() != manifest_row[field]:
            raise ExtractionError(f"M4 matrix/manifest {field} mismatch for {key}")
    labels: dict[str, int] = {}
    for head in HEADS:
        value = row.get(f"label_{head}", "").strip()
        if not value:
            raise ExtractionError(f"missing M4 label cell for {key}/{head}")
        label = int(value)
        if label < -1 or label >= CLASS_COUNTS[head]:
            raise ExtractionError(f"invalid M4 label {label} for {key}/{head}")
        labels[f"label_{head}"] = label
    base = {key_name: value for key_name, value in row.items() if key_name not in feature_columns}
    base.update({
        "dataset": manifest_row["dataset"], "record_id": manifest_row["record_id"],
        "patient_id": manifest_row["patient_id"], "patient_id_source": manifest_row["patient_id_source"],
        "split": manifest_row["split"], "split_manifest_match": "True", "record_valid": "True",
        "source_header_path": manifest_row["source_header_path"],
        **{name: str(value) for name, value in labels.items()},
    })
    base["sampling_rate_hz"] = row["sampling_rate_hz"].strip()
    base["window_duration_seconds"] = row["window_duration_seconds"].strip()
    base["sample_count"] = row["sample_count"].strip()
    base["units"] = row["units"].strip()
    return {"key": key, "base": base, "labels": labels}


def _source_record_stream(
    matrix_path: Path,
    status_path: Path,
    manifest_index: dict[tuple[str, str], dict[str, str]],
    feature_columns: list[str],
) -> Iterator[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as matrix_stream:
        matrix_reader = csv.DictReader(matrix_stream)
        status_groups = iter(_csv_groups(status_path, ("dataset", "record_id")))
        for row in matrix_reader:
            key = (row["dataset"].strip().upper(), row["record_id"].strip())
            try:
                status_key, status_iter = next(status_groups)
            except StopIteration as error:
                raise ExtractionError(f"RAW status sidecar ended before matrix row {key}") from error
            normalized_status_key = (status_key[0].strip().upper(), status_key[1].strip())
            if normalized_status_key != key:
                raise ExtractionError(f"RAW matrix/status ordering or record mismatch: {key} != {normalized_status_key}")
            status_rows = list(status_iter)
            if len(status_rows) != len(LEADS) or {item["lead"] for item in status_rows} != set(LEADS):
                raise ExtractionError(f"RAW status sidecar must have exactly 12 distinct leads for {key}")
            if key not in manifest_index:
                continue
            if key in seen:
                raise ExtractionError(f"duplicate RAW matrix record: {key}")
            seen.add(key)
            record = _reference_record(row, manifest_index[key], feature_columns)
            record["lead_status"] = {item["lead"]: item for item in status_rows}
            record["sampling_rate_hz"] = float(row["sampling_rate_hz"])
            record["duration_seconds"] = float(row["window_duration_seconds"])
            record["sample_count"] = int(row["sample_count"])
            yield record
    missing = set(manifest_index) - seen
    if missing:
        raise ExtractionError(f"M4 manifest records missing from RAW matrix: {len(missing)}; examples={sorted(missing)[:8]}")


def _reference_index(
    matrix_path: Path,
    manifest_index: dict[tuple[str, str], dict[str, str]],
    feature_columns: list[str],
) -> dict[tuple[str, str], dict[str, str]]:
    """Keep only compact expected metadata/labels, never the full feature matrix."""
    reference: dict[tuple[str, str], dict[str, str]] = {}
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"].strip().upper(), row["record_id"].strip())
            if key not in manifest_index:
                continue
            if key in reference:
                raise ExtractionError(f"duplicate RAW feature matrix key: {key}")
            ref = _reference_record(row, manifest_index[key], feature_columns)
            reference[key] = ref["base"]
    missing = set(manifest_index) - set(reference)
    if missing:
        raise ExtractionError(f"RAW matrix lacks {len(missing)} M4 records; examples={sorted(missing)[:8]}")
    return reference


def _blank_features(row: dict[str, Any], feature_columns: list[str]) -> None:
    for column in feature_columns:
        row[column] = ""


def _status_output(
    variant: str,
    record: dict[str, Any],
    lead: str,
    r_status: str,
    r_reason: str,
    qrs_status: str,
    qrs_reason: str,
    rr_intervals: str = "",
    qrs_durations: str = "",
) -> dict[str, str]:
    source = record["lead_status"][lead]
    return {
        "filter_variant": variant,
        "dataset": record["base"]["dataset"],
        "record_id": record["base"]["record_id"],
        "patient_id": record["base"]["patient_id"],
        "split": record["base"]["split"],
        "lead": lead,
        "lead_valid": source["lead_valid"],
        "lead_reason": source["lead_reason"],
        "r_peak_status": r_status,
        "r_peak_reason": r_reason,
        "qrs_status": qrs_status,
        "qrs_reason": qrs_reason,
        "rr_intervals_ms": rr_intervals,
        "qrs_durations_ms": qrs_durations,
    }


def _number(value: Any) -> str:
    return "" if value is None else str(value)


def _process_record(
    record: dict[str, Any],
    config: dict[str, Any],
    config_hash: str,
    feature_columns: list[str],
) -> dict[str, dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}
    key = record["key"]
    header_path = PROJECT_ROOT / record["base"]["source_header_path"]
    try:
        raw, header, _payload = _load_raw_record(header_path, record["duration_seconds"])
        if header.record_id != record["base"]["record_id"]:
            raise FilterError(f"source header record_id {header.record_id!r} does not match manifest")
        if not np.isclose(header.sampling_rate_hz, record["sampling_rate_hz"]):
            raise FilterError("source header sampling rate differs from M4 RAW matrix")
        if raw.shape != (len(LEADS), record["sample_count"]):
            raise FilterError(f"source signal shape {raw.shape} differs from M4 sample count")
        source_error = ""
    except Exception as error:  # Preserve a row and explicit failure status for every manifest record.
        raw = None
        source_error = f"{type(error).__name__}: {error}"

    for variant in VARIANTS:
        matrix = None
        filter_error = ""
        if raw is not None:
            try:
                matrix = apply_filter_variant(raw, record["sampling_rate_hz"], variant, config)
            except Exception as error:
                filter_error = f"{type(error).__name__}: {error}"
        base = dict(record["base"])
        base["filter_variant"] = variant
        base["filter_config_sha256"] = config_hash
        _blank_features(base, feature_columns)
        status_rows: list[dict[str, str]] = []
        feature_row = {**base}
        if raw is None:
            record_status = "source_failed"
            failure_reason = source_error
            for lead in LEADS:
                status_rows.append(_status_output(variant, record, lead, "not_run_source_failed", source_error, "not_run_source_failed", source_error))
        elif matrix is None:
            record_status = "filter_failed"
            failure_reason = filter_error
            for lead in LEADS:
                status_rows.append(_status_output(variant, record, lead, "not_run_filter_failed", filter_error, "not_run_filter_failed", filter_error))
        else:
            record_status = "success"
            failure_reason = ""
            for lead_index, lead in enumerate(LEADS):
                source_status = record["lead_status"][lead]
                signal = matrix[lead_index]
                lead_valid = source_status["lead_valid"].strip().lower() == "true"
                if not lead_valid:
                    waveform = _sanitize_waveform_features(_detect_waveform_features(np.empty(0, dtype=np.float64), record["sampling_rate_hz"]))
                    waveform["r_peak_detection_reason"] = f"source_lead_invalid:{source_status.get('lead_reason', '')}"
                    waveform["qrs_detection_reason"] = "r_peak_detection_not_run_lead_invalid"
                    _sanitize_waveform_features(waveform)
                    amplitude = {}
                else:
                    amplitude = _lead_features(signal)
                    waveform = _sanitize_waveform_features(_detect_waveform_features(signal, record["sampling_rate_hz"]))
                computed = {**amplitude, **waveform}
                for feature in FEATURES:
                    column = f"{lead}__{feature}"
                    if column in feature_row:
                        if feature in {
                            "candidate_count", "r_peak_count", "heart_rate_bpm_from_median_rr",
                            "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms",
                        } and waveform.get("r_peak_detection_status") != "success":
                            value = None
                        elif feature in {"qrs_valid_beat_count", "median_qrs_duration_ms"} and waveform.get("qrs_detection_status") != "success":
                            value = None
                        else:
                            value = computed.get(feature)
                        feature_row[column] = _number(value)
                r_status = str(waveform.get("r_peak_detection_status", "failed"))
                qrs_status = str(waveform.get("qrs_detection_status", "failed"))
                status_rows.append(_status_output(
                    variant, record, lead,
                    r_status, str(waveform.get("r_peak_detection_reason") or ""),
                    qrs_status, str(waveform.get("qrs_detection_reason") or ""),
                    str(waveform.get("rr_intervals_ms") or ""),
                    str(waveform.get("qrs_durations_ms") or ""),
                ))
        for row in status_rows:
            row["filter_config_sha256"] = config_hash
        outputs[variant] = {
            "matrix": feature_row,
            "status": status_rows,
            "extraction": {
                "condition": variant,
                "dataset": record["base"]["dataset"],
                "record_id": record["base"]["record_id"],
                "patient_id": record["base"]["patient_id"],
                "split": record["base"]["split"],
                "status": record_status,
                "reason": failure_reason,
                "filter_config_sha256": config_hash,
                "source_header_path": record["base"]["source_header_path"],
            },
        }
    return outputs


def _write_gzip_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> int:
    count = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: "" if row.get(field) is None else row.get(field, "") for field in fields})
            count += 1
    return count


def _batch_signature(records: list[dict[str, Any]]) -> str:
    return _json_hash([(r["key"][0], r["key"][1]) for r in records])


def _validate_finished_batch(batch_dir: Path, expected_records: list[dict[str, Any]], signature: str) -> bool:
    marker = batch_dir / "batch.json"
    if not batch_dir.is_dir() or not marker.is_file():
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        if metadata.get("record_count") != len(expected_records) or metadata.get("record_keys_sha256") != signature:
            return False
        for filename, expected_hash in metadata["files_sha256"].items():
            path = batch_dir / filename
            if not path.is_file() or _sha256(path) != expected_hash:
                return False
        return len(metadata["files_sha256"]) == len(VARIANTS) * 2 + 1
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write_batch(
    batch_root: Path,
    batch_index: int,
    records: list[dict[str, Any]],
    result_rows: list[dict[str, dict[str, Any]]],
    matrix_fields: list[str],
    status_fields: list[str],
    config_hash: str,
) -> Path:
    final_dir = batch_root / f"batch_{batch_index:05d}"
    temp_dir = batch_root / f"batch_{batch_index:05d}.incomplete-{os.getpid()}-{time.time_ns()}"
    temp_dir.mkdir(parents=True)
    file_hashes: dict[str, str] = {}
    extraction_fields = ["condition", "dataset", "record_id", "patient_id", "split", "status", "reason", "filter_config_sha256", "source_header_path"]
    for variant in VARIANTS:
        matrix_name = f"{variant.lower()}_features.csv.gz"
        status_name = f"{variant.lower()}_feature_status.csv.gz"
        matrices = [result[variant]["matrix"] for result in result_rows]
        statuses = [status for result in result_rows for status in result[variant]["status"]]
        _write_gzip_csv(temp_dir / matrix_name, matrices, matrix_fields)
        _write_gzip_csv(temp_dir / status_name, statuses, status_fields)
        file_hashes[matrix_name] = _sha256(temp_dir / matrix_name)
        file_hashes[status_name] = _sha256(temp_dir / status_name)
    extraction_name = "extraction_status.csv.gz"
    extractions = [result[variant]["extraction"] for result in result_rows for variant in VARIANTS]
    _write_gzip_csv(temp_dir / extraction_name, extractions, extraction_fields)
    file_hashes[extraction_name] = _sha256(temp_dir / extraction_name)
    marker_value = {
        "batch_index": batch_index,
        "record_count": len(records),
        "record_keys_sha256": _batch_signature(records),
        "filter_config_sha256": config_hash,
        "files_sha256": file_hashes,
    }
    (temp_dir / "batch.json").write_text(json.dumps(marker_value, indent=2, sort_keys=True), encoding="utf-8")
    if final_dir.exists():
        raise ExtractionError(f"refusing to overwrite existing batch directory: {final_dir}")
    temp_dir.replace(final_dir)
    return final_dir


def _merge_shards(batch_dirs: list[Path], filename: str, output_path: Path, fields: list[str]) -> int:
    partial = output_path.with_name(output_path.name + ".partial")
    if partial.exists():
        partial.unlink()
    count = 0
    with gzip.open(partial, "wt", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for batch_dir in batch_dirs:
            with gzip.open(batch_dir / filename, "rt", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != fields:
                    raise ExtractionError(f"shard schema mismatch in {batch_dir / filename}")
                for row in reader:
                    writer.writerow(row)
                    count += 1
    partial.replace(output_path)
    return count


def _verify_final(
    matrix_path: Path,
    status_path: Path,
    variant: str,
    matrix_fields: list[str],
    status_fields: list[str],
    expected_keys: list[tuple[str, str]],
    reference: dict[tuple[str, str], dict[str, Any]],
    feature_columns: list[str],
    config_hash: str,
) -> dict[str, Any]:
    counts = Counter()
    splits = Counter()
    datasets = Counter()
    failures: Counter[str] = Counter()
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != matrix_fields:
            raise ExtractionError(f"final {variant} matrix schema mismatch")
        for index, row in enumerate(reader):
            key = (row["dataset"], row["record_id"])
            if index >= len(expected_keys) or key != expected_keys[index]:
                raise ExtractionError(f"final {variant} row order/record mismatch at {index}: {key}")
            expected = reference[key]
            for field in ("patient_id", "patient_id_source", "split", "record_valid", "sampling_rate_hz", "window_duration_seconds", "sample_count", "units"):
                if row.get(field, "") != expected.get(field, ""):
                    raise ExtractionError(f"final {variant} metadata mismatch {field} for {key}")
            for head in HEADS:
                if row.get(f"label_{head}", "") != expected.get(f"label_{head}", ""):
                    raise ExtractionError(f"final {variant} label mismatch {head} for {key}")
            if row["filter_variant"] != variant or row["filter_config_sha256"] != config_hash:
                raise ExtractionError(f"final {variant} filter provenance mismatch for {key}")
            counts["records"] += 1
            splits[row["split"]] += 1
            datasets[row["dataset"]] += 1
            if not any((row.get(c) or "").strip() for c in feature_columns):
                failures["record_with_all_features_missing"] += 1
    if counts["records"] != len(expected_keys):
        raise ExtractionError(f"final {variant} row count {counts['records']} != expected {len(expected_keys)}")
    status_counts = Counter()
    with gzip.open(status_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != status_fields:
            raise ExtractionError(f"final {variant} status schema mismatch")
        expected_leads = set(LEADS)
        lead_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in reader:
            key = (row["dataset"], row["record_id"])
            if key not in reference:
                raise ExtractionError(f"unexpected status-sidecar record {key}")
            if row["filter_variant"] != variant or row.get("filter_config_sha256") != config_hash:
                raise ExtractionError(f"status filter provenance mismatch for {key}/{row.get('lead')}")
            if row["lead"] in lead_sets[key]:
                raise ExtractionError(f"duplicate status lead {key}/{row['lead']}")
            lead_sets[key].add(row["lead"])
            status_counts["lead_rows"] += 1
            status_counts[f"r:{row['r_peak_status']}"] += 1
            status_counts[f"qrs:{row['qrs_status']}"] += 1
        if len(lead_sets) != len(expected_keys) or any(leads != expected_leads for leads in lead_sets.values()):
            raise ExtractionError(f"final {variant} status sidecar does not cover exactly 12 leads per record")
    if status_counts["lead_rows"] != len(expected_keys) * len(LEADS):
        raise ExtractionError(f"final {variant} status row count is inconsistent")
    return {
        "records": counts["records"], "status_lead_rows": status_counts["lead_rows"],
        "records_by_dataset": dict(sorted(datasets.items())), "records_by_split": dict(sorted(splits.items())),
        "r_peak_status_counts": dict(sorted((k[2:], v) for k, v in status_counts.items() if k.startswith("r:"))),
        "qrs_status_counts": dict(sorted((k[4:], v) for k, v in status_counts.items() if k.startswith("qrs:"))),
        "records_with_all_features_missing": failures["record_with_all_features_missing"],
    }


def _write_summary(summary_path: Path, summaries: dict[str, dict[str, Any]]) -> None:
    # if summary_path.exists():
    #     raise ExtractionError(f"refusing to overwrite existing report: {summary_path}")
    fields = ["condition", "records", "status_lead_rows", "records_by_dataset_json", "records_by_split_json", "r_peak_status_counts_json", "qrs_status_counts_json", "records_with_all_features_missing"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for variant in VARIANTS:
            row = summaries[variant]
            writer.writerow({
                "condition": variant,
                "records": row["records"],
                "status_lead_rows": row["status_lead_rows"],
                "records_by_dataset_json": json.dumps(row["records_by_dataset"], sort_keys=True),
                "records_by_split_json": json.dumps(row["records_by_split"], sort_keys=True),
                "r_peak_status_counts_json": json.dumps(row["r_peak_status_counts"], sort_keys=True),
                "qrs_status_counts_json": json.dumps(row["qrs_status_counts"], sort_keys=True),
                "records_with_all_features_missing": row["records_with_all_features_missing"],
            })


def _write_report(report_path: Path, summaries: dict[str, dict[str, Any]], run_meta: dict[str, Any]) -> None:
    if report_path.exists():
        raise ExtractionError(f"refusing to overwrite existing report: {report_path}")
    lines = [
        "# Full Filtered Feature Extraction — M4 Extension", "",
        f"Run status: **{run_meta['status']}**.", "",
        "This run processes only records in the existing M4 patient-level manifest. It does not re-extract RAW, change M4 labels/splits, fit models, impute features, run SFS, tune hyperparameters, or evaluate test data.", "",
        f"Manifest: {run_meta['manifest_path']} ({run_meta['record_count']:,} records).",
        f"Filter config SHA-256: {run_meta['filter_config_sha256']}.",
        f"M4 feature schema SHA-256: {run_meta['feature_schema_sha256']} (168 numeric feature columns).",
        f"Batch size: {run_meta['batch_size']}; workers: {run_meta['workers']}; resumed batches: {run_meta.get('resumed_batches', 0)}.",
        "",
        "## Coverage and validation", "",
        "| Condition | Records | Status lead rows | By dataset | By split | R-peak statuses | QRS statuses | All features missing |",
        "|---|---:|---:|---|---|---|---|---:|",
    ]
    for variant in VARIANTS:
        item = summaries[variant]
        lines.append(
            f"| {variant} | {item['records']:,} | {item['status_lead_rows']:,} | "
            f"{json.dumps(item['records_by_dataset'], sort_keys=True)} | {json.dumps(item['records_by_split'], sort_keys=True)} | "
            f"{json.dumps(item['r_peak_status_counts'], sort_keys=True)} | {json.dumps(item['qrs_status_counts'], sort_keys=True)} | "
            f"{item['records_with_all_features_missing']:,} |"
        )
    lines += [
        "",
        "Each matrix preserves the existing M4 columns, including all 168 schema features and the existing label columns. Per-lead detector status and variable-length RR/QRS lists are kept in the corresponding status sidecar. Extraction status is recorded per record and filter condition; failures retain a matrix row with blank features instead of disappearing.",
        "",
        "Patient IDs and train/validation/test values are copied from the M4 manifest. Labels are copied unchanged from the RAW M4 matrix; UNKNOWN remains -1. Every output row carries the exact filter config hash. Outputs are in the new versioned directory and do not overwrite M4 or pilot files.",
        "",
        "The filter values remain the pilot candidate configuration. This extraction records signal features for those candidates; it does not establish clinical preservation or that any filter improves classification.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_extraction(
    *,
    config_path: Path = DEFAULT_CONFIG,
    manifest_path: Path = DEFAULT_MANIFEST,
    matrix_root: Path = DEFAULT_MATRIX_ROOT,
    schema_path: Path = DEFAULT_SCHEMA,
    output_root: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    summary_path: Path = DEFAULT_SUMMARY,
    batch_size: int = 128,
    workers: int = 8,
    resume: bool = False,
    pilot_smoke: bool = False,
) -> dict[str, Any]:
    if batch_size < 1 or workers < 1:
        raise ValueError("batch_size and workers must be positive")
    matrix_path = matrix_root / "m4_raw_features.csv.gz"
    status_path = matrix_root / "m4_raw_feature_status.csv.gz"
    for path in (config_path, manifest_path, matrix_path, status_path, schema_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    config = load_filter_config(config_path)
    config_hash = _sha256(config_path)
    pilot_keys = None
    if pilot_smoke:
        pilot_keys = {(str(row["dataset"]).upper(), str(row["record_id"])) for row in config["pilot"]["records"]}
    _manifest_rows, manifest_index = _manifest_index(manifest_path, pilot_keys)
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as stream:
        raw_reader = csv.DictReader(stream)
        matrix_fields = list(raw_reader.fieldnames or [])
    with gzip.open(status_path, "rt", encoding="utf-8", newline="") as stream:
        status_reader = csv.DictReader(stream)
        status_fields = list(status_reader.fieldnames or [])
    if "filter_config_sha256" not in status_fields:
        status_fields.append("filter_config_sha256")
    feature_columns = _validate_schema(schema_path, matrix_fields)
    if len(feature_columns) != len(FEATURES) * len(LEADS):
        raise ExtractionError("feature schema is not the expected 14 features × 12 leads")
    expected_status = {"filter_variant", "dataset", "record_id", "patient_id", "split", "lead", "lead_valid", "lead_reason", "r_peak_status", "r_peak_reason", "qrs_status", "qrs_reason", "rr_intervals_ms", "qrs_durations_ms"}
    if not expected_status.issubset(status_fields):
        raise ExtractionError(f"RAW status sidecar is missing required columns: {sorted(expected_status - set(status_fields))}")

    output_root = output_root.resolve()
    report_path = report_path.resolve()
    summary_path = summary_path.resolve()
    if output_root.exists() and not resume:
        raise FileExistsError(f"output root exists; choose a new version or pass --resume: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    work_root = output_root / "work"
    work_root.mkdir(exist_ok=True)
    manifest_hash = _sha256(manifest_path)
    matrix_hash = _sha256(matrix_path)
    raw_status_hash = _sha256(status_path)
    schema_hash = _sha256(schema_path)
    script_hash = _sha256(Path(__file__))
    record_count = len(manifest_index)
    run_key_value = {
        "manifest_sha256": manifest_hash, "raw_matrix_sha256": matrix_hash,
        "raw_status_sha256": raw_status_hash, "filter_config_sha256": config_hash,
        "feature_schema_sha256": schema_hash, "runner_sha256": script_hash,
        "record_count": record_count, "batch_size": batch_size,
        "pilot_smoke": pilot_smoke, "output_schema_columns": matrix_fields,
    }
    run_key = _json_hash(run_key_value)
    run_meta_path = output_root / "run_metadata.json"
    if run_meta_path.exists():
        if not resume:
            raise FileExistsError(f"run metadata already exists; pass --resume to continue: {run_meta_path}")
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        if run_meta.get("run_key") != run_key:
            raise ExtractionError("cannot resume: manifest, RAW inputs, schema, config, runner, batch size, or run mode changed")
        if run_meta.get("status") == "complete":
            final_paths = [output_root / "matrices" / f"m4_{v.lower()}_features.csv.gz" for v in VARIANTS]
            if all(path.is_file() and _sha256(path) == run_meta.get("final_matrix_hashes", {}).get(path.name) for path in final_paths):
                return run_meta
            raise ExtractionError("run metadata says complete but final output hash check failed")
    else:
        if resume and any(output_root.iterdir()):
            raise ExtractionError(f"cannot resume output root without matching run_metadata.json: {output_root}")
        run_meta = {
            **run_key_value, "run_key": run_key, "status": "in_progress",
            "manifest_path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
            "config_path": config_path.relative_to(PROJECT_ROOT).as_posix(),
            "matrix_input_path": matrix_path.relative_to(PROJECT_ROOT).as_posix(),
            "matrix_root": output_root.relative_to(PROJECT_ROOT).as_posix(),
            "record_count": record_count, "workers": workers, "batch_size": batch_size,
            "started_utc": datetime.now(timezone.utc).isoformat(), "resumed_batches": 0,
        }
        _write_json_atomic(run_meta_path, run_meta)

    # if report_path.exists() or summary_path.exists():
    #     raise FileExistsError(f"refusing to overwrite report(s): {report_path}, {summary_path}")

    output_matrices = output_root / "matrices"
    output_statuses = output_root / "statuses"
    output_matrices.mkdir(exist_ok=True)
    output_statuses.mkdir(exist_ok=True)
    batch_root = work_root / "batches"
    batch_root.mkdir(exist_ok=True)
    expected_keys = sorted(manifest_index, key=lambda key: ({"SHAOXING": 0, "LEIPZIG": 1, "PTB_XL": 2}.get(key[0], 99), key[1]))
    reference = _reference_index(matrix_path, manifest_index, feature_columns)

    batch_dirs: list[Path] = []
    resumed_batches = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        source_iter = iter(_source_record_stream(matrix_path, status_path, manifest_index, feature_columns))
        for batch_index, start in enumerate(range(0, record_count, batch_size)):
            batch_records = []
            for expected_index in range(start, min(start + batch_size, record_count)):
                try:
                    record = next(source_iter)
                except StopIteration as error:
                    raise ExtractionError(f"source record stream ended at {expected_index}; expected {record_count}") from error
                if record["key"] != expected_keys[expected_index]:
                    raise ExtractionError(f"source record order mismatch at {expected_index}: {record['key']} != {expected_keys[expected_index]}")
                batch_records.append(record)
            batch_dir = batch_root / f"batch_{batch_index:05d}"
            signature = _batch_signature(batch_records)
            if batch_dir.exists() and resume and _validate_finished_batch(batch_dir, batch_records, signature):
                resumed_batches += 1
                batch_dirs.append(batch_dir)
                continue
            if batch_dir.exists():
                raise ExtractionError(f"existing batch is incomplete or corrupt; inspect/remove only after review: {batch_dir}")
            batch_result = list(executor.map(lambda rec: _process_record(rec, config, config_hash, feature_columns), batch_records))
            batch_dirs.append(_write_batch(batch_root, batch_index, batch_records, batch_result, matrix_fields, status_fields, config_hash))
            run_meta["completed_batches"] = batch_index + 1
            run_meta["completed_records"] = min(start + len(batch_records), record_count)
            run_meta["status"] = "in_progress"
            run_meta["updated_utc"] = datetime.now(timezone.utc).isoformat()
            run_meta["resumed_batches"] = resumed_batches
            _write_json_atomic(run_meta_path, run_meta)
            if (batch_index + 1) % max(1, (1000 // batch_size)) == 0 or start + len(batch_records) == record_count:
                print(f"completed {start + len(batch_records):,}/{record_count:,} records; batches resumed={resumed_batches}", flush=True)
        try:
            next(source_iter)
        except StopIteration:
            pass
        else:
            raise ExtractionError("source record stream contains records beyond the approved M4 manifest selection")

    summaries = {}
    for variant in VARIANTS:
        matrix_out = output_matrices / f"m4_{variant.lower()}_features.csv.gz"
        status_out = output_statuses / f"m4_{variant.lower()}_feature_status.csv.gz"
        matrix_rows = _merge_shards(batch_dirs, f"{variant.lower()}_features.csv.gz", matrix_out, matrix_fields)
        status_rows = _merge_shards(batch_dirs, f"{variant.lower()}_feature_status.csv.gz", status_out, status_fields)
        if matrix_rows != record_count or status_rows != record_count * len(LEADS):
            raise ExtractionError(f"merged {variant} rows mismatch: matrix={matrix_rows}, status={status_rows}")
        summaries[variant] = _verify_final(matrix_out, status_out, variant, matrix_fields, status_fields, expected_keys, reference, feature_columns, config_hash)

    extraction_manifest_path = output_root / "extraction_status.csv.gz"
    extraction_fields = ["condition", "dataset", "record_id", "patient_id", "split", "status", "reason", "filter_config_sha256", "source_header_path"]
    extraction_rows = _merge_shards(batch_dirs, "extraction_status.csv.gz", extraction_manifest_path, extraction_fields)
    if extraction_rows != record_count * len(VARIANTS):
        raise ExtractionError(f"extraction status rows mismatch: {extraction_rows}")
    _write_summary(summary_path, summaries)
    run_meta.update({
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started, "resumed_batches": resumed_batches,
        "completed_records": record_count, "completed_batches": len(batch_dirs),
        "final_matrix_hashes": {f"m4_{v.lower()}_features.csv.gz": _sha256(output_matrices / f"m4_{v.lower()}_features.csv.gz") for v in VARIANTS},
        "final_status_hashes": {f"m4_{v.lower()}_feature_status.csv.gz": _sha256(output_statuses / f"m4_{v.lower()}_feature_status.csv.gz") for v in VARIANTS},
        "extraction_status_hash": _sha256(extraction_manifest_path),
        "summary_path": summary_path.relative_to(PROJECT_ROOT).as_posix(),
        "report_path": report_path.relative_to(PROJECT_ROOT).as_posix(),
        "outputs": summaries,
    })
    _write_report(report_path, summaries, run_meta)
    _write_json_atomic(run_meta_path, run_meta)
    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot-smoke", action="store_true", help="run only the three already approved pilot records")
    args = parser.parse_args()
    result = run_extraction(
        config_path=args.config, manifest_path=args.manifest,
        matrix_root=args.matrix_root, schema_path=args.schema,
        output_root=args.output_root, report_path=args.report,
        summary_path=args.summary, batch_size=args.batch_size,
        workers=8, resume=args.resume, pilot_smoke=args.pilot_smoke,
    )
    print(json.dumps({key: result.get(key) for key in ("status", "record_count", "batch_size", "workers", "elapsed_seconds", "outputs", "resumed_batches")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

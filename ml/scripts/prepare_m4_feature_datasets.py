"""Audit existing ECG feature outputs and prepare condition-specific ML matrices.

This stage is data preparation only. It never reads or modifies ECG signals and
never writes back to the source feature-extraction outputs.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import groupby, zip_longest
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "paper_support/generated_feature_extraction_all_leads"
FILTERED_ROOT = ROOT / "paper_support/generated_feature_variants_pilot_validated"
M4_MANIFEST = ROOT / "datasets/splits/m4_baseline_raw_patient_split.jsonl"
M5_MANIFEST = ROOT / "datasets/splits/m5_raw_training_windows.jsonl.gz"
SPLIT_OUTPUT = ROOT / "datasets/splits/m4_feature_dataset_patient_split.jsonl"
MATRIX_ROOT = ROOT / "datasets/feature_matrices"
REPORT_ROOT = ROOT / "reports"

VARIANT_DIRS = {
    "RAW": RAW_ROOT,
    "F0": FILTERED_ROOT / "f0",
    "F1": FILTERED_ROOT / "f1",
    "F2": FILTERED_ROOT / "f2",
}
STAT_FEATURES = (
    "mean_amplitude_mv", "standard_deviation_mv", "minimum_amplitude_mv",
    "maximum_amplitude_mv", "peak_to_peak_amplitude_mv", "rms_amplitude_mv",
)
RPEAK_FEATURES = (
    "candidate_count", "r_peak_count", "heart_rate_bpm_from_median_rr",
    "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms",
)
QRS_FEATURES = ("qrs_valid_beat_count", "median_qrs_duration_ms")
MODEL_FEATURES = STAT_FEATURES + RPEAK_FEATURES + QRS_FEATURES
HEADS = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")
CLASS_NAMES = {
    "rhythm": ("NSR", "SINUS_TACHYCARDIA", "SINUS_BRADYCARDIA", "SVT", "VT", "VFIB", "AFIB"),
    "pvc": ("Absent", "Present"), "pac": ("Absent", "Present"),
    "bbb": ("None", "RBBB", "LBBB"),
    "av_block": ("None", "First-degree", "Mobitz-I", "Mobitz-II", "Complete"),
    "st_elevation": ("Absent", "Present"),
}
UNKNOWN = -1
_MISSING = object()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_owner_labels() -> dict[tuple[str, str], dict[str, int]]:
    """Prefer the owner-approved M5 label rules while retaining unknowns."""

    labels: dict[tuple[str, str], dict[str, int]] = {}
    if not M5_MANIFEST.exists():
        return labels
    with gzip.open(M5_MANIFEST, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["dataset"]).upper(), str(row["record_id"]))
            if row.get("dataset") == "LEIPZIG" and "__vt_" in str(row.get("segment_id", "")):
                continue
            labels[key] = {head: int(row["labels"].get(head, UNKNOWN)) for head in HEADS}
    return labels


def _read_owner_label_conflicts() -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    if not M5_MANIFEST.exists():
        return counts
    with gzip.open(M5_MANIFEST, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            for head in row.get("label_conflicts", ()):
                counts[(str(row["dataset"]).upper(), str(head))] += 1
    return counts


def _group_rows(path: Path, keys: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], list[dict[str, str]]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for key, group in groupby(csv.DictReader(stream), key=lambda row: tuple(row[field] for field in keys)):
            yield key, list(group)


def _parse_number(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _feature_value(row: dict[str, Any], feature: str, status: str) -> float | None:
    """Return a measurement only when its detection/lead state validates it."""

    lead_is_valid = str(row.get("lead_valid", "true")).strip().lower() == "true"
    if feature in STAT_FEATURES:
        return _parse_number(row.get(feature)) if lead_is_valid else None
    if feature in RPEAK_FEATURES:
        return _parse_number(row.get(feature)) if lead_is_valid and status.strip().lower() == "success" else None
    if feature in QRS_FEATURES:
        return _parse_number(row.get(feature)) if lead_is_valid and status.strip().lower() == "success" else None
    raise ValueError(f"feature is not part of the fixed numeric matrix: {feature}")


def _collect_variant_rows(variant: str, directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    amplitude_path = directory / "features_per_lead.csv.gz"
    waveform_path = directory / "waveform_features.csv.gz"
    if not amplitude_path.exists() or not waveform_path.exists():
        raise FileNotFoundError(f"missing amplitude or waveform feature CSV for {variant}: {directory}")
    amplitude_groups = _group_rows(amplitude_path, ("dataset", "record_id"))
    waveform_groups = _group_rows(waveform_path, ("dataset", "record_id"))
    matrices: list[dict[str, Any]] = []
    counts = Counter()
    status_counts: dict[str, Counter[str]] = {"r_peak_detection_status": Counter(), "qrs_detection_status": Counter()}
    invalid_status_metrics = Counter()
    missing_feature_counts = Counter()
    record_ids: set[tuple[str, str]] = set()
    schema_features: set[str] = set()
    filter_metadata = {}
    metadata_path = directory / "feature_extraction_metadata.json"
    if metadata_path.exists():
        filter_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for amp_item, wave_item in zip_longest(amplitude_groups, waveform_groups, fillvalue=_MISSING):
        if amp_item is _MISSING or wave_item is _MISSING:
            raise ValueError(f"amplitude/waveform record coverage differs for {variant}")
        amp_key, amp_rows = amp_item
        wave_key, wave_rows = wave_item
        if amp_key != wave_key:
            raise ValueError(f"amplitude/waveform record order differs for {variant}: {amp_key} != {wave_key}")
        dataset, record_id = amp_key
        record_key = (dataset, record_id)
        if record_key in record_ids:
            raise ValueError(f"duplicate record group in {variant}: {record_key}")
        record_ids.add(record_key)
        amp_by_lead = {row["lead"]: row for row in amp_rows}
        wave_by_lead = {row["lead"]: row for row in wave_rows}
        if len(amp_by_lead) != len(amp_rows) or len(wave_by_lead) != len(wave_rows):
            raise ValueError(f"duplicate lead rows for {variant} {dataset}/{record_id}")
        if set(amp_by_lead) != set(wave_by_lead):
            raise ValueError(f"lead coverage differs in {variant} {dataset}/{record_id}")
        if len(amp_by_lead) != 12:
            raise ValueError(f"expected 12 lead rows, got {len(amp_by_lead)} in {variant} {dataset}/{record_id}")

        first = amp_rows[0]
        metadata_first = wave_rows[0]
        row: dict[str, Any] = {
            "filter_variant": variant,
            "dataset": dataset.upper(), "record_id": record_id,
            "patient_id": first.get("patient_id", metadata_first.get("patient_id", "")),
            "patient_id_source": first.get("patient_id_source", metadata_first.get("patient_id_source", "")),
            "split": first.get("split", metadata_first.get("split", "")),
            "record_valid": first.get("record_valid", metadata_first.get("record_valid", "")),
            "sampling_rate_hz": first.get("sampling_rate_hz", metadata_first.get("sampling_rate_hz", "")),
            "window_duration_seconds": first.get("window_duration_seconds", metadata_first.get("window_duration_seconds", "")),
            "sample_count": first.get("sample_count", ""),
            "units": first.get("units", ""),
            "filter_config_sha256": first.get("filter_config_sha256", metadata_first.get("filter_config_sha256", "")),
        }
        expected_leads = {"I", "II", "III", "aVR", "aVL", "aVF", *(f"V{i}" for i in range(1, 7))}
        if set(amp_by_lead) != expected_leads:
            raise ValueError(f"noncanonical lead set in {variant} {dataset}/{record_id}: {sorted(amp_by_lead)}")
        for lead in ("I", "II", "III", "aVR", "aVL", "aVF", *(f"V{i}" for i in range(1, 7))):
            amp = amp_by_lead[lead]
            wave = wave_by_lead[lead]
            if amp.get("record_valid") != wave.get("record_valid") or amp.get("lead_valid") != wave.get("lead_valid"):
                raise ValueError(f"record/lead validity mismatch for {variant} {dataset}/{record_id}/{lead}")
            for status_field in status_counts:
                status_counts[status_field][wave.get(status_field, "").strip() or "missing_status"] += 1
            row[f"{lead}__lead_valid"] = amp.get("lead_valid", "")
            row[f"{lead}__lead_reason"] = amp.get("lead_reason", "")
            for feature in STAT_FEATURES:
                value = _feature_value(amp, feature, "")
                row[f"{lead}__{feature}"] = value
                schema_features.add(f"{lead}__{feature}")
                if value is None:
                    missing_feature_counts[f"{lead}__{feature}"] += 1
            r_status = wave.get("r_peak_detection_status", "").strip().lower()
            for feature in RPEAK_FEATURES:
                value = _feature_value(wave, feature, r_status)
                if r_status != "success" and _parse_number(wave.get(feature)) is not None:
                    invalid_status_metrics["r_peak_metrics_with_non_success_status"] += 1
                row[f"{lead}__{feature}"] = value
                schema_features.add(f"{lead}__{feature}")
                if value is None:
                    missing_feature_counts[f"{lead}__{feature}"] += 1
            qrs_status = wave.get("qrs_detection_status", "").strip().lower()
            for feature in QRS_FEATURES:
                value = _feature_value(wave, feature, qrs_status)
                if qrs_status != "success" and _parse_number(wave.get(feature)) is not None:
                    invalid_status_metrics["qrs_metrics_with_non_success_status"] += 1
                row[f"{lead}__{feature}"] = value
                schema_features.add(f"{lead}__{feature}")
                if value is None:
                    missing_feature_counts[f"{lead}__{feature}"] += 1
            row[f"{lead}__r_peak_status"] = wave.get("r_peak_detection_status", "")
            row[f"{lead}__r_peak_reason"] = wave.get("r_peak_detection_reason", "")
            row[f"{lead}__qrs_status"] = wave.get("qrs_detection_status", "")
            row[f"{lead}__qrs_reason"] = wave.get("qrs_detection_reason", "")
            row[f"{lead}__rr_intervals_ms"] = wave.get("rr_intervals_ms", "")
            row[f"{lead}__qrs_durations_ms"] = wave.get("qrs_durations_ms", "")
            if variant != "RAW":
                if amp.get("filter_variant", "").upper() != variant or wave.get("filter_variant", "").upper() != variant:
                    raise ValueError(f"wrong filter_variant metadata in {variant} row {dataset}/{record_id}/{lead}")
        if variant != "RAW" and (not row["patient_id"] or not row["split"]):
            raise ValueError(f"patient_id/split missing for {variant} {dataset}/{record_id}")
        if variant != "RAW" and not row["filter_config_sha256"]:
            raise ValueError(f"filter configuration hash missing in {variant} {dataset}/{record_id}")
        if variant == "RAW" and row["filter_config_sha256"]:
            raise ValueError(f"RAW row unexpectedly declares a filter configuration: {dataset}/{record_id}")
        counts["records"] += 1
        counts[f"records:{dataset.upper()}"] += 1
        counts[f"valid_records:{row['record_valid']}"] += 1
        matrices.append(row)

    summary = {
        "records": counts["records"],
        "records_by_dataset": {key.split(":", 1)[1]: value for key, value in counts.items() if key.startswith("records:")},
        "record_valid_counts": {key.split(":", 1)[1]: value for key, value in counts.items() if key.startswith("valid_records:")},
        "lead_rows": len(matrices) * 12,
        "feature_columns": len(schema_features),
        "missing_feature_cells": sum(missing_feature_counts.values()),
        "missing_feature_cells_by_feature": dict(missing_feature_counts),
        "detection_status_counts": {name: dict(counter) for name, counter in status_counts.items()},
        "invalid_status_metrics": dict(invalid_status_metrics),
        "filter_metadata": filter_metadata,
        "feature_columns_sorted": sorted(schema_features),
    }
    return matrices, summary


def _load_split_rows() -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    rows = _read_jsonl(M4_MANIFEST)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    patient_split: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row["dataset"].upper(), str(row["record_id"]))
        if key in lookup:
            raise ValueError(f"duplicate record in M4 split: {key}")
        patient_key = (key[0], str(row["patient_id"]))
        prior = patient_split.setdefault(patient_key, row["split"])
        if prior != row["split"]:
            raise ValueError(f"patient leakage in existing M4 manifest: {patient_key}")
        lookup[key] = row
    return rows, lookup


def _prepare_rows() -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    split_rows, split_lookup = _load_split_rows()
    owner_labels = _read_owner_labels()
    matrices_by_variant: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    schema_columns: set[str] = set()
    for variant, directory in VARIANT_DIRS.items():
        rows, summary = _collect_variant_rows(variant, directory)
        for row in rows:
            key = (row["dataset"], row["record_id"])
            split_row = split_lookup.get(key)
            if split_row is None:
                row["split_manifest_match"] = False
                labels = {head: UNKNOWN for head in HEADS}
                row["patient_id"] = row.get("patient_id") or ""
                row["split"] = row.get("split") or ""
            else:
                row["split_manifest_match"] = True
                for field in ("patient_id", "patient_id_source", "split"):
                    feature_value = str(row.get(field, ""))
                    manifest_value = str(split_row.get(field, ""))
                    if feature_value and manifest_value and feature_value != manifest_value:
                        raise ValueError(f"feature metadata mismatch for {key}: {field} {feature_value!r} != {manifest_value!r}")
                    row[field] = manifest_value or feature_value
                labels = owner_labels.get(key, {head: int(split_row.get("labels", {}).get(head, UNKNOWN)) for head in HEADS})
            row.update({f"label_{head}": int(labels[head]) for head in HEADS})
            row["label_source_codes"] = str(split_row.get("source_label_codes", "")) if split_row else ""
            if not row.get("split_manifest_match") and variant != "RAW":
                raise ValueError(f"filtered pilot row is missing from reusable split: {row['dataset']}/{row['record_id']}")
            schema_columns.update(key for key in row if "__" in key and key.split("__", 1)[-1] in MODEL_FEATURES)
        matrices_by_variant[variant] = rows
        summaries[variant] = summary
    expected_feature_schema = None
    for variant, summary in summaries.items():
        current = set(summary["feature_columns_sorted"])
        if expected_feature_schema is None:
            expected_feature_schema = current
        elif current != expected_feature_schema:
            raise ValueError(f"numeric feature schema differs for {variant}")
    return matrices_by_variant, summaries, split_rows, {"schema_features": sorted(expected_feature_schema or ()), "owner_labels": owner_labels}


def _archive_legacy_reports() -> None:
    """Preserve superseded M4 deep-learning reports before reusing their names."""

    archive = REPORT_ROOT / "archive/m4_resnet_baseline_20261103"
    legacy_names = ("m4_audit.md", "m4_label_mapping.md", "m4_model_summary.md", "m4_split_summary.md")
    present = [REPORT_ROOT / name for name in legacy_names if (REPORT_ROOT / name).exists()]
    if not present:
        return
    if archive.exists():
        raise FileExistsError(f"legacy M4 report archive already exists: {archive}")
    archive.mkdir(parents=True)
    for source in present:
        source.replace(archive / source.name)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str], *, compressed: bool = False) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite M4 feature-preparation output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if compressed else open
    mode = "xt"
    with opener(path, mode, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key, "") for key in fields})


def run() -> dict[str, Any]:
    _archive_legacy_reports()
    output_paths = [
        SPLIT_OUTPUT,
        *(path for name in VARIANT_DIRS for path in (MATRIX_ROOT / f"m4_{name.lower()}_features.csv.gz", MATRIX_ROOT / f"m4_{name.lower()}_feature_status.csv.gz")),
        REPORT_ROOT / "m4_feature_dataset_audit.md",
        REPORT_ROOT / "m4_feature_schema.csv",
        REPORT_ROOT / "m4_missing_features.csv",
        REPORT_ROOT / "m4_label_mapping.md",
        REPORT_ROOT / "m4_split_summary.md",
    ]
    for output in output_paths:
        if output.exists():
            raise FileExistsError(f"refusing to overwrite M4 feature-preparation output: {output}")
    matrices, summaries, split_rows, preparation_meta = _prepare_rows()
    split_patients = {split: set() for split in ("train", "validation", "test")}
    split_records = Counter()
    split_dataset_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in split_rows:
        split = row["split"]
        split_records[split] += 1
        split_patients[split].add((row["dataset"].upper(), str(row["patient_id"])))
        split_dataset_counts[split][row["dataset"].upper()] += 1
    with SPLIT_OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        for source in split_rows:
            row = {key: source.get(key) for key in (
                "dataset", "record_id", "patient_id", "patient_id_source", "split",
                "source_header_path", "source_record_id",
            )}
            row["dataset"] = str(source["dataset"]).upper()
            row["split_source"] = M4_MANIFEST.relative_to(ROOT).as_posix()
            row["split_method"] = "reused_existing_m4_patient_assignments"
            row["split_seed"] = 42
            row["split_ratios"] = {"train": 0.70, "validation": 0.15, "test": 0.15}
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    matrix_summaries = {}
    feature_columns = summaries["RAW"]["feature_columns_sorted"]
    leads = ("I", "II", "III", "aVR", "aVL", "aVF", *(f"V{i}" for i in range(1, 7)))
    metadata_fields = ["filter_variant", "dataset", "record_id", "patient_id", "patient_id_source", "split", "split_manifest_match", "record_valid", "sampling_rate_hz", "window_duration_seconds", "sample_count", "units", "filter_config_sha256"]
    label_columns = [f"label_{head}" for head in HEADS]
    matrix_fields = metadata_fields + feature_columns + label_columns
    for variant, rows in matrices.items():
        output_path = MATRIX_ROOT / f"m4_{variant.lower()}_features.csv.gz"
        _write_csv(output_path, rows, matrix_fields, compressed=True)
        status_path = MATRIX_ROOT / f"m4_{variant.lower()}_feature_status.csv.gz"
        status_rows = []
        for row in rows:
            for lead in leads:
                status_rows.append({
                    "filter_variant": variant, "dataset": row["dataset"], "record_id": row["record_id"],
                    "patient_id": row["patient_id"], "split": row["split"], "lead": lead,
                    "lead_valid": row.get(f"{lead}__lead_valid", ""), "lead_reason": row.get(f"{lead}__lead_reason", ""),
                    "r_peak_status": row.get(f"{lead}__r_peak_status", ""), "r_peak_reason": row.get(f"{lead}__r_peak_reason", ""),
                    "qrs_status": row.get(f"{lead}__qrs_status", ""), "qrs_reason": row.get(f"{lead}__qrs_reason", ""),
                    "rr_intervals_ms": row.get(f"{lead}__rr_intervals_ms", ""), "qrs_durations_ms": row.get(f"{lead}__qrs_durations_ms", ""),
                })
        _write_csv(status_path, status_rows, ["filter_variant", "dataset", "record_id", "patient_id", "split", "lead", "lead_valid", "lead_reason", "r_peak_status", "r_peak_reason", "qrs_status", "qrs_reason", "rr_intervals_ms", "qrs_durations_ms"], compressed=True)
        patients = {(row["dataset"], row["patient_id"]) for row in rows if row["patient_id"]}
        matrix_summaries[variant] = {
            "records": len(rows),
            "patients": len(patients),
            "records_by_dataset": dict(Counter(row["dataset"] for row in rows)),
            "valid_records": sum(str(row["record_valid"]).lower() == "true" for row in rows),
            "records_not_in_split": sum(not row.get("split_manifest_match") for row in rows),
            "records_by_split": dict(Counter(row["split"] or "unassigned" for row in rows)),
            "patients_by_split": {
                split: len({(row["dataset"], row["patient_id"]) for row in rows if row["split"] == split and row["patient_id"]})
                for split in ("train", "validation", "test")
            },
            "feature_columns": len(feature_columns),
            "output": output_path.relative_to(ROOT).as_posix(),
            "status_output": status_path.relative_to(ROOT).as_posix(),
        }

    schema_rows = []
    for lead in leads:
        for feature in MODEL_FEATURES:
            group = "statistical_amplitude" if feature in STAT_FEATURES else ("r_peak_rr" if feature in RPEAK_FEATURES else "qrs")
            valid_when = "lead_valid=true"
            if feature in RPEAK_FEATURES:
                valid_when = "lead_valid=true and r_peak_detection_status=success"
            elif feature in QRS_FEATURES:
                valid_when = "lead_valid=true and qrs_detection_status=success"
            schema_rows.append({"feature_column": f"{lead}__{feature}", "feature_name": feature, "lead": lead,
                                "feature_group": group, "dtype": "float64_nullable", "unit": "mV" if feature in STAT_FEATURES else ("bpm" if feature == "heart_rate_bpm_from_median_rr" else ("ms" if feature in {"mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms", "median_qrs_duration_ms"} else "count")),
                                "missing_policy": "blank/null; never replace with zero", "validity_condition": valid_when,
                                "included_in_matrix": True})
    schema_path = REPORT_ROOT / "m4_feature_schema.csv"
    _write_csv(schema_path, schema_rows, ["feature_column", "feature_name", "lead", "feature_group", "dtype", "unit", "missing_policy", "validity_condition", "included_in_matrix"])

    missing_rows = []
    for variant, summary in summaries.items():
        for feature, count in summary["missing_feature_cells_by_feature"].items():
            missing_rows.append({"filter_variant": variant, "scope": "all_records", "dataset": "", "record_id": "", "lead": feature.split("__", 1)[0], "feature": feature.split("__", 1)[1], "missing_count": count, "total_records": summary["records"], "missing_fraction": count / summary["records"] if summary["records"] else "", "reason": "invalid signal or failed/not-run detector; see feature matrix status columns"})
        if variant != "RAW":
            for row in matrices[variant]:
                for lead in leads:
                    for feature in MODEL_FEATURES:
                        if row.get(f"{lead}__{feature}") is None:
                            missing_rows.append({"filter_variant": variant, "scope": "record_lead", "dataset": row["dataset"], "record_id": row["record_id"], "lead": lead, "feature": feature, "missing_count": 1, "total_records": 1, "missing_fraction": 1.0, "reason": row.get(f"{lead}__r_peak_reason", "") if feature in RPEAK_FEATURES else (row.get(f"{lead}__qrs_reason", "") if feature in QRS_FEATURES else row.get(f"{lead}__lead_reason", ""))})
    missing_path = REPORT_ROOT / "m4_missing_features.csv"
    _write_csv(missing_path, missing_rows, ["filter_variant", "scope", "dataset", "record_id", "lead", "feature", "missing_count", "total_records", "missing_fraction", "reason"])

    label_distribution = {split: {head: Counter() for head in HEADS} for split in ("train", "validation", "test")}
    label_dataset_distribution: dict[str, dict[str, dict[str, Counter[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    owner_labels = preparation_meta["owner_labels"]
    for source in split_rows:
        split = source["split"]
        key = (str(source["dataset"]).upper(), str(source["record_id"]))
        labels = owner_labels.get(key, {head: int(source.get("labels", {}).get(head, UNKNOWN)) for head in HEADS})
        for head in HEADS:
            value = int(labels[head])
            label_distribution[split][head][value] += 1
            label_dataset_distribution[split][str(source["dataset"]).upper()][head][value] += 1
    risk_flags = []
    for variant, summary in summaries.items():
        if summary["records"] < 100:
            risk_flags.append(f"{variant} matrix covers only {summary['records']} record(s); it is a pilot and cannot support training/evaluation.")
        for status_field, status_counts in summary["detection_status_counts"].items():
            total = sum(status_counts.values())
            fail = sum(value for status, value in status_counts.items() if status.lower() not in {"success", ""})
            if total and fail / total > 0.1:
                risk_flags.append(f"{variant} {status_field} non-success rate is {fail}/{total} ({fail/total:.1%}).")
    lines = ["# M4 Feature Dataset Audit", "", "## Scope and source integrity", "",
             "M4 now means feature dataset preparation and patient-level split. This report audits existing feature files only. The source files under `paper_support/generated_feature_extraction_all_leads/` and `paper_support/generated_feature_variants_pilot_validated/` were opened read-only; no feature extraction was rerun and no source output was changed.", "",
             "Numeric matrices are separate by representation: RAW, F0, F1, and F2. Each matrix row is one record with each lead's feature columns. The same record is never assembled from mixed filter conditions.", "",
             "## Record coverage", "", "| Condition | Records | Records by dataset | Valid records | Patients | Matrix split coverage | Numeric feature columns | Matrix |", "|---|---:|---|---:|---:|---|---:|---|"]
    for variant in VARIANT_DIRS:
        item = matrix_summaries[variant]
        datasets_text = ", ".join(f"{key}: {value:,}" for key, value in sorted(item["records_by_dataset"].items()))
        split_text = ", ".join(f"{key}: {value:,} records/{item['patients_by_split'].get(key, 0):,} patients" for key, value in sorted(item["records_by_split"].items()))
        lines.append(f"| {variant} | {item['records']:,} | {datasets_text} | {item['valid_records']:,} | {item['patients']:,} | {split_text} | {item['feature_columns']:,} | `{item['output']}` |")
    lines += ["", f"RAW all-lead extraction also contains {matrix_summaries['RAW']['records_not_in_split']:,} QC-rejected/unassigned records. They remain in the matrix for audit, with blank split/patient ID and UNKNOWN labels; they are not eligible for train/validation/test. F0/F1/F2 coverage is limited to the three preselected pilot records: Shaoxing `JS00001`, Leipzig `x001`, and PTB-XL `00001_hr`. RAW coverage comes from the pre-existing all-lead raw extraction. The filtered matrices are not population-representative and must not be used for model training or comparative evaluation.", "",
              "## Feature groups and missing values", "",
              f"Each condition uses {len(feature_columns)} numeric feature columns ({len(STAT_FEATURES)} amplitude statistics + {len(RPEAK_FEATURES)} R-peak/RR summary features + {len(QRS_FEATURES)} QRS summaries per lead across 12 leads). `rr_intervals_ms` and `qrs_durations_ms` are variable-length lists and are retained as audit-only columns, not fed directly as fixed-width ML columns.",
              "Mean, population standard deviation, min, max, peak-to-peak, and RMS are statistical amplitude features. Heart rate/RR summaries and QRS summaries are waveform-derived features. Detection status and reason are separate nonnumeric audit columns.",
              "Any R-peak/RR/heart-rate feature is blank unless R-peak status is `success`; QRS summary features are blank unless QRS status is `success`. Invalid leads have blank amplitude features. Missing values remain blank/null and are never changed to zero. Per-lead detection status, reasons, and variable-length RR/QRS lists are in separate `*_feature_status.csv.gz` sidecars, not in the numeric matrix. See `m4_missing_features.csv` for feature and record-lead counts.", ""]
    lines += ["## Detection status", "", "| Condition | R-peak statuses | QRS statuses | Source measurement fields nonblank despite non-success (excluded from matrix) |", "|---|---|---|---:|"]
    for variant, summary in summaries.items():
        rstatus = ", ".join(f"{k}: {v:,}" for k, v in sorted(summary["detection_status_counts"]["r_peak_detection_status"].items()))
        qstatus = ", ".join(f"{k}: {v:,}" for k, v in sorted(summary["detection_status_counts"]["qrs_detection_status"].items()))
        invalid = sum(summary["invalid_status_metrics"].values())
        lines.append(f"| {variant} | {rstatus} | {qstatus} | {invalid} |")
    lines += ["", "Variable-length RR intervals and QRS-duration lists preserve the original extraction record in status sidecars. The numeric ML matrix applies status gating and does not present failed detections as measurements. The nonblank source fields counted above include diagnostic counts as well as measurements; all are excluded under failed detection status.", "", "## Patient-level split", "",
              f"The new reusable split manifest `{SPLIT_OUTPUT.relative_to(ROOT).as_posix()}` copies the existing M4/M3 patient assignments unchanged ({len(split_rows):,} records). Cross-subset patient leakage within dataset: 0. Shaoxing `patient_id=record_id` remains a project-owner-directed proxy, so true patient independence cannot be confirmed if one individual has multiple records.", "",
              "| Split | Dataset-scoped patients | Records | Per-dataset records |", "|---|---:|---:|---|"]
    for split in ("train", "validation", "test"):
        ds = ", ".join(f"{k}: {v:,}" for k, v in sorted(split_dataset_counts[split].items()))
        lines.append(f"| {split} | {len(split_patients[split]):,} | {split_records[split]:,} | {ds} |")
    lines += ["", "## Label mapping and distributions", "", "Matrix label columns use owner-approved M5 mapping when present, otherwise the existing M4 labels. UNKNOWN is `-1`; it is never replaced by absent. Shaoxing VPB/APB non-appearance in a record with diagnosis codes maps to absent per explicit owner instruction. PTB-XL `NORM` supports absent for BBB/AV/ST unless a direct positive conflicts, in which case the target remains UNKNOWN. PTB PVC/PAC remain UNKNOWN; Shaoxing is their only source. Leipzig x001 stays UNKNOWN because feature pilot window labels are not inferred from episode annotations. VFib remains a defined Rhythm class but has zero support; no label is fabricated.", "",
              "| Split | Head | Class counts (known) | Unknown |", "|---|---|---|---:|"]
    for split in ("train", "validation", "test"):
        for head in HEADS:
            count = label_distribution[split][head]
            text_counts = ", ".join(f"{CLASS_NAMES[head][i]}: {count[i]:,}" for i in range(len(CLASS_NAMES[head])))
            lines.append(f"| {split} | {head} | {text_counts} | {count[UNKNOWN]:,} |")
    lines += ["", "See `m4_label_mapping.md` for full mapping rules and `m4_split_summary.md` for per-dataset breakdown.", "", "## Issues before training", ""]
    lines.extend(f"- {message}" for message in risk_flags)
    lines += ["- Filtered F0/F1/F2 files cover only three pilot records; dataset-wide feature extraction is required before any filter comparison.",
              "- Rare target classes have no positive support in the current accepted label population (including VT, VFib, and Mobitz II); unknowns remain masked and should not be relabeled implicitly.",
              "- Rhythm VT/VFib and Mobitz II lack approved usable support in this feature matrix; Leipzig x001 remains unknown at record level.",
              "- Existing split's Shaoxing patient ID is a record-ID proxy, leaving possible same-person leakage unresolved.",
              "- Dataset-specific sources and class coverage are highly imbalanced; a pooled model may learn dataset/source differences. Training should include dataset-wise evaluation and consider a primary Shaoxing experiment with external validation.",
              "- Before modeling, review schema/missingness, resolve data sufficiency, and decide the approved imputation/estimator pipeline using train-only fitting. No imputation was applied during M4 preparation.", ""]
    audit_path = REPORT_ROOT / "m4_feature_dataset_audit.md"
    if audit_path.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {audit_path}")
    audit_path.write_text("\n".join(lines), encoding="utf-8")

    label_report = REPORT_ROOT / "m4_label_mapping.md"
    split_report = REPORT_ROOT / "m4_split_summary.md"
    label_lines = ["# M4 Feature Dataset Label Mapping", "", "## Target classes", "", "| Head | Class index mapping |", "|---|---|"]
    for head in HEADS:
        label_lines.append(f"| {head} | " + "; ".join(f"{i}={name}" for i, name in enumerate(CLASS_NAMES[head])) + " |")
    label_lines += ["", "`-1` means UNKNOWN. It is excluded from modeling targets and never means absent.", "", "## Owner-approved source rules", "",
                    "- Shaoxing: SR/ST/SB/SVT/AFIB, VPB→PVC, APB→PAC, RBBB/LBBB, 1AVB/2AVB1/2AVB2/3AVB, STE→ST elevation.",
                    "- Shaoxing PVC/PAC: if the record has diagnosis codes and VPB/APB is absent from that diagnosis list, map to confirmed absent per the project owner's explicit instruction. No diagnosis metadata still means UNKNOWN.",
                    "- PTB-XL: directly mapped SCP statements remain as M4. `NORM` is accepted as absent for BBB, AV block, and ST elevation only. If NORM co-occurs with a direct positive for the same head, that head is UNKNOWN and conflict is reported. PVC/PAC remain UNKNOWN in PTB-XL.",
                    "- Leipzig: record-level M4 labels remain UNKNOWN unless a separate approved event-window target is available. The single feature-pilot record x001 is not assigned VT from unrelated episode windows.",
                    "- VFib: class remains in schema but no training labels are manufactured; previous owner direction was to skip VFib until support exists.",
                    "- MIMIC-IV-ECG unavailable locally; no labels generated.", "", "## Label distribution by split", "", "Counts are over the reusable split manifest with owner-approved label rules; filtered pilot coverage does not expand this label population.", ""]
    for split in ("train", "validation", "test"):
        label_lines += [f"### {split.title()}", "", "| Head | Known class counts | Unknown |", "|---|---|---:|"]
        for head in HEADS:
            counts = label_distribution[split][head]
            text_counts = ", ".join(f"{CLASS_NAMES[head][i]}: {counts[i]:,}" for i in range(len(CLASS_NAMES[head])))
            label_lines.append(f"| {head} | {text_counts} | {counts[UNKNOWN]:,} |")
        label_lines.append("")
        label_lines += [f"#### {split.title()} by dataset", "", "| Dataset | Head | Known class counts | Unknown |", "|---|---|---|---:|"]
        for dataset in sorted(label_dataset_distribution[split]):
            for head in HEADS:
                counts = label_dataset_distribution[split][dataset][head]
                known = ", ".join(f"{CLASS_NAMES[head][i]}: {counts[i]:,}" for i in range(len(CLASS_NAMES[head])))
                label_lines.append(f"| {dataset} | {head} | {known} | {counts[UNKNOWN]:,} |")
        label_lines.append("")
    m4_conflicts = Counter((str(row["dataset"]).upper(), head) for row in split_rows for head in row.get("conflicting_heads", ()))
    m5_conflicts = _read_owner_label_conflicts()
    unsupported_by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    for row in split_rows:
        for code in row.get("unsupported_label_codes", ()):
            if str(code).upper() != "NORM":
                unsupported_by_dataset[str(row["dataset"]).upper()][str(code)] += 1
    label_lines += ["## Conflicting and unsupported source labels", "", "| Dataset | Head | Conflict records |", "|---|---|---:|"]
    for dataset, head in sorted(set(m4_conflicts) | set(m5_conflicts)):
        label_lines.append(f"| {dataset} | {head} | {max(m4_conflicts[(dataset, head)], m5_conflicts[(dataset, head)]):,} |")
    label_lines += ["", "Conflicts remain UNKNOWN for the affected head. Unmapped codes are not inferred into target labels. PTB-XL `NORM` is excluded from the unmapped list because it is explicitly used as an absence marker for BBB/AV/ST in this revision.", "", "Top unmapped source codes by dataset:", ""]
    for dataset in sorted(unsupported_by_dataset):
        top = ", ".join(f"`{code}` ({count:,})" for code, count in unsupported_by_dataset[dataset].most_common(20)) or "none recorded"
        label_lines.append(f"- **{dataset}:** {top}")
    label_lines += ["", "The complete prior code-level audit is preserved at `reports/archive/m4_resnet_baseline_20261103/m4_label_mapping.md`.", ""]
    label_report.write_text("\n".join(label_lines), encoding="utf-8")

    split_lines = ["# M4 Feature Dataset Patient Split Summary", "", "Source assignments are unchanged from `m4_baseline_raw_patient_split.jsonl` (which reused M3's reusable patient-level split). No randomization or relabeling is done in this milestone. The persisted manifest records the original seed 42 and 70/15/15 ratios for provenance; assignments are copied, not regenerated.", "", f"Manifest: `{SPLIT_OUTPUT.relative_to(ROOT).as_posix()}` ({len(split_rows):,} records). Leakage: 0 cross-subset patient IDs within dataset.", "", "| Split | Dataset-scoped patients | Records | Per-dataset records |", "|---|---:|---:|---|"]
    for split in ("train", "validation", "test"):
        ds = ", ".join(f"{k}: {v:,}" for k, v in sorted(split_dataset_counts[split].items()))
        split_lines.append(f"| {split} | {len(split_patients[split]):,} | {split_records[split]:,} | {ds} |")
    split_lines += ["", "## Leakage and caveats", "", "A dataset-scoped patient appears in exactly one subset. Dataset namespaces are used because there is no cross-dataset identity crosswalk. Shaoxing's patient ID is the project-owner-directed record-ID proxy, so multiple records belonging to the same real-world patient may not be linked; this limitation must be addressed before claims of subject-independent evaluation.", "", "The record split covers the full accepted M4 corpus; available F0/F1/F2 features currently cover only the three-record filter pilot. Use this manifest unchanged for all future feature-extraction conditions and algorithms.", ""]
    split_report.write_text("\n".join(split_lines), encoding="utf-8")
    return {"split_records": len(split_rows), "split_patients": {key: len(value) for key, value in split_patients.items()}, "matrices": matrix_summaries, "split_rows_by_split": dict(split_records)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

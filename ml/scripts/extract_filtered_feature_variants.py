"""Extract raw/F0/F1/F2 signal features for only the approved filter pilot records."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.preprocessing import LEAD_ORDER, parse_wfdb_header, read_digital_window  # noqa: E402
from preprocessing.filters import FilterError, apply_filter_variant, load_filter_config  # noqa: E402
from scripts.extract_ecg_features import (  # noqa: E402
    LEAD_FEATURE_FIELDS,
    WAVEFORM_FIELDS,
    _detect_waveform_features,
    _lead_features,
)


VARIANTS = ("RAW", "F0", "F1", "F2")
RAW_FEATURE_ROOT = PROJECT_ROOT / "paper_support/generated_feature_extraction_all_leads"
RAW_METADATA_PATH = PROJECT_ROOT / "paper_support/generated_raw_data/dataset_information.json"
PATIENT_SPLIT_PATH = PROJECT_ROOT / "datasets/splits/m3_patient_split_record_id_proxy.jsonl"
LEAD_OUTPUT_FIELDS = (
    "filter_variant", "filter_config_sha256", "dataset", "record_id", "patient_id", "patient_id_source",
    "split", "source_label", "label_source", *LEAD_FEATURE_FIELDS[2:], "filter_failure", "filter_failure_reason",
)
WAVEFORM_OUTPUT_FIELDS = (
    "filter_variant", "filter_config_sha256", "dataset", "record_id", "patient_id", "patient_id_source",
    "split", "source_label", "label_source", *WAVEFORM_FIELDS[2:], "filter_failure", "filter_failure_reason",
)
VALIDATION_FIELDS = (
    "filter_variant", "dataset", "record_id", "lead", "check", "passed", "observed", "expected", "details",
)


def _read_split_metadata(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    result = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                result[(str(row["dataset"]).lower(), str(row["record_id"]))] = row
    return result


def _read_raw_source_rows(
    records: set[tuple[str, str]],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
]:
    validation = {}
    leads = {}
    waveform = {}
    with gzip.open(RAW_FEATURE_ROOT / "record_validation.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["record_id"])
            if key in records:
                validation[key] = row
    with gzip.open(RAW_FEATURE_ROOT / "features_per_lead.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["record_id"])
            if key in records:
                leads[(*key, row["lead"])] = row
    with gzip.open(RAW_FEATURE_ROOT / "waveform_features.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["record_id"])
            if key in records:
                waveform[(*key, row["lead"])] = row
    missing_records = records - set(validation)
    if missing_records:
        raise FileNotFoundError(f"Raw validation metadata is missing for pilot records: {sorted(missing_records)}")
    missing_waveforms = {
        (dataset, record_id, lead)
        for dataset, record_id in records
        for lead in LEAD_ORDER
        if (dataset, record_id, lead) not in waveform
    }
    if missing_waveforms:
        raise FileNotFoundError(f"Raw waveform metadata is missing for pilot leads: {sorted(missing_waveforms)}")
    return validation, leads, waveform


def _load_raw_record(header_path: Path, duration_seconds: float) -> tuple[np.ndarray, Any, Path]:
    header = parse_wfdb_header(header_path)
    indexes = {spec.lead_name: index for index, spec in enumerate(header.signals)}
    missing = [lead for lead in LEAD_ORDER if lead not in indexes]
    if missing:
        raise FilterError(f"record {header.record_id} is missing standard leads: {missing}")
    ordered_specs = [header.signals[indexes[lead]] for lead in LEAD_ORDER]
    unsupported_units = sorted({spec.units for spec in ordered_specs if spec.units.strip().lower() != "mv"})
    if unsupported_units:
        raise FilterError(f"record {header.record_id} has unsupported units: {unsupported_units}")
    samples = int(round(duration_seconds * header.sampling_rate_hz))
    if samples > header.sample_count:
        raise FilterError(f"record {header.record_id} is shorter than the configured pilot window")
    digital, payload_path = read_digital_window(header_path, header, 0, samples)
    if not np.isfinite(digital).all():
        raise FilterError(f"record {header.record_id} contains non-finite raw samples")
    ordered = digital[:, [indexes[lead] for lead in LEAD_ORDER]]
    values = np.stack(
        [
            (ordered[:, channel].astype(np.float64) - spec.baseline) / spec.gain
            for channel, spec in enumerate(ordered_specs)
        ],
        axis=0,
    )
    if values.shape != (12, samples) or not np.isfinite(values).all():
        raise FilterError(f"record {header.record_id} failed raw shape/finiteness validation")
    return values, header, payload_path


def _metadata_for_record(
    dataset: str,
    record_id: str,
    validation_row: dict[str, Any],
    split_rows: dict[tuple[str, str], dict[str, str]],
    dataset_information: dict[str, Any],
) -> dict[str, Any]:
    split_row = split_rows.get((dataset, record_id))
    if not split_row:
        raise FilterError(f"approved patient/split metadata missing for {dataset}/{record_id}")
    example = dataset_information.get("examples", {}).get(dataset, {})
    if not example.get("source_label"):
        raise FilterError(f"existing source label missing for {dataset}/{record_id}")
    return {
        "dataset": dataset,
        "record_id": record_id,
        "patient_id": split_row["patient_id"],
        "patient_id_source": split_row.get("patient_id_source", ""),
        "split": split_row.get("split", ""),
        "source_label": example["source_label"],
        "label_source": dataset_information.get("datasets", {}).get(dataset, {}).get("label_source", ""),
        "record_valid": validation_row["record_valid"],
        "sampling_rate_hz": float(validation_row["sampling_rate_hz"]),
        "window_duration_seconds": float(validation_row["window_duration_seconds"]),
        "sample_count": int(validation_row["window_sample_count"]),
        "source_header": validation_row["source_header"],
        "source_payload": validation_row["source_payload"],
        "source_validation_reasons": validation_row["validation_reasons"],
    }


def _feature_config_for_variant(
    variant: str,
    filter_config: dict[str, Any],
    config_sha256: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    if variant == "RAW":
        return {
            "variant": "RAW",
            "filter_applied": False,
            "signal_representation": "original raw source ECG converted to mV; unfiltered/unresampled/unnormalized",
            "filter_config_sha256": "",
        }
    shared = filter_config["shared"]
    per_record = []
    for record in records:
        fs = float(record["sampling_rate_hz"])
        padlen = int(round(float(shared["edge_handling"]["pad_duration_seconds"]) * fs))
        per_record.append({
            "dataset": record["dataset"],
            "record_id": record["record_id"],
            "sampling_rate_hz": fs,
            "padlen_samples": padlen,
        })
    return {
        "variant": variant,
        "filter_applied": True,
        "family_configuration": filter_config["filters"][variant],
        "shared_configuration": shared,
        "filter_config_sha256": config_sha256,
        "per_record_effective_sampling_and_padding": per_record,
        "filter_implementation": "src/preprocessing/filters.py::apply_filter_variant",
    }


def _sanitize_waveform_features(waveform: dict[str, Any]) -> dict[str, Any]:
    result = dict(waveform)
    if result["r_peak_detection_status"] != "success":
        for field in (
            "r_peak_count", "r_peak_sample_indices", "heart_rate_bpm_from_median_rr",
            "rr_intervals_ms", "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms",
        ):
            result[field] = "" if field in {"r_peak_sample_indices", "rr_intervals_ms"} else None
    if result["qrs_detection_status"] != "success":
        result["qrs_durations_ms"] = ""
        result["median_qrs_duration_ms"] = None
    return result


def _same_csv_value(actual: Any, expected: Any) -> bool:
    if actual in (None, "") or expected in (None, ""):
        return actual in (None, "") and expected in (None, "")
    try:
        return bool(np.isclose(float(actual), float(expected), rtol=1e-12, atol=1e-12))
    except (TypeError, ValueError):
        return str(actual) == str(expected)


def validate_waveform_features(row: dict[str, Any], sampling_rate_hz: float, sample_count: int) -> list[str]:
    """Return RR/R-peak/QRS invariant violations for one record-lead output row."""
    failures: list[str] = []
    if row.get("r_peak_detection_status") == "success":
        peaks_text = str(row.get("r_peak_sample_indices", ""))
        peaks = [int(value) for value in peaks_text.split(";") if value]
        rr_text = str(row.get("rr_intervals_ms", ""))
        rr = [float(value) for value in rr_text.split(";") if value]
        if len(peaks) != int(row.get("r_peak_count") or 0) or len(peaks) < 3:
            failures.append("r_peak_count_does_not_match_accepted_indices")
        if peaks != sorted(set(peaks)) or any(index < 0 or index >= sample_count for index in peaks):
            failures.append("r_peak_indices_not_unique_ordered_in_bounds")
        intervals = np.diff(np.asarray(peaks, dtype=np.float64)) * 1000.0 / sampling_rate_hz
        accepted_intervals = intervals[(intervals >= 240.0) & (intervals <= 2500.0)]
        if len(accepted_intervals) != len(rr) or not np.allclose(accepted_intervals, rr, rtol=1e-7, atol=1e-3):
            failures.append("rr_intervals_do_not_match_accepted_r_peak_pairs")
        if not rr:
            failures.append("successful_r_peak_detection_has_no_accepted_rr")
        # RR values are serialized to 0.001 ms, so allow the corresponding rounding error.
        elif not np.isclose(float(row["heart_rate_bpm_from_median_rr"]), 60000.0 / np.median(rr), rtol=1e-5):
            failures.append("heart_rate_does_not_match_median_rr")
    else:
        if any(row.get(field) not in (None, "") for field in (
            "r_peak_sample_indices", "r_peak_count", "rr_intervals_ms", "heart_rate_bpm_from_median_rr",
            "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms",
        )):
            failures.append("failed_r_peak_detection_has_measurements")
    if row.get("qrs_detection_status") == "success":
        durations = [float(value) for value in str(row.get("qrs_durations_ms", "")).split(";") if value]
        count = int(row.get("qrs_valid_beat_count") or 0)
        r_count = int(row.get("r_peak_count") or 0)
        if len(durations) != count or count < max(2, math.ceil(0.5 * r_count)):
            failures.append("qrs_success_count_is_inconsistent")
        if any(duration < 40.0 or duration > 200.0 for duration in durations):
            failures.append("qrs_duration_outside_accepted_range")
        if durations and not np.isclose(float(row["median_qrs_duration_ms"]), np.median(durations), atol=1e-3):
            failures.append("median_qrs_duration_mismatch")
    elif row.get("qrs_durations_ms") not in (None, "") or row.get("median_qrs_duration_ms") not in (None, ""):
        failures.append("failed_qrs_detection_has_duration_measurements")
    return failures


def _validation_row(
    variant: str,
    record_id: str,
    lead: str,
    check: str,
    passed: bool,
    observed: Any = "",
    expected: Any = "",
    details: str = "",
    dataset: str = "",
) -> dict[str, Any]:
    return {
        "filter_variant": variant,
        "dataset": dataset,
        "record_id": record_id,
        "lead": lead,
        "check": check,
        "passed": passed,
        "observed": observed,
        "expected": expected,
        "details": details,
    }


def run_pilot(config_path: Path, output_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    filter_config = load_filter_config(config_path)
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing feature outputs: {output_root}")
    output_root.mkdir(parents=True)
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    split_rows = _read_split_metadata(PATIENT_SPLIT_PATH)
    dataset_information = json.loads(RAW_METADATA_PATH.read_text(encoding="utf-8"))
    records_config = filter_config["pilot"]["records"]
    record_keys = {(entry["dataset"], entry["record_id"]) for entry in records_config}
    raw_validation, raw_leads, raw_waveform = _read_raw_source_rows(record_keys)
    records: list[dict[str, Any]] = []
    raw_signals: dict[tuple[str, str], np.ndarray] = {}

    for spec in records_config:
        dataset, record_id = spec["dataset"], spec["record_id"]
        key = (dataset, record_id)
        validation_row = raw_validation[key]
        metadata = _metadata_for_record(dataset, record_id, validation_row, split_rows, dataset_information)
        raw, header, payload_path = _load_raw_record(PROJECT_ROOT / spec["header"], float(filter_config["pilot"]["duration_seconds"]))
        if header.record_id != record_id or not np.isclose(header.sampling_rate_hz, metadata["sampling_rate_hz"]):
            raise FilterError(f"raw feature metadata does not match source header for {dataset}/{record_id}")
        if raw.shape[1] != metadata["sample_count"]:
            raise FilterError(f"existing raw feature sample count does not match source for {dataset}/{record_id}")
        metadata["source_payload"] = payload_path.relative_to(PROJECT_ROOT).as_posix()
        records.append(metadata)
        raw_signals[key] = raw

    output_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        variant: {"lead": [], "waveform": []} for variant in VARIANTS
    }
    validations: list[dict[str, Any]] = []
    for variant in VARIANTS:
        variant_dir = output_root / variant.lower()
        variant_dir.mkdir()
        config_sidecar = _feature_config_for_variant(variant, filter_config, config_sha256, records)
        config_sidecar["records"] = [dict(record) for record in records]
        (variant_dir / "feature_extraction_metadata.json").write_text(
            json.dumps(config_sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    for record in records:
        dataset, record_id = record["dataset"], record["record_id"]
        key = (dataset, record_id)
        raw = raw_signals[key]
        fs = float(record["sampling_rate_hz"])
        matrices: dict[str, np.ndarray] = {"RAW": raw}
        filter_failures: dict[str, str] = {}
        for variant in ("F0", "F1", "F2"):
            try:
                matrices[variant] = apply_filter_variant(raw, fs, variant, filter_config)
            except FilterError as error:
                filter_failures[variant] = str(error)
            validations.append(_validation_row(
                variant, record_id, "", "filter_application",
                variant in matrices,
                observed="applied" if variant in matrices else filter_failures[variant],
                expected="finite output with same [12, samples] shape",
                dataset=dataset,
            ))

        for variant in VARIANTS:
            matrix = matrices.get(variant)
            if matrix is None:
                for lead in LEAD_ORDER:
                    source_lead = raw_leads.get((*key, lead), {})
                    metadata_common = {
                        "filter_variant": variant,
                        "filter_config_sha256": config_sha256,
                        "dataset": dataset,
                        "record_id": record_id,
                        "patient_id": record["patient_id"],
                        "patient_id_source": record["patient_id_source"],
                        "split": record["split"],
                        "source_label": record["source_label"],
                        "label_source": record["label_source"],
                        "record_valid": record["record_valid"],
                        "lead": lead,
                        "lead_valid": source_lead.get("lead_valid", "False"),
                        "sampling_rate_hz": fs,
                        "window_duration_seconds": record["window_duration_seconds"],
                        "filter_failure": True,
                        "filter_failure_reason": filter_failures[variant],
                    }
                    lead_row = {**metadata_common, "lead_reason": "filter_failed", "sample_count": record["sample_count"], "units": "mV"}
                    waveform = {**metadata_common, "r_peak_detection_status": "not_run_filter_failed", "r_peak_detection_reason": filter_failures[variant], "qrs_detection_status": "not_run_filter_failed", "qrs_detection_reason": filter_failures[variant]}
                    output_rows[variant]["lead"].append(lead_row)
                    output_rows[variant]["waveform"].append(waveform)
                continue

            for lead_index, lead in enumerate(LEAD_ORDER):
                source_lead = raw_leads.get((*key, lead))
                if source_lead is None:
                    raise FilterError(f"existing raw lead metadata missing for {dataset}/{record_id}/{lead}")
                lead_valid = str(source_lead["lead_valid"]).lower() == "true"
                signal = matrix[lead_index]
                if not np.isfinite(signal).all():
                    raise FilterError(f"non-finite filtered signal in {variant}/{dataset}/{record_id}/{lead}")
                amplitude = _lead_features(signal) if lead_valid else {}
                if lead_valid:
                    waveform = _sanitize_waveform_features(_detect_waveform_features(signal, fs))
                else:
                    waveform = _detect_waveform_features(np.array([], dtype=np.float64), fs)
                    waveform["r_peak_detection_reason"] = f"source_lead_invalid:{source_lead.get('lead_reason', '')}"
                    waveform["qrs_detection_reason"] = "r_peak_detection_not_run_lead_invalid"
                    waveform = _sanitize_waveform_features(waveform)
                filter_hash = "" if variant == "RAW" else config_sha256
                metadata_common = {
                    "filter_variant": variant,
                    "filter_config_sha256": filter_hash,
                    "dataset": dataset,
                    "record_id": record_id,
                    "patient_id": record["patient_id"],
                    "patient_id_source": record["patient_id_source"],
                    "split": record["split"],
                    "source_label": record["source_label"],
                    "label_source": record["label_source"],
                    "record_valid": record["record_valid"],
                    "lead": lead,
                    "lead_valid": source_lead["lead_valid"],
                    "sampling_rate_hz": fs,
                    "window_duration_seconds": record["window_duration_seconds"],
                    "filter_failure": False,
                    "filter_failure_reason": "",
                }
                lead_row = {
                    **metadata_common,
                    "lead_reason": source_lead.get("lead_reason", ""),
                    "sample_count": int(signal.size),
                    "units": "mV" if lead_valid else source_lead.get("units", ""),
                    "saturation_fraction": source_lead.get("saturation_fraction", ""),
                    **amplitude,
                }
                waveform_row = {
                    **metadata_common,
                    "candidate_count": waveform.get("candidate_count"),
                    **waveform,
                }
                output_rows[variant]["lead"].append(lead_row)
                output_rows[variant]["waveform"].append(waveform_row)

                expected_lead = _lead_features(signal) if lead_valid else {}
                feature_ok = all(
                    np.isclose(float(lead_row[name]), expected_lead[name], rtol=1e-12, atol=1e-12)
                    for name in expected_lead
                )
                validations.append(_validation_row(
                    variant, record_id, lead, "amplitude_features_recompute", feature_ok,
                    observed="computed from variant waveform", expected="mean/std/min/max/ptp/RMS recompute match",
                    dataset=dataset,
                ))
                rr_errors = validate_waveform_features(waveform_row, fs, signal.size)
                validations.append(_validation_row(
                    variant, record_id, lead, "r_peak_rr_qrs_invariants", not rr_errors,
                    observed=";".join(rr_errors) if rr_errors else "all invariants satisfied",
                    expected="RR equals accepted adjacent R-peak pairs; failure metrics blank; QRS durations consistent",
                    dataset=dataset,
                ))
                metadata_ok = all(
                    lead_row[field] == source_lead[field]
                    for field in ("dataset", "record_id", "lead", "record_valid", "lead_valid")
                )
                metadata_ok = metadata_ok and np.isclose(float(lead_row["sampling_rate_hz"]), float(source_lead["sampling_rate_hz"]))
                metadata_ok = metadata_ok and np.isclose(float(lead_row["window_duration_seconds"]), float(source_lead["window_duration_seconds"]))
                metadata_ok = metadata_ok and all(
                    lead_row[field] == record[field]
                    for field in ("patient_id", "patient_id_source", "split", "source_label", "label_source")
                )
                validations.append(_validation_row(
                    variant, record_id, lead, "record_lead_metadata_consistency", metadata_ok,
                    observed=f"{dataset}/{record_id}/{lead}", expected="same as raw source metadata",
                    dataset=dataset,
                ))
                if variant == "RAW":
                    raw_expected = raw_leads[(*key, lead)]
                    raw_amplitude_matches = all(
                        np.isclose(float(lead_row[field]), float(raw_expected[field]), rtol=1e-12, atol=1e-12)
                        for field in (
                            "mean_amplitude_mv", "standard_deviation_mv", "minimum_amplitude_mv",
                            "maximum_amplitude_mv", "peak_to_peak_amplitude_mv", "rms_amplitude_mv",
                        )
                    ) if lead_valid else True
                    validations.append(_validation_row(
                        variant, record_id, lead, "raw_amplitude_matches_existing_output", raw_amplitude_matches,
                        observed="recomputed raw features", expected="existing raw feature CSV values",
                        dataset=dataset,
                    ))
                    old_wave = raw_waveform[(*key, lead)]
                    raw_wave_fields = ["r_peak_detection_status", "r_peak_detection_reason"]
                    if waveform_row["r_peak_detection_status"] == "success":
                        raw_wave_fields.extend((
                            "r_peak_count", "r_peak_sample_indices", "rr_intervals_ms",
                            "heart_rate_bpm_from_median_rr", "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms",
                        ))
                    raw_wave_fields.extend(("qrs_detection_status", "qrs_detection_reason", "qrs_valid_beat_count"))
                    if waveform_row["qrs_detection_status"] == "success":
                        raw_wave_fields.extend(("qrs_durations_ms", "median_qrs_duration_ms"))
                    raw_wave_matches = all(
                        _same_csv_value(waveform_row.get(field, ""), old_wave.get(field, ""))
                        for field in raw_wave_fields
                    )
                    validations.append(_validation_row(
                        variant, record_id, lead, "raw_waveform_matches_existing_output", raw_wave_matches,
                        observed="recomputed raw waveform features", expected="existing raw waveform CSV values",
                        dataset=dataset,
                    ))
                expected_hash = "" if variant == "RAW" else config_sha256
                validations.append(_validation_row(
                    variant, record_id, lead, "filter_config_hash_consistency",
                    lead_row["filter_config_sha256"] == expected_hash,
                    observed=lead_row["filter_config_sha256"], expected=expected_hash,
                    dataset=dataset,
                ))

    schemas: dict[tuple[str, str], tuple[str, ...]] = {}
    for variant in VARIANTS:
        variant_dir = output_root / variant.lower()
        for table, fields in (("lead", LEAD_OUTPUT_FIELDS), ("waveform", WAVEFORM_OUTPUT_FIELDS)):
            rows = output_rows[variant][table]
            path = variant_dir / ("features_per_lead.csv.gz" if table == "lead" else "waveform_features.csv.gz")
            with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            schemas[(variant, table)] = fields
            expected_rows = len(records) * len(LEAD_ORDER)
            coverage_ok = len(rows) == expected_rows and {
                (row["dataset"], row["record_id"], row["lead"]) for row in rows
            } == {
                (record["dataset"], record["record_id"], lead) for record in records for lead in LEAD_ORDER
            }
            validations.append(_validation_row(
                variant, "", "", f"{table}_record_lead_coverage", coverage_ok,
                observed=len(rows), expected=expected_rows,
            ))

    for table in ("lead", "waveform"):
        schema_set = {schemas[(variant, table)] for variant in VARIANTS}
        same_schema = len(schema_set) == 1
        for variant in VARIANTS:
            validations.append(_validation_row(
                variant, "", "", f"{table}_schema_consistency", same_schema,
                observed=len(schemas[(variant, table)]), expected="identical schema across RAW/F0/F1/F2",
            ))

    return [row for variant in VARIANTS for row in output_rows[variant]["lead"]], validations


def _write_reports(output_root: Path, report_path: Path, validation_path: Path, rows: list[dict[str, Any]], validations: list[dict[str, Any]]) -> None:
    lines = [
        "# Pilot Ekstraksi Fitur ECG pada RAW, F0, F1, dan F2",
        "",
        "## Cakupan",
        "",
        "Ekstraksi hanya memakai tiga rekaman pilot yang telah ditetapkan: Shaoxing `JS00001`, Leipzig `x001`, dan PTB-XL `00001_hr`, 12 lead per rekaman. Tidak ada ekstraksi seluruh dataset. Data raw dibaca ulang secara read-only; keluaran raw lama di `paper_support/generated_feature_extraction_all_leads/` tidak diubah. Setiap kondisi baru disimpan di subdirektori terpisah: `raw/`, `f0/`, `f1/`, dan `f2/`.",
        "",
        "Enam fitur amplitudo (mean, standar deviasi populasi, minimum, maksimum, peak-to-peak, RMS) dihitung ulang dari matriks untuk representasi masing-masing. R-peak, RR, heart rate, dan QRS juga dideteksi ulang pada setiap lead dan setiap representasi; tidak ada waveform feature yang disalin antarkondisi. Detector menggunakan salinan analisis Butterworth orde 2 5–20 Hz yang sama pada setiap input; konfigurasi F0/F1/F2 di sidecar menjelaskan filter luar yang menghasilkan representasi sinyal.",
        "",
        "Record ID, patient ID, split, validitas record/lead, unit, sampling rate, dan provenance dipertahankan dari keluaran raw yang ada serta manifest split yang disetujui. Label sumber disalin dari dataset-information metadata yang sudah ada; label dan metadata tidak diturunkan dari sinyal hasil filter.",
        "",
        "## Keluaran dan filter configuration",
        "",
        "| Kondisi | Feature CSV | Waveform CSV | Filter configuration metadata |",
        "|---|---|---|---|",
    ]
    for variant in VARIANTS:
        folder = variant.lower()
        lead_path = output_root / folder / "features_per_lead.csv.gz"
        wave_path = output_root / folder / "waveform_features.csv.gz"
        metadata_path = output_root / folder / "feature_extraction_metadata.json"
        lines.append(
            f"| {variant} | `{lead_path.relative_to(PROJECT_ROOT).as_posix()}` | "
            f"`{wave_path.relative_to(PROJECT_ROOT).as_posix()}` | `{metadata_path.relative_to(PROJECT_ROOT).as_posix()}` |"
        )

    by_variant = {variant: [row for row in rows if row["filter_variant"] == variant] for variant in VARIANTS}
    waveform_by_variant = {}
    for variant in VARIANTS:
        path = output_root / variant.lower() / "waveform_features.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            waveform_by_variant[variant] = list(csv.DictReader(stream))
    lines += [
        "",
        "Setiap CSV menambahkan `filter_variant` dan `filter_config_sha256`. Metadata lengkap juga dicatat per subfolder. RAW mencatat `filter_applied=false`; filtered variant mencatat YAML config, family-specific parameters, dan sampling/padding efektif per record.",
        "",
        "## Perbandingan ringkas hasil pilot",
        "",
        "Nilai amplitudo adalah rerata statistik per 36 lead-record. Detection success dihitung atas 36 pasangan lead-record per kondisi; sisanya adalah failure rate. Ini ukuran eksploratori, bukan validasi klinis.",
        "",
        "| Kondisi | Mean std (mV) | Mean peak-to-peak (mV) | Mean RMS (mV) | R-peak success / failure | QRS success / failure | Filter failures |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        lead_rows = by_variant[variant]
        waveform_rows = waveform_by_variant[variant]
        count = len(waveform_rows)
        r_success = sum(row["r_peak_detection_status"] == "success" for row in waveform_rows)
        q_success = sum(row["qrs_detection_status"] == "success" for row in waveform_rows)
        r_fail = count - r_success
        q_fail = count - q_success
        filter_failures = sum(str(row.get("filter_failure", "")).lower() == "true" for row in waveform_rows)
        mean = lambda field: float(np.mean([float(row[field]) for row in lead_rows if row.get(field) not in ("", None)]))
        lines.append(
            f"| {variant} | {mean('standard_deviation_mv'):.5g} | {mean('peak_to_peak_amplitude_mv'):.5g} | "
            f"{mean('rms_amplitude_mv'):.5g} | {r_success}/{r_fail} ({r_fail / count:.1%}) | "
            f"{q_success}/{q_fail} ({q_fail / count:.1%}) | {filter_failures} |"
        )
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    with validation_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=VALIDATION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(validations)
    passed = sum(str(row["passed"]).lower() == "true" for row in validations)
    failed = len(validations) - passed
    lines += [
        "",
        "## Validasi",
        "",
        f"Validasi CSV: {passed} checks passed, {failed} failed. Lihat `{validation_path.relative_to(PROJECT_ROOT).as_posix()}` untuk hasil per kondisi/record/lead.",
        "",
        "RR validation merekonstruksi selang dari pasangan R-peak berurutan yang berada dalam rentang operasional 240–2500 ms, lalu memastikan jumlah dan nilainya sama dengan RR output. Heart rate juga dicocokkan dengan `60,000 / median(RR_ms)`. Deteksi R-peak gagal menghasilkan kolom ukuran R/RR/HR kosong; QRS gagal menghasilkan durasi dan median kosong, dengan status/alasan kegagalan tetap tersedia.",
        "",
        "Schema dan coverage dicek identik pada empat kondisi: tiga record × 12 lead untuk tabel amplitude dan waveform. Feature amplitudo dihitung ulang langsung dari sinyal kondisi tersebut. Metadata record/patient/label/lead harus cocok dengan sumber raw dan split manifest. `filter_config_sha256` harus ada hanya pada filtered variants dan cocok dengan sidecar; RAW ditandai tanpa filter.",
        "",
        "Perbedaan statistik RAW–F0/F1/F2 ditampilkan di atas; CSV per lead memungkinkan audit per record. Filtering failure dicatat sebagai `not_run_filter_failed` dan tidak diberi metrik signal-dependent. Tidak ada model yang dilatih dan keluaran full-dataset tidak dibuat.",
        "",
        "## Batasan",
        "",
        "Hanya tiga contoh lintas dataset diuji. Filter pilot sebelumnya belum menyatakan peningkatan klasifikasi; hasil fitur ini juga bukan evaluasi klinis atau bukti preservasi ST/QRS. Parameter masih kandidat pilot. Jangan memproses seluruh dataset sebelum filter pilot/config mendapat persetujuan.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/filter_config.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support/generated_feature_variants_pilot_validated")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports/filtered_feature_extraction.md")
    parser.add_argument("--validation", type=Path, default=PROJECT_ROOT / "reports/filtered_feature_validation.csv")
    args = parser.parse_args()
    output_root = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    report_path = args.report if args.report.is_absolute() else PROJECT_ROOT / args.report
    validation_path = args.validation if args.validation.is_absolute() else PROJECT_ROOT / args.validation
    rows, validations = run_pilot(args.config, output_root)
    _write_reports(output_root, report_path, validation_path, rows, validations)
    print(json.dumps({
        "variants": list(VARIANTS),
        "records": len(filter_config := load_filter_config(args.config)["pilot"]["records"]),
        "rows_per_variant": len(filter_config) * len(LEAD_ORDER),
        "validation_checks": len(validations),
        "validation_failures": sum(str(row["passed"]).lower() != "true" for row in validations),
        "output_dir": output_root.relative_to(PROJECT_ROOT).as_posix(),
        "report": report_path.relative_to(PROJECT_ROOT).as_posix(),
        "validation": validation_path.relative_to(PROJECT_ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Create M5-only, filter-specific feature rows for Leipzig VT windows.

The M4 feature matrices are immutable. This writes a separate supplemental
matrix from original WFDB samples for complete 10-second VT episode windows.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ecg_classifier.preprocessing import LEAD_ORDER, parse_wfdb_header, read_digital_window
from ecg_classifier.m4.feature_dataset import HEADS
from preprocessing.filters import apply_filter_variant, load_filter_config
from scripts.extract_ecg_features import _detect_waveform_features, _lead_features
from scripts.extract_filtered_feature_variants_full import FEATURES

DEFAULT_WINDOWS = ROOT / "datasets/splits/m5_raw_training_windows.jsonl.gz"
DEFAULT_SCHEMA = ROOT / "reports/m4_feature_schema.csv"
DEFAULT_CONFIG = ROOT / "configs/filter_config.yaml"
DEFAULT_OUTPUTS = {
    variant: ROOT / f"datasets/processed/m5_full_filtered_v1/supplemental/m5_{variant.lower()}_leipzig_vt_features.csv.gz"
    for variant in ("F0", "F1", "F2")
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def feature_schema(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [r["feature_column"] for r in csv.DictReader(stream) if r["included_in_matrix"].lower() == "true"]


def build(output_path: Path | None = None, windows_path: Path = DEFAULT_WINDOWS,
          schema_path: Path = DEFAULT_SCHEMA, config_path: Path = DEFAULT_CONFIG,
          filter_variant: str = "F0") -> dict:
    filter_variant = filter_variant.upper()
    if filter_variant not in DEFAULT_OUTPUTS:
        raise ValueError(f"unsupported filter variant: {filter_variant}")
    output_path = output_path or DEFAULT_OUTPUTS[filter_variant]
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite M5 supplemental features: {output_path}")
    windows = [r for r in read_rows(windows_path) if r["dataset"].upper() == "LEIPZIG" and int(r["labels"]["rhythm"]) == 4]
    if not windows:
        raise ValueError("no Leipzig VT episode windows found in the M5 window manifest")
    columns = feature_schema(schema_path)
    if len(columns) != len(FEATURES) * len(LEAD_ORDER):
        raise ValueError("M4 feature schema does not match 14 features × 12 leads")
    filter_config = load_filter_config(config_path)
    config_hash = sha256(config_path)
    meta_fields = ["filter_variant", "filter_config_sha256", "dataset", "record_id", "segment_id", "patient_id",
                   "patient_id_source", "split", "record_valid", "sampling_rate_hz", "window_duration_seconds",
                   "sample_count", "units", "source_header_path", "window_start_seconds"]
    fields = meta_fields + columns + [f"label_{h}" for h in HEADS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(output_path, "xt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in windows:
            header_path = ROOT / row["source_header_path"]
            header = parse_wfdb_header(header_path)
            fs = float(row["source_sampling_rate_hz"])
            start = int(row["source_window_start_sample"])
            n_samples = int(round(float(row["duration_seconds"]) * fs))
            if not np.isclose(header.sampling_rate_hz, fs) or start + n_samples > header.sample_count:
                raise ValueError(f"Leipzig window/header mismatch for {row['segment_id']}")
            index_by_lead = {spec.lead_name: i for i, spec in enumerate(header.signals)}
            if any(lead not in index_by_lead for lead in LEAD_ORDER):
                raise ValueError(f"missing 12-lead channel for {row['segment_id']}")
            digital, _payload = read_digital_window(header_path, header, start, n_samples)
            raw_leads = []
            for lead in LEAD_ORDER:
                spec = header.signals[index_by_lead[lead]]
                unit = spec.units.strip().lower().replace("μ", "µ")
                scale = {"mv": 1.0, "uv": 0.001, "µv": 0.001}.get(unit)
                if scale is None:
                    raise ValueError(f"unsupported units {spec.units!r} at {row['segment_id']}/{lead}")
                raw_leads.append((digital[:, index_by_lead[lead]].astype(np.float64) - spec.baseline) / spec.gain * scale)
            raw = np.stack(raw_leads)
            if raw.shape != (12, n_samples) or not np.isfinite(raw).all():
                raise ValueError(f"invalid source window samples for {row['segment_id']}")
            filtered = apply_filter_variant(raw, fs, filter_variant, filter_config)
            out = {"filter_variant": filter_variant, "filter_config_sha256": config_hash,
                   "dataset": "LEIPZIG", "record_id": row["record_id"], "segment_id": row["segment_id"],
                   "patient_id": row["patient_id"], "patient_id_source": row["patient_id_source"],
                   "split": row["split"], "record_valid": "True", "sampling_rate_hz": fs,
                   "window_duration_seconds": float(row["duration_seconds"]), "sample_count": n_samples,
                   "units": "mV", "source_header_path": row["source_header_path"],
                   "window_start_seconds": row["window_start_seconds"]}
            for lead, signal in zip(LEAD_ORDER, filtered):
                amp = _lead_features(signal)
                wave = _detect_waveform_features(signal, fs)
                vals = {**amp, "candidate_count": wave["candidate_count"],
                        "r_peak_count": wave["r_peak_count"],
                        "heart_rate_bpm_from_median_rr": wave["heart_rate_bpm_from_median_rr"],
                        "mean_rr_ms": wave["mean_rr_ms"], "rr_sdnn_ms": wave["rr_sdnn_ms"],
                        "rr_rmssd_ms": wave["rr_rmssd_ms"], "qrs_valid_beat_count": wave["qrs_valid_beat_count"],
                        "median_qrs_duration_ms": wave["median_qrs_duration_ms"]}
                for name, value in vals.items():
                    out[f"{lead}__{name}"] = "" if value is None else value
            for head in HEADS:
                out[f"label_{head}"] = int(row["labels"].get(head, -1))
            # Other tasks remain UNKNOWN for Leipzig VT event windows.
            if any(int(out[f"label_{h}"]) != -1 for h in HEADS if h != "rhythm"):
                raise ValueError(f"unexpected non-rhythm label in {row['segment_id']}")
            writer.writerow(out)
            count += 1
            print(f"{filter_variant} Leipzig VT windows: {count}/{len(windows)}", flush=True)
    return {"output": output_path.relative_to(ROOT).as_posix(), "rows": count,
            "filter_variant": filter_variant,
            "source_windows_sha256": sha256(windows_path), "schema_sha256": sha256(schema_path),
            "filter_config_sha256": config_hash}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter-variant", choices=tuple(DEFAULT_OUTPUTS), default="F0")
    parser.add_argument("--output", type=Path, help="optional explicit output path; existing files are never overwritten")
    parser.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--filter-config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    output = args.output or DEFAULT_OUTPUTS[args.filter_variant]
    print(json.dumps(build(output, args.windows, args.schema, args.filter_config,
                           filter_variant=args.filter_variant), indent=2))


if __name__ == "__main__":
    main()

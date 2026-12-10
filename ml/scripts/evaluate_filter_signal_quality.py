#!/usr/bin/env python3
"""Quantify signal-level effects of RAW, F0, F1, and F2 on a fixed pilot.

Records are selected deterministically from the approved M4 TRAIN split,
one record per dataset-scoped patient. Original ECG payloads are read only;
filter variants are generated in memory and written only as summary metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.preprocessing import LEAD_ORDER, parse_wfdb_header, read_digital_window  # noqa: E402
from preprocessing.filters import apply_filter_variant, load_filter_config  # noqa: E402
from scripts.extract_ecg_features import _detect_waveform_features  # noqa: E402

VARIANTS = ("F0", "F1", "F2")
REPRESENTATIONS = ("RAW", *VARIANTS)
METRIC_FIELDS = (
    "dataset", "record_id", "patient_id", "patient_id_source", "split", "sampling_rate_hz",
    "duration_seconds", "representation", "lead", "filter_failed", "filter_failure_reason",
    "baseline_wander_rms_mv", "high_frequency_rms_mv", "prd_vs_raw_percent",
    "r_peak_detection_status", "r_peak_count", "qrs_detection_status",
    "median_qrs_duration_ms", "matched_r_peak_count", "median_abs_r_peak_shift_ms",
    "qrs_morphology_correlation", "qrs_amplitude_retention_percent",
    "baseline_wander_reduction_db", "high_frequency_band_reduction_db", "qrs_duration_change_ms",
)


def _read_manifest(path: Path, split: str) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == split:
                rows.append(row)
    if not rows:
        raise ValueError(f"No manifest rows for split={split}: {path}")
    return rows


def _stable_rank(seed: int, row: dict[str, Any]) -> str:
    token = f"{seed}|{row['dataset']}|{row['patient_id']}|{row['record_id']}".encode("utf-8")
    return hashlib.sha256(token).hexdigest()


def _select_records(manifest: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(config["seed"])
    targets = config["records_per_dataset"]
    by_dataset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in manifest:
        dataset = str(row["dataset"]).upper()
        patient = str(row.get("patient_id") or "").strip()
        record = str(row.get("record_id") or "").strip()
        if not patient or not record:
            continue
        by_dataset[dataset][patient].append(row)

    selected: list[dict[str, Any]] = []
    for dataset, target in targets.items():
        patients = by_dataset.get(dataset, {})
        candidates = []
        for patient, patient_rows in patients.items():
            row = min(patient_rows, key=lambda item: _stable_rank(seed, item))
            candidates.append(row)
        candidates.sort(key=lambda item: _stable_rank(seed, item))
        count = len(candidates) if target == "all_available_train_patients" else int(target)
        if len(candidates) < count:
            raise ValueError(f"Requested {count} patients for {dataset}, found {len(candidates)}")
        selected.extend(candidates[:count])
    selected.sort(key=lambda item: (str(item["dataset"]).upper(), str(item["record_id"])))
    return selected


def _read_raw_record(row: dict[str, Any], config: dict[str, Any]) -> tuple[np.ndarray, float, Path]:
    header_path = PROJECT_ROOT / str(row["source_header_path"])
    header = parse_wfdb_header(header_path)
    fs = float(header.sampling_rate_hz)
    duration = float(config["window_duration_seconds"])
    start_seconds = float(config["window_start_seconds"])
    start = int(round(start_seconds * fs))
    count = int(round(duration * fs))
    if start + count > header.sample_count:
        raise ValueError(f"record_too_short:{header.sample_count / fs:.3f}s")
    indexes = {spec.lead_name: index for index, spec in enumerate(header.signals)}
    missing = [lead for lead in LEAD_ORDER if lead not in indexes]
    if missing:
        raise ValueError(f"missing_standard_leads:{','.join(missing)}")
    digital, payload = read_digital_window(header_path, header, start, count)
    signal = np.empty((len(LEAD_ORDER), count), dtype=np.float64)
    for lead_index, lead in enumerate(LEAD_ORDER):
        spec = header.signals[indexes[lead]]
        unit = (spec.units or "").strip().lower().replace("μ", "µ")
        scale = {"mv": 1.0, "uv": 0.001, "µv": 0.001}.get(unit)
        if scale is None:
            raise ValueError(f"unsupported_units:{lead}:{spec.units}")
        signal[lead_index] = (digital[:, indexes[lead]].astype(np.float64) - spec.baseline) / spec.gain * scale
    if not np.isfinite(signal).all():
        raise ValueError("nonfinite_raw_signal")
    return signal, fs, payload


def _band_rms(signal: np.ndarray, fs: float, low_hz: float, high_hz: float) -> float | None:
    upper = min(high_hz, fs / 2.0)
    if low_hz >= upper:
        return None
    frequencies, power = periodogram(signal, fs=fs, detrend="constant", scaling="density")
    df = frequencies[1] - frequencies[0]
    selected = (frequencies >= low_hz) & (frequencies < upper)
    if not selected.any():
        return None
    return float(np.sqrt(max(0.0, np.sum(power[selected]) * df)))


def _prd(raw: np.ndarray, filtered: np.ndarray) -> float | None:
    denominator = float(np.sum(np.square(raw)))
    if denominator <= np.finfo(np.float64).eps:
        return None
    return float(100.0 * np.sqrt(np.sum(np.square(filtered - raw)) / denominator))


def _peak_indices(detection: dict[str, Any]) -> list[int]:
    if detection.get("r_peak_detection_status") != "success":
        return []
    values = str(detection.get("r_peak_sample_indices") or "")
    return [int(item) for item in values.split(";") if item.strip()]


def _match_peaks(raw_peaks: list[int], other_peaks: list[int], tolerance: int) -> list[tuple[int, int]]:
    remaining = set(range(len(other_peaks)))
    matches = []
    for raw_peak in raw_peaks:
        candidates = [index for index in remaining if abs(other_peaks[index] - raw_peak) <= tolerance]
        if not candidates:
            continue
        selected = min(candidates, key=lambda index: abs(other_peaks[index] - raw_peak))
        matches.append((raw_peak, other_peaks[selected]))
        remaining.remove(selected)
    return matches


def _beat_shape_metrics(
    raw: np.ndarray, filtered: np.ndarray, matches: list[tuple[int, int]], fs: float,
    morphology_window_ms: tuple[float, float], amplitude_window_ms: tuple[float, float],
) -> tuple[float | None, float | None]:
    correlations, amplitude_ratios = [], []
    morphology_left, morphology_right = (int(round(value * fs / 1000.0)) for value in morphology_window_ms)
    amplitude_left, amplitude_right = (int(round(value * fs / 1000.0)) for value in amplitude_window_ms)
    for raw_peak, filtered_peak in matches:
        r0, r1 = raw_peak + morphology_left, raw_peak + morphology_right
        f0, f1 = filtered_peak + morphology_left, filtered_peak + morphology_right
        ar0, ar1 = raw_peak + amplitude_left, raw_peak + amplitude_right
        af0, af1 = filtered_peak + amplitude_left, filtered_peak + amplitude_right
        if min(r0, f0, ar0, af0) < 0 or max(r1, f1, ar1, af1) > len(raw):
            continue
        raw_snippet = raw[r0:r1 + 1] - np.mean(raw[r0:r1 + 1])
        filtered_snippet = filtered[f0:f1 + 1] - np.mean(filtered[f0:f1 + 1])
        if len(raw_snippet) != len(filtered_snippet) or np.std(raw_snippet) == 0 or np.std(filtered_snippet) == 0:
            continue
        correlation = float(np.corrcoef(raw_snippet, filtered_snippet)[0, 1])
        if np.isfinite(correlation):
            correlations.append(correlation)
        raw_amp = float(np.ptp(raw[ar0:ar1 + 1]))
        filtered_amp = float(np.ptp(filtered[af0:af1 + 1]))
        if raw_amp > np.finfo(np.float64).eps:
            amplitude_ratios.append(100.0 * filtered_amp / raw_amp)
    corr = float(np.median(correlations)) if correlations else None
    ratio = float(np.median(amplitude_ratios)) if amplitude_ratios else None
    return corr, ratio


def _metric_row(
    row: dict[str, Any], representation: str, lead: str, fs: float, duration: float,
    values: np.ndarray, raw_values: np.ndarray, config: dict[str, Any], raw_detection: dict[str, Any],
    failure: str = "",
) -> dict[str, Any]:
    if failure:
        return {
            "dataset": str(row["dataset"]).upper(), "record_id": row["record_id"], "patient_id": row["patient_id"],
            "patient_id_source": row.get("patient_id_source", ""), "split": row["split"],
            "sampling_rate_hz": fs, "duration_seconds": duration, "representation": representation,
            "lead": lead, "filter_failed": True, "filter_failure_reason": failure,
        }
    detection = _detect_waveform_features(values, fs)
    raw_peaks = _peak_indices(raw_detection)
    peaks = _peak_indices(detection)
    tolerance = int(round(float(config["qrs_peak_match_tolerance_ms"]) * fs / 1000.0))
    matches = _match_peaks(raw_peaks, peaks, tolerance) if representation != "RAW" else [(item, item) for item in raw_peaks]
    morphology, amp_retention = (None, None)
    if representation != "RAW":
        morphology, amp_retention = _beat_shape_metrics(
            raw_values, values, matches, fs,
            tuple(float(item) for item in config["qrs_morphology_window_ms"]),
            tuple(float(item) for item in config["qrs_amplitude_window_ms"]),
        )
    b_low, b_high = (float(item) for item in config["baseline_wander_band_hz"])
    h_low, h_high = (float(item) for item in config["high_frequency_band_hz"])
    low_rms = _band_rms(values, fs, b_low, b_high)
    high_rms = _band_rms(values, fs, h_low, h_high)
    raw_peak = float(np.max(np.abs(raw_values))) if raw_values.size else 0.0
    return {
        "dataset": str(row["dataset"]).upper(), "record_id": row["record_id"], "patient_id": row["patient_id"],
        "patient_id_source": row.get("patient_id_source", ""), "split": row["split"],
        "sampling_rate_hz": fs, "duration_seconds": duration, "representation": representation,
        "lead": lead, "filter_failed": False, "filter_failure_reason": "",
        "baseline_wander_rms_mv": low_rms, "high_frequency_rms_mv": high_rms,
        "prd_vs_raw_percent": 0.0 if representation == "RAW" else _prd(raw_values, values),
        "r_peak_detection_status": detection.get("r_peak_detection_status"),
        "r_peak_count": detection.get("r_peak_count") if detection.get("r_peak_detection_status") == "success" else None,
        "qrs_detection_status": detection.get("qrs_detection_status"),
        "median_qrs_duration_ms": detection.get("median_qrs_duration_ms") if detection.get("qrs_detection_status") == "success" else None,
        "matched_r_peak_count": len(matches) if representation != "RAW" else len(raw_peaks),
        "median_abs_r_peak_shift_ms": (
            float(np.median([abs(other - original) for original, other in matches]) * 1000.0 / fs)
            if representation != "RAW" and matches else (0.0 if representation == "RAW" and matches else None)
        ),
        "qrs_morphology_correlation": morphology,
        "qrs_amplitude_retention_percent": amp_retention,
    }


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _patient_values(rows: list[dict[str, Any]], metric: str) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value in (None, ""):
            continue
        number = float(value)
        if np.isfinite(number):
            grouped[(row["dataset"], row["patient_id"])].append(number)
    return {key: float(np.mean(values)) for key, values in grouped.items() if values}


def _bootstrap_mean(values: np.ndarray, seed: int, replicates: int, confidence: float) -> tuple[float, float, float]:
    if values.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    estimate = float(np.mean(values))
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    boot = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return estimate, float(low), float(high)


def _summary_outputs(
    rows: list[dict[str, Any]], selected: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    datasets = ["SHAOXING", "LEIPZIG", "PTB_XL", "ALL"]
    summary_metrics = (
        "baseline_wander_rms_mv", "high_frequency_rms_mv", "prd_vs_raw_percent",
        "median_qrs_duration_ms", "median_abs_r_peak_shift_ms", "qrs_morphology_correlation",
        "qrs_amplitude_retention_percent",
    )
    paired_metrics = (
        "baseline_wander_reduction_db", "high_frequency_band_reduction_db", "prd_vs_raw_percent",
        "qrs_duration_change_ms", "median_abs_r_peak_shift_ms", "qrs_morphology_correlation",
        "qrs_amplitude_retention_percent", "r_peak_success_change_percentage_points",
        "qrs_success_change_percentage_points",
    )
    for dataset in datasets:
        for representation in REPRESENTATIONS:
            subset = [r for r in rows if r["representation"] == representation and (dataset == "ALL" or r["dataset"] == dataset)]
            if not subset:
                continue
            for metric in summary_metrics:
                values = [float(r[metric]) for r in subset if r.get(metric) not in (None, "") and np.isfinite(float(r[metric]))]
                patient_values = _patient_values(subset, metric)
                mean, ci_low, ci_high = _bootstrap_mean(
                    np.asarray(list(patient_values.values()), dtype=np.float64),
                    int(config["bootstrap_seed"]) + sum(ord(c) for c in f"{dataset}|{representation}|{metric}"),
                    int(config["bootstrap_replicates"]), float(config["confidence_level"]),
                )
                summary.append({
                    "dataset": dataset, "representation": representation, "metric": metric,
                    "record_count": len({r["record_id"] for r in subset}),
                    "patient_cluster_count": len(patient_values), "lead_record_value_count": len(values),
                    "median_lead_record_value": _median(values), "patient_macro_mean": mean,
                    "patient_macro_mean_ci_low": ci_low, "patient_macro_mean_ci_high": ci_high,
                    "ci_level": config["confidence_level"], "bootstrap_replicates": config["bootstrap_replicates"],
                })

        for variant in VARIANTS:
            filt = [r for r in rows if r["representation"] == variant and (dataset == "ALL" or r["dataset"] == dataset)]
            raw = [r for r in rows if r["representation"] == "RAW" and (dataset == "ALL" or r["dataset"] == dataset)]
            raw_map = {(r["dataset"], r["record_id"], r["lead"]): r for r in raw}
            patient_diffs: dict[str, dict[tuple[str, str], list[float]]] = {metric: defaultdict(list) for metric in paired_metrics}
            paired_rows = 0
            for current in filt:
                base = raw_map.get((current["dataset"], current["record_id"], current["lead"]))
                if base is None or current.get("filter_failed"):
                    continue
                paired_rows += 1
                cluster = (current["dataset"], current["patient_id"])
                raw_bw, filt_bw = base.get("baseline_wander_rms_mv"), current.get("baseline_wander_rms_mv")
                raw_hf, filt_hf = base.get("high_frequency_rms_mv"), current.get("high_frequency_rms_mv")
                if raw_bw and filt_bw and float(raw_bw) > 0 and float(filt_bw) > 0:
                    patient_diffs["baseline_wander_reduction_db"][cluster].append(20.0 * math.log10(float(raw_bw) / float(filt_bw)))
                if raw_hf and filt_hf and float(raw_hf) > 0 and float(filt_hf) > 0:
                    patient_diffs["high_frequency_band_reduction_db"][cluster].append(20.0 * math.log10(float(raw_hf) / float(filt_hf)))
                if current.get("prd_vs_raw_percent") not in (None, ""):
                    patient_diffs["prd_vs_raw_percent"][cluster].append(float(current["prd_vs_raw_percent"]))
                raw_qrs, filt_qrs = base.get("median_qrs_duration_ms"), current.get("median_qrs_duration_ms")
                if raw_qrs not in (None, "") and filt_qrs not in (None, ""):
                    patient_diffs["qrs_duration_change_ms"][cluster].append(float(filt_qrs) - float(raw_qrs))
                for metric in ("median_abs_r_peak_shift_ms", "qrs_morphology_correlation", "qrs_amplitude_retention_percent"):
                    if current.get(metric) not in (None, ""):
                        patient_diffs[metric][cluster].append(float(current[metric]))
                for metric, current_status, base_status in (
                    ("r_peak_success_change_percentage_points", "r_peak_detection_status", "r_peak_detection_status"),
                    ("qrs_success_change_percentage_points", "qrs_detection_status", "qrs_detection_status"),
                ):
                    if current.get(current_status) and base.get(base_status):
                        patient_diffs[metric][cluster].append(100.0 * (
                            float(current[current_status] == "success") - float(base[base_status] == "success")
                        ))
            for metric in paired_metrics:
                by_cluster = patient_diffs[metric]
                patient_means = np.asarray([np.mean(values) for values in by_cluster.values() if values], dtype=np.float64)
                estimate, ci_low, ci_high = _bootstrap_mean(
                    patient_means,
                    int(config["bootstrap_seed"]) + sum(ord(c) for c in f"paired|{dataset}|{variant}|{metric}"),
                    int(config["bootstrap_replicates"]), float(config["confidence_level"]),
                )
                paired.append({
                    "dataset": dataset, "comparison": f"{variant}_minus_RAW", "metric": metric,
                    "direction": "positive means reduction/increase as indicated by metric name; see report definitions",
                    "paired_record_lead_count": paired_rows, "patient_cluster_count": int(patient_means.size),
                    "patient_macro_mean_difference_or_value": estimate,
                    "ci_low": ci_low, "ci_high": ci_high, "ci_level": config["confidence_level"],
                    "bootstrap_replicates": config["bootstrap_replicates"], "bootstrap_unit": "dataset-scoped patient",
                })
    return summary, paired


def _write_csv(path: Path, fields: tuple[str, ...] | list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot_metric(rows: list[dict[str, Any]], metric: str, output: Path, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    plotted = False
    data, labels = [], []
    for variant in VARIANTS:
        values = [float(row[metric]) for row in rows if row["representation"] == variant and row.get(metric) not in (None, "")]
        if values:
            data.append(values)
            labels.append(variant)
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#7b3340", "alpha": 0.72}, medianprops={"color": "#f2d7d5", "linewidth": 1.8})
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _write_report(path: Path, config: dict[str, Any], selected: list[dict[str, Any]],
                  rows: list[dict[str, Any]], summary: list[dict[str, Any]],
                  paired_summary: list[dict[str, Any]]) -> None:
    records_by_dataset: dict[str, int] = defaultdict(int)
    patients_by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in selected:
        dataset = str(row["dataset"]).upper()
        records_by_dataset[dataset] += 1
        patients_by_dataset[dataset].add(str(row["patient_id"]))
    failures = defaultdict(int)
    for row in rows:
        if row.get("filter_failed") and row["representation"] != "RAW":
            failures[(row["dataset"], row["representation"])] += 1

    lines = [
        "# Evaluasi Kuantitatif Kualitas Sinyal Filter ECG",
        "",
        f"Analisis run: `{path.parent.name}`. Ini adalah pilot paired signal-level; classifier tidak dilatih dan file sumber tidak diubah.",
        "",
        "## Sampel dan protokol",
        "",
        f"Record dipilih hanya dari split `{config['split']}` M4, satu record per dataset-scoped patient, dengan ranking SHA-256 dan seed `{config['seed']}`. Pemilihan tidak menggunakan hasil label/model/filter.",
        "Semua representasi menggunakan window asli 0–10 detik, 12 lead, mV, sampling rate native, dan konfigurasi F0/F1/F2 yang sama seperti `configs/filter_config.yaml`. Perbandingan selalu dipasangkan pada dataset-record-lead yang sama.",
        "Parameter filter: cutoff 0,05–40 Hz; zero-phase forward-backward; odd-reflection padding 3 s; F0 Butterworth orde 4/SOS; F1 Blackman FIR 501 tap/filtfilt; F2 Chebyshev Type II orde 4, stopband attenuation 74 dB/SOS.",
        "",
        "| Dataset | Record | Patient cluster |",
        "|---|---:|---:|",
    ]
    for dataset in ("SHAOXING", "LEIPZIG", "PTB_XL"):
        lines.append(f"| {dataset} | {records_by_dataset[dataset]} | {len(patients_by_dataset[dataset])} |")
    lines.extend([
        "",
        "## Definisi dan interpretasi metrik",
        "",
        "- **Baseline-wander RMS:** RMS komponen periodogram 0,1–0,5 Hz; `baseline_wander_reduction_db = 20 log10(RMS_RAW/RMS_filtered)`. Nilai positif berarti energi pita ini menurun, bukan bukti klinis bahwa sinyal membaik.",
        "- **High-frequency-band RMS:** RMS 40–100 Hz; reduksi ditampilkan sebagai perubahan pita. Komponen ECG juga dapat berada di pita ini, sehingga metrik ini bukan ukuran noise murni.",
        "- **PRD:** `100 × sqrt(sum((filtered − raw)^2) / sum(raw^2))`. PRD mengukur distorsi relatif terhadap raw; nilai lebih kecil hanya berarti lebih dekat ke raw, bukan lebih baik secara klinis.",
        "- **QRS:** deteksi R/QRS dijalankan per lead dengan detector project yang sama. R-peak dipasangkan dalam toleransi yang dikonfigurasi; dihitung pergeseran puncak, korelasi bentuk snippet ±120 ms, retensi amplitudo peak-to-peak ±80 ms, perubahan median durasi QRS, serta tingkat keberhasilan deteksi.",
        "- **SNR absolut tidak diestimasi:** tidak tersedia sinyal bersih/noise-only reference; residual `filtered − raw` tidak dianggap sebagai noise.",
        "- **PR dan QT tidak dihitung:** pipeline belum memiliki delineasi P/T tervalidasi atau anotasi rujukan yang cocok untuk pilot ini. Pengukuran interval tersebut memerlukan algoritme delineasi dan validasi manual/ahli sebelum pelaporan.",
        "",
        "Rata-rata dan CI bootstrap 95% dihitung pada nilai rata-rata pasien (semua lead/record pasien diringkas dahulu), dengan bootstrap berpasangan pada dataset-scoped patient. Hasil ini bersifat eksploratori dan tidak menggantikan validasi klinis atau cohort penuh.",
        "",
        "## Ringkasan hasil kuantitatif",
        "",
        "Nilai berikut adalah rata-rata per patient-cluster untuk filter dibandingkan RAW; CI 95% berasal dari paired bootstrap. PRD menggambarkan perbedaan dari raw, bukan skor kualitas klinis.",
        "",
        "| Filter | Baseline reduction dB (95% CI) | HF-band reduction dB (95% CI) | PRD % (95% CI) | QRS duration Δ ms (95% CI; n pasien) | QRS shape corr (95% CI) | QRS amplitude retention % (95% CI) | Δ QRS success pp (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    pooled = {(row["comparison"], row["metric"]): row for row in paired_summary if row["dataset"] == "ALL"}

    def fmt(metric: str, variant: str, *, include_n: bool = False) -> str:
        item = pooled.get((f"{variant}_minus_RAW", metric))
        if item is None or not np.isfinite(float(item["patient_macro_mean_difference_or_value"])):
            return "NA"
        value = float(item["patient_macro_mean_difference_or_value"])
        low, high = float(item["ci_low"]), float(item["ci_high"])
        result = f"{value:.2f} [{low:.2f}, {high:.2f}]"
        return f"{result}; n={item['patient_cluster_count']}" if include_n else result

    for variant in VARIANTS:
        lines.append("| " + " | ".join([
            variant,
            fmt("baseline_wander_reduction_db", variant),
            fmt("high_frequency_band_reduction_db", variant),
            fmt("prd_vs_raw_percent", variant),
            fmt("qrs_duration_change_ms", variant, include_n=True),
            fmt("qrs_morphology_correlation", variant),
            fmt("qrs_amplitude_retention_percent", variant),
            fmt("qrs_success_change_percentage_points", variant),
        ]) + " |")
    lines.extend([
        "",
        "SNR absolut dan perubahan PR/QT tidak diestimasi. Nilai QRS memakai detector eksploratori project; interpretasikan perubahan durasi bersama jumlah pasien valid dan tingkat keberhasilan deteksi.",
        "",
        "## Filter failure",
        "",
    ])
    if failures:
        lines.append("Ada kegagalan filter; lihat alasan per record-lead di CSV.")
        for (dataset, variant), count in sorted(failures.items()):
            lines.append(f"- {dataset}/{variant}: {count} lead rows")
    else:
        lines.append("Tidak ada kegagalan filter pada sampel pilot.")
    lines.extend([
        "",
        "## Batas klaim",
        "",
        "Hasil tidak cukup untuk menyatakan satu filter paling baik secara diagnostik. Sampel diseimbangkan per dataset dan berasal dari train split; komposisinya tidak mewakili proporsi corpus. Shaoxing menggunakan `record_id` sebagai proxy patient ID, sehingga kemungkinan beberapa rekaman milik pasien yang sama tidak dapat digabungkan.",
        "Interpretasi PR/QT dan preservasi ST/QRS klinis memerlukan referensi anotasi atau review ahli. Jangan menyimpulkan kualitas dari PRD atau pengurangan energi pita frekuensi saja.",
    ])
    path.open("x", encoding="utf-8").write("\n".join(lines) + "\n")


def run(config_path: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    filter_config_path = PROJECT_ROOT / "configs" / "filter_config.yaml"
    filter_config = load_filter_config(filter_config_path)
    manifest = _read_manifest(PROJECT_ROOT / config["split_manifest"], config["split"])
    selected = _select_records(manifest, config)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = PROJECT_ROOT / "paper_support" / "generated_filter_quality" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "analysis_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    sample_fields = ("dataset", "record_id", "patient_id", "patient_id_source", "split", "source_header_path", "selection_rank_sha256")
    sample_rows = []
    metric_rows: list[dict[str, Any]] = []
    filter_failures: list[dict[str, Any]] = []
    for source_row in selected:
        rank = _stable_rank(int(config["seed"]), source_row)
        sample_rows.append({**{field: source_row.get(field, "") for field in sample_fields[:-1]}, "selection_rank_sha256": rank})
        try:
            raw, fs, payload_path = _read_raw_record(source_row, config)
            duration = raw.shape[1] / fs
            if raw.shape[0] != 12:
                raise ValueError(f"unexpected_shape:{raw.shape}")
            processed: dict[str, np.ndarray] = {"RAW": raw}
            failures: dict[str, str] = {}
            for variant in VARIANTS:
                try:
                    processed[variant] = apply_filter_variant(raw, fs, variant, filter_config)
                except Exception as error:
                    failures[variant] = f"{type(error).__name__}:{error}"
                    filter_failures.append({"dataset": source_row["dataset"], "record_id": source_row["record_id"], "variant": variant, "reason": failures[variant]})

            detections: dict[tuple[str, str], dict[str, Any]] = {}
            for representation, matrix in processed.items():
                for index, lead in enumerate(LEAD_ORDER):
                    detections[(representation, lead)] = _detect_waveform_features(matrix[index], fs)
            for representation in REPRESENTATIONS:
                for index, lead in enumerate(LEAD_ORDER):
                    if representation in failures:
                        metric_rows.append(_metric_row(source_row, representation, lead, fs, duration,
                                                       np.empty(0), raw[index], config, detections[("RAW", lead)], failures[representation]))
                    elif representation in processed:
                        metric_rows.append(_metric_row(source_row, representation, lead, fs, duration,
                                                       processed[representation][index], raw[index], config,
                                                       detections[("RAW", lead)]))
            sample_rows[-1]["source_payload_path"] = payload_path.relative_to(PROJECT_ROOT).as_posix()
            sample_rows[-1]["load_status"] = "success"
            sample_rows[-1]["load_reason"] = ""
        except Exception as error:
            reason = f"{type(error).__name__}:{error}"
            sample_rows[-1]["source_payload_path"] = ""
            sample_rows[-1]["load_status"] = "failed"
            sample_rows[-1]["load_reason"] = reason
            for representation in REPRESENTATIONS:
                for lead in LEAD_ORDER:
                    metric_rows.append({
                        "dataset": str(source_row["dataset"]).upper(), "record_id": source_row["record_id"],
                        "patient_id": source_row["patient_id"], "patient_id_source": source_row.get("patient_id_source", ""),
                        "split": source_row["split"], "representation": representation, "lead": lead,
                        "filter_failed": representation != "RAW", "filter_failure_reason": reason,
                    })

    # Build per-record/lead paired metrics after all representations exist.
    by_key = {(row.get("dataset"), row.get("record_id"), row.get("lead"), row.get("representation")): row for row in metric_rows}
    for row in metric_rows:
        if row.get("representation") == "RAW" or row.get("filter_failed"):
            continue
        raw_row = by_key.get((row["dataset"], row["record_id"], row["lead"], "RAW"))
        if raw_row is None:
            continue
        if row.get("median_qrs_duration_ms") not in (None, "") and raw_row.get("median_qrs_duration_ms") not in (None, ""):
            row["qrs_duration_change_ms"] = float(row["median_qrs_duration_ms"]) - float(raw_row["median_qrs_duration_ms"])
        raw_row["qrs_duration_change_ms"] = 0.0 if raw_row.get("median_qrs_duration_ms") not in (None, "") else None
        for source_field, output_field in (("baseline_wander_rms_mv", "baseline_wander_reduction_db"),
                                           ("high_frequency_rms_mv", "high_frequency_band_reduction_db")):
            raw_value, current_value = raw_row.get(source_field), row.get(source_field)
            if raw_value not in (None, "") and current_value not in (None, "") and float(raw_value) > 0 and float(current_value) > 0:
                row[output_field] = 20.0 * math.log10(float(raw_value) / float(current_value))
        raw_row.setdefault("baseline_wander_reduction_db", 0.0 if raw_row.get("baseline_wander_rms_mv") not in (None, "") else None)
        raw_row.setdefault("high_frequency_band_reduction_db", 0.0 if raw_row.get("high_frequency_rms_mv") not in (None, "") else None)

    summary_rows, paired_rows = _summary_outputs(metric_rows, selected, config)
    _write_csv(output_dir / "sample_manifest.csv", list(sample_rows[0].keys()) if sample_rows else list(sample_fields), sample_rows)
    _write_csv(output_dir / "record_lead_metrics.csv", METRIC_FIELDS, metric_rows)
    _write_csv(output_dir / "quality_summary.csv", list(summary_rows[0].keys()), summary_rows)
    _write_csv(output_dir / "paired_filter_differences.csv", list(paired_rows[0].keys()), paired_rows)
    _write_csv(output_dir / "filter_failures.csv", ["dataset", "record_id", "variant", "reason"], filter_failures or [{"dataset": "", "record_id": "", "variant": "", "reason": "none"}])

    for metric, ylabel, title, filename in (
        ("prd_vs_raw_percent", "PRD vs raw (%)", "Relative distortion from raw by filter", "prd_vs_raw.png"),
        ("qrs_duration_change_ms", "QRS duration change vs raw (ms)", "Paired QRS duration change", "qrs_duration_change.png"),
        ("qrs_morphology_correlation", "Correlation", "R-aligned QRS morphology correlation vs raw", "qrs_morphology_correlation.png"),
        ("qrs_amplitude_retention_percent", "QRS amplitude retention (%)", "Paired QRS amplitude retention", "qrs_amplitude_retention.png"),
    ):
        _plot_metric(metric_rows, metric, output_dir / filename, ylabel, title)

    report_path = output_dir / "analysis_report.md"
    _write_report(report_path, config, selected, metric_rows, summary_rows, paired_rows)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "filter_quality_analysis.json")
    args = parser.parse_args()
    output = run(args.config.resolve())
    print(f"Filter quality analysis complete: {output}", flush=True)


if __name__ == "__main__":
    main()

"""Extract exploratory features from original WFDB ECG recordings.

Default: stream a 10-second raw window from every locally available Shaoxing,
Leipzig, and PTB-XL record. Basic amplitude features use unfiltered source
samples converted to mV. Beat features use a separately filtered copy of each lead.
"""

from __future__ import annotations

import argparse
import csv
import concurrent.futures
import gzip
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.preprocessing import (  # noqa: E402
    LEAD_ORDER,
    load_config,
    parse_wfdb_header,
    read_digital_window,
)

DATASETS = ("shaoxing", "leipzig", "ptb_xl")
LEAD_FEATURE_FIELDS = (
    "dataset", "record_id", "lead", "record_valid", "lead_valid", "lead_reason",
    "sampling_rate_hz", "window_duration_seconds", "sample_count", "units",
    "saturation_fraction", "mean_amplitude_mv", "standard_deviation_mv",
    "minimum_amplitude_mv", "maximum_amplitude_mv", "peak_to_peak_amplitude_mv",
    "rms_amplitude_mv",
)
WAVEFORM_FIELDS = (
    "dataset", "record_id", "record_valid", "lead", "lead_valid", "sampling_rate_hz", "window_duration_seconds",
    "r_peak_detection_status", "r_peak_detection_reason", "candidate_count", "r_peak_count",
    "r_peak_sample_indices", "heart_rate_bpm_from_median_rr", "rr_intervals_ms",
    "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms", "qrs_detection_status",
    "qrs_detection_reason", "qrs_valid_beat_count", "qrs_durations_ms", "median_qrs_duration_ms",
    "algorithm",
)
VALIDATION_FIELDS = (
    "dataset", "record_id", "record_valid", "validation_reasons", "sampling_rate_hz",
    "source_duration_seconds", "window_duration_seconds", "window_sample_count",
    "declared_signal_count", "missing_standard_leads", "units_by_standard_lead", "valid_lead_count",
    "nonfinite_value_count", "invalid_lead_count", "source_header", "source_payload",
)
FEATURE_PREVIEW_FIELDS = LEAD_FEATURE_FIELDS + tuple(
    field for field in WAVEFORM_FIELDS if field not in LEAD_FEATURE_FIELDS
)


def _headers(dataset: str) -> list[Path]:
    raw = PROJECT_ROOT / "datasets" / "raw"
    if dataset == "shaoxing":
        root = raw / "shaoxing"
        return sorted(root.rglob("*.hea")) if root.exists() else []
    if dataset == "leipzig":
        root = raw / "leipzig"
        return sorted(root.glob("*.hea")) if root.exists() else []
    root = raw / "ptb_xl" / "records500"
    return sorted(root.rglob("*_hr.hea")) if root.exists() else []


def _to_mv(values: np.ndarray, units: str, gain: float, baseline: int) -> tuple[np.ndarray | None, str | None]:
    unit = units.strip().lower().replace("μ", "µ")
    scale = {"mv": 1.0, "uv": 0.001, "µv": 0.001}.get(unit)
    if scale is None:
        return None, f"unsupported_units:{units or 'unspecified'}"
    result = (values.astype(np.float64) - baseline) / gain * scale
    return result, None


def _lead_features(signal_mv: np.ndarray) -> dict[str, float]:
    values = np.asarray(signal_mv, dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    rms = float(np.sqrt(np.mean(np.square(values))))
    result = {
        "mean_amplitude_mv": mean,
        "standard_deviation_mv": std,
        "minimum_amplitude_mv": minimum,
        "maximum_amplitude_mv": maximum,
        "peak_to_peak_amplitude_mv": maximum - minimum,
        "rms_amplitude_mv": rms,
    }
    # Runtime invariants guard the definition of the reported raw-signal features.
    if not np.isclose(result["peak_to_peak_amplitude_mv"], maximum - minimum, rtol=0, atol=1e-12):
        raise ArithmeticError("peak-to-peak calculation invariant failed")
    if not np.isclose(rms**2, np.mean(np.square(values)), rtol=1e-12, atol=1e-12):
        raise ArithmeticError("RMS calculation invariant failed")
    return result


def _qrs_duration_ms(filtered: np.ndarray, peak_index: int, fs: float) -> float | None:
    lookback = int(round(0.200 * fs))
    before = filtered[max(0, peak_index - lookback) : max(0, peak_index - int(round(0.120 * fs)))]
    if before.size < max(3, int(round(0.020 * fs))):
        return None
    baseline = float(np.median(before))
    radius = int(round(0.090 * fs))
    left_limit = max(0, peak_index - radius)
    right_limit = min(filtered.size - 1, peak_index + radius)
    envelope = np.abs(filtered[left_limit : right_limit + 1] - baseline)
    amplitude = float(np.max(envelope))
    if amplitude <= 0:
        return None
    threshold = 0.15 * amplitude
    hold_samples = max(2, int(round(0.010 * fs)))
    onset = None
    offset = None
    for index in range(peak_index - 1, left_limit - 1, -1):
        if abs(float(filtered[index]) - baseline) <= threshold:
            if onset is None:
                onset = index
            if onset - index + 1 >= hold_samples:
                onset = index + hold_samples
                break
        else:
            onset = None
    for index in range(peak_index + 1, right_limit + 1):
        if abs(float(filtered[index]) - baseline) <= threshold:
            if offset is None:
                offset = index
            if index - offset + 1 >= hold_samples:
                offset = index - hold_samples
                break
        else:
            offset = None
    if onset is None or offset is None or offset <= onset:
        return None
    duration = (offset - onset) * 1000.0 / fs
    return duration if 40.0 <= duration <= 200.0 else None


def _detect_waveform_features(signal_mv: np.ndarray, fs: float) -> dict[str, Any]:
    failed = {
        "r_peak_detection_status": "failed",
        "r_peak_detection_reason": "not_run",
        "candidate_count": 0,
        "r_peak_count": 0,
        "r_peak_sample_indices": "",
        "heart_rate_bpm_from_median_rr": None,
        "rr_intervals_ms": "",
        "mean_rr_ms": None,
        "rr_sdnn_ms": None,
        "rr_rmssd_ms": None,
        "qrs_detection_status": "failed",
        "qrs_detection_reason": "r_peak_detection_failed",
        "qrs_valid_beat_count": 0,
        "qrs_durations_ms": "",
        "median_qrs_duration_ms": None,
        "algorithm": "per-lead; 2nd-order Butterworth 5-20 Hz; squared-derivative 120 ms energy envelope; adaptive threshold; 250 ms refractory; R localization within +/-80 ms; QRS boundary at 15% local R amplitude",
    }
    if signal_mv.size < int(round(2.0 * fs)) or fs / 2 <= 20:
        failed["r_peak_detection_reason"] = "window_too_short_or_nyquist_too_low"
        return failed
    try:
        sos = butter(2, [5.0, 20.0], btype="bandpass", fs=fs, output="sos")
        filtered = sosfiltfilt(sos, np.asarray(signal_mv, dtype=np.float64))
    except (ValueError, FloatingPointError) as error:
        failed["r_peak_detection_reason"] = f"filter_failed:{type(error).__name__}"
        return failed
    if not np.isfinite(filtered).all() or float(np.std(filtered)) < 1e-8:
        failed["r_peak_detection_reason"] = "nonfinite_or_flat_detection_signal"
        return failed

    derivative = np.diff(filtered, prepend=filtered[0])
    integration_n = max(1, int(round(0.120 * fs)))
    energy = np.convolve(np.square(derivative), np.ones(integration_n) / integration_n, mode="same")
    median_energy = float(np.median(energy))
    mad_energy = float(np.median(np.abs(energy - median_energy)))
    p99_energy = float(np.percentile(energy, 99))
    threshold = max(median_energy + 3.0 * 1.4826 * mad_energy, median_energy + 0.20 * (p99_energy - median_energy))
    candidates, _ = find_peaks(energy, height=threshold, distance=max(1, int(round(0.250 * fs))))
    radius = int(round(0.080 * fs))
    peaks: list[int] = []
    for candidate in candidates:
        left = max(0, int(candidate) - radius)
        right = min(filtered.size, int(candidate) + radius + 1)
        peak = left + int(np.argmax(np.abs(filtered[left:right])))
        if peaks and peak - peaks[-1] < int(round(0.250 * fs)):
            if abs(filtered[peak]) > abs(filtered[peaks[-1]]):
                peaks[-1] = peak
        else:
            peaks.append(peak)
    edge_guard = int(round(0.120 * fs))
    peaks = [peak for peak in peaks if edge_guard <= peak < filtered.size - edge_guard]
    if len(peaks) < 3:
        failed["r_peak_detection_reason"] = "fewer_than_three_candidates"
        failed["candidate_count"] = len(peaks)
        return failed

    rr_seconds = np.diff(np.asarray(peaks, dtype=np.float64)) / fs
    physiological = (rr_seconds >= 0.240) & (rr_seconds <= 2.500)
    if physiological.size == 0 or float(np.mean(physiological)) < 0.80:
        failed["r_peak_detection_reason"] = "implausible_or_inconsistent_rr_intervals"
        failed["candidate_count"] = len(peaks)
        return failed
    valid_rr = rr_seconds[physiological]
    rr_ms = valid_rr * 1000.0
    median_rr_s = float(np.median(valid_rr))
    result = {
        **failed,
        "r_peak_detection_status": "success",
        "r_peak_detection_reason": "",
        "candidate_count": len(peaks),
        "r_peak_count": len(peaks),
        "r_peak_sample_indices": ";".join(str(value) for value in peaks),
        "heart_rate_bpm_from_median_rr": 60.0 / median_rr_s,
        "rr_intervals_ms": ";".join(f"{value:.3f}" for value in rr_ms),
        "mean_rr_ms": float(np.mean(rr_ms)),
        "rr_sdnn_ms": float(np.std(rr_ms, ddof=1)) if rr_ms.size >= 2 else None,
        "rr_rmssd_ms": float(np.sqrt(np.mean(np.square(np.diff(rr_ms))))) if rr_ms.size >= 3 else None,
    }

    qrs_durations = [duration for peak in peaks if (duration := _qrs_duration_ms(filtered, peak, fs)) is not None]
    if len(qrs_durations) >= max(2, math.ceil(0.50 * len(peaks))):
        result.update(
            {
                "qrs_detection_status": "success",
                "qrs_detection_reason": "",
                "qrs_valid_beat_count": len(qrs_durations),
                "qrs_durations_ms": ";".join(f"{value:.3f}" for value in qrs_durations),
                "median_qrs_duration_ms": float(np.median(qrs_durations)),
            }
        )
    else:
        result.update(
            {
                "qrs_detection_status": "failed",
                "qrs_detection_reason": "fewer_than_half_of_detected_beats_had_40_to_200_ms_boundaries",
                "qrs_valid_beat_count": len(qrs_durations),
                "qrs_durations_ms": "",
                "median_qrs_duration_ms": None,
            }
        )
    return result


def _csv_writer(path: Path, fieldnames: tuple[str, ...]) -> tuple[TextIO, csv.DictWriter]:
    stream = gzip.open(path, "wt", encoding="utf-8", newline="")
    return stream, csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")


def _extract_record(
    dataset: str,
    header_path: Path,
    config: Any,
    lead_writer: csv.DictWriter,
    waveform_writer: csv.DictWriter,
    preview_rows: list[dict[str, Any]],
    waveform_preview: list[dict[str, Any]],
    counters: dict[str, Any],
) -> dict[str, Any]:
    record_id = header_path.stem.removesuffix("_hr") if dataset == "ptb_xl" else header_path.stem
    validation_reasons: list[str] = []
    invalid_leads = 0
    nonfinite_count = 0
    payload_path: Path | None = None
    try:
        header = parse_wfdb_header(header_path)
        record_id = header.record_id
        fs = header.sampling_rate_hz
        counters["sampling_rates"][dataset][f"{fs:g}"] += 1
        source_duration = header.sample_count / fs
        start = int(round(config.window_start_seconds * fs))
        window_samples = int(round(config.duration_seconds * fs))
        if start + window_samples > header.sample_count:
            raise ValueError(f"record_too_short:{source_duration:.3f}s")

        indexes = {spec.lead_name: index for index, spec in enumerate(header.signals)}
        missing_leads = [lead for lead in LEAD_ORDER if lead not in indexes]
        if missing_leads:
            validation_reasons.append("missing_standard_leads:" + ",".join(missing_leads))
        digital, payload_path = read_digital_window(header_path, header, start, window_samples)
        standard_specs = {lead: header.signals[indexes[lead]] for lead in LEAD_ORDER if lead in indexes}
        lead_signals: dict[str, np.ndarray] = {}
        lead_details: dict[str, dict[str, Any]] = {}
        for lead in LEAD_ORDER:
            if lead not in standard_specs:
                lead_details[lead] = {"valid": False, "reason": "missing_lead", "units": "", "saturation": None}
                invalid_leads += 1
                continue
            spec = standard_specs[lead]
            counters["units"][dataset][spec.units or "unspecified"] += 1
            signal, unit_error = _to_mv(digital[:, indexes[lead]], spec.units, spec.gain, spec.baseline)
            if unit_error:
                lead_details[lead] = {"valid": False, "reason": unit_error, "units": spec.units, "saturation": None}
                validation_reasons.append(f"{lead}:{unit_error}")
                invalid_leads += 1
                continue
            nonfinite = int(signal.size - np.count_nonzero(np.isfinite(signal)))
            nonfinite_count += nonfinite
            if nonfinite:
                lead_details[lead] = {"valid": False, "reason": "nonfinite_values", "units": spec.units, "saturation": None}
                validation_reasons.append(f"{lead}:nonfinite_values")
                invalid_leads += 1
                continue

            bit_depth = 16 if spec.format_token == "16+24" else spec.format_code
            high_rail = (1 << (bit_depth - 1)) - 1
            low_rail = -(1 << (bit_depth - 1))
            raw_channel = digital[:, indexes[lead]]
            saturation_fraction = float(np.mean((raw_channel >= high_rail) | (raw_channel <= low_rail)))
            flat = float(np.std(signal)) < config.flat_std_threshold_mv
            extreme = float(np.max(np.abs(signal))) > config.max_absolute_amplitude_mv
            saturated = saturation_fraction > config.saturation_fraction_threshold
            reason_parts = []
            if flat:
                reason_parts.append("near_flat_signal")
            if extreme:
                reason_parts.append("extreme_amplitude")
            if saturated:
                reason_parts.append("saturation_over_threshold")
            is_valid = not reason_parts
            reason = ";".join(reason_parts)
            lead_details[lead] = {
                "valid": is_valid,
                "reason": reason,
                "units": spec.units,
                "saturation": saturation_fraction,
            }
            if not is_valid:
                validation_reasons.extend(f"{lead}:{item}" for item in reason_parts)
                invalid_leads += 1
                continue
            lead_signals[lead] = signal
            lead_details[lead]["features"] = _lead_features(signal)

        record_valid = not validation_reasons and len(lead_signals) == 12
        for lead in LEAD_ORDER:
            detail = lead_details[lead]
            row = {
                "dataset": dataset,
                "record_id": record_id,
                "lead": lead,
                "record_valid": record_valid,
                "lead_valid": detail["valid"],
                "lead_reason": detail["reason"],
                "sampling_rate_hz": fs,
                "window_duration_seconds": window_samples / fs,
                "sample_count": window_samples,
                "units": "mV" if detail["valid"] else detail["units"],
                "saturation_fraction": detail["saturation"],
                **{field: detail.get("features", {}).get(field) for field in LEAD_FEATURE_FIELDS[11:]},
            }
            lead_writer.writerow(row)
            if detail["valid"] and len(preview_rows) < 10:
                preview_rows.append(row)
        if not record_valid:
            counters["invalid_records"][dataset] += 1
        else:
            counters["valid_records"][dataset] += 1

        preview_keys = {(row["dataset"], row["record_id"], row["lead"]) for row in preview_rows}
        for lead in LEAD_ORDER:
            lead_valid = lead in lead_signals
            if lead_valid:
                waveform = _detect_waveform_features(lead_signals[lead], fs)
            else:
                waveform = _detect_waveform_features(np.array([], dtype=np.float64), fs)
                waveform["r_peak_detection_reason"] = f"lead_invalid_or_missing:{lead_details[lead]['reason']}"
                waveform["qrs_detection_reason"] = "r_peak_detection_failed"
            waveform_row = {
                "dataset": dataset,
                "record_id": record_id,
                "record_valid": record_valid,
                "lead": lead,
                "lead_valid": lead_valid,
                "sampling_rate_hz": fs,
                "window_duration_seconds": window_samples / fs,
                **waveform,
            }
            waveform_writer.writerow(waveform_row)
            counters["r_peak_status"][dataset][waveform["r_peak_detection_status"]] += 1
            counters["qrs_status"][dataset][waveform["qrs_detection_status"]] += 1
            if (dataset, record_id, lead) in preview_keys and len(waveform_preview) < 10:
                waveform_preview.append(waveform_row)

        return {
            "dataset": dataset,
            "record_id": record_id,
            "record_valid": record_valid,
            "validation_reasons": ";".join(dict.fromkeys(validation_reasons)),
            "sampling_rate_hz": fs,
            "source_duration_seconds": source_duration,
            "window_duration_seconds": window_samples / fs,
            "window_sample_count": window_samples,
            "declared_signal_count": header.signal_count,
            "missing_standard_leads": ";".join(missing_leads),
            "units_by_standard_lead": json.dumps({lead: detail["units"] for lead, detail in lead_details.items()}, ensure_ascii=False),
            "nonfinite_value_count": nonfinite_count,
            "invalid_lead_count": invalid_leads,
            "valid_lead_count": len(lead_signals),
            "source_header": header_path.relative_to(PROJECT_ROOT).as_posix(),
            "source_payload": payload_path.relative_to(PROJECT_ROOT).as_posix() if payload_path else "",
        }
    except Exception as error:
        counters["invalid_records"][dataset] += 1
        counters["record_errors"][dataset][f"{type(error).__name__}:{str(error)[:200]}"] += 1
        for lead in LEAD_ORDER:
            lead_writer.writerow(
                {
                    "dataset": dataset,
                    "record_id": record_id,
                    "lead": lead,
                    "record_valid": False,
                    "lead_valid": False,
                    "lead_reason": f"record_error:{type(error).__name__}",
                }
            )
            waveform = _detect_waveform_features(np.array([], dtype=np.float64), 500.0)
            waveform["r_peak_detection_reason"] = f"record_error:{type(error).__name__}"
            waveform["qrs_detection_reason"] = "r_peak_detection_failed"
            waveform_writer.writerow({
                "dataset": dataset,
                "record_id": record_id,
                "record_valid": False,
                "lead": lead,
                "lead_valid": False,
                "sampling_rate_hz": "",
                "window_duration_seconds": "",
                **waveform,
            })
            counters["r_peak_status"][dataset][waveform["r_peak_detection_status"]] += 1
            counters["qrs_status"][dataset][waveform["qrs_detection_status"]] += 1
        return {
            "dataset": dataset,
            "record_id": record_id,
            "record_valid": False,
            "validation_reasons": f"{type(error).__name__}:{str(error)[:300]}",
            "sampling_rate_hz": "",
            "source_duration_seconds": "",
            "window_duration_seconds": "",
            "window_sample_count": "",
            "declared_signal_count": "",
            "missing_standard_leads": "",
            "units_by_standard_lead": "",
            "nonfinite_value_count": nonfinite_count,
            "invalid_lead_count": "",
            "valid_lead_count": 0,
            "source_header": header_path.relative_to(PROJECT_ROOT).as_posix(),
            "source_payload": payload_path.relative_to(PROJECT_ROOT).as_posix() if payload_path else "",
        }


def _markdown_table(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[str]:
    if not rows:
        return ["Tidak ada baris untuk ditampilkan."]
    headers = list(fields)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        values = []
        for key in fields:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.6g}"
            elif isinstance(value, str) and value.strip():
                try:
                    value = f"{float(value):.6g}"
                except ValueError:
                    pass
            values.append(str(value).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _combine_preview_rows(
    lead_rows: list[dict[str, Any]], waveform_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join each waveform row to the matching record and lead preview row."""
    waveform_by_record = {
        (row.get("dataset"), row.get("record_id"), row.get("lead")): row for row in waveform_rows
    }
    combined = []
    waveform_fields = FEATURE_PREVIEW_FIELDS[len(LEAD_FEATURE_FIELDS):]
    for lead_row in lead_rows:
        row = dict(lead_row)
        row.update({field: "" for field in waveform_fields})
        waveform = waveform_by_record.get((lead_row.get("dataset"), lead_row.get("record_id"), lead_row.get("lead")))
        if waveform:
            row.update({field: waveform.get(field, "") for field in waveform_fields})
        combined.append(row)
    return combined


def _write_report(output_dir: Path, summary: dict[str, Any], preview_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# BAB III — Exploratory Feature Extraction ECG",
        "",
        "## Sumber dan window analisis",
        "",
        "Seluruh fitur dihitung dari rekaman WFDB asli yang tersedia lokal: Shaoxing, Leipzig, dan PTB-XL records500. Sinyal amplitudo dibaca langsung dari payload, lalu dikonversi ke mV menggunakan gain/baseline header. Untuk konsistensi dengan input model, analisis memakai window 10 detik mulai dari `window_start_seconds`; tidak ada padding atau data sintesis. MIMIC-IV-ECG tidak tersedia lokal.",
        "",
        "Enam fitur amplitudo dihitung pada sinyal sumber tanpa filtering, resampling, atau normalisasi: mean, standar deviasi populasi, minimum, maksimum, peak-to-peak (`max - min`), dan RMS (`sqrt(mean(x^2))`). Fitur dihitung terpisah untuk tiap lead standar.",
        "",
        "## Fitur berbasis gelombang",
        "",
        "R-peak, heart rate, RR, dan QRS dihitung secara independen pada setiap lead standar yang valid. Untuk tiap lead, algoritme membuat salinan sinyal mV, menerapkan Butterworth bandpass orde 2 pada 5–20 Hz, membentuk moving energy dari kuadrat turunan dengan window 120 ms, menentukan kandidat memakai ambang adaptif (median + maksimum dari 3 MAD atau 20% rentang p99), lalu memakai refractory 250 ms dan melokalisasi puncak dalam ±80 ms. Kandidat dalam 120 ms dari tepi window dikeluarkan untuk mengurangi efek transien batas.",
        "",
        "RR adalah selang antar R-peak berurutan. Interval di luar 240–2500 ms dikeluarkan dari ringkasan; deteksi dinyatakan gagal bila kurang dari 80% interval berada dalam rentang itu atau terdeteksi kurang dari tiga puncak. Heart rate dihitung sebagai `60 / median(RR dalam detik)`. Variabilitas RR dilaporkan sebagai SDNN (sample standard deviation) dan RMSSD.",
        "",
        "QRS onset/offset operasional ditentukan dengan menelusuri envelope deviasi dari baseline lokal sampai ±90 ms dari R-peak. Batas diterima ketika envelope turun di bawah 15% amplitudo lokal secara berkelanjutan minimal 10 ms. Durasi per beat hanya diterima dalam rentang 40–200 ms; median QRS dilaporkan bila setidaknya setengah beat (dan minimal dua beat) valid. Jika lead tidak valid atau deteksi gagal, nilai ringkasan dikosongkan dan status serta alasannya dicatat untuk setiap pasangan rekaman-lead.",
        "",
        "## Validasi dan cakupan ekstraksi",
        "",
        f"Total header yang ditemukan: **{summary['records_seen']:,}**; header berhasil diparse: **{summary['records_header_parsed']:,}**; window payload berhasil dimuat: **{summary['raw_windows_loaded']:,}**; rekaman valid struktural/QC: **{summary['valid_records']:,}**; tidak valid: **{summary['invalid_records']:,}**.",
        f"Lead rows valid: **{summary['valid_lead_rows']:,}**; lead rows invalid/tidak tersedia: **{summary['invalid_lead_rows']:,}**; nilai non-finite yang ditemukan: **{summary['nonfinite_value_count']:,}**.",
        f"Deteksi R-peak berhasil pada **{summary['r_peak_success']:,}** pasangan rekaman-lead dan gagal pada **{summary['r_peak_failure']:,}**. Deteksi QRS berhasil pada **{summary['qrs_success']:,}** pasangan rekaman-lead dan gagal pada **{summary['qrs_failure']:,}**.",
        "",
        "Sampling rate dan unit sumber yang dijumpai per dataset (frekuensi header; mV/uV dikonversi ke mV):",
        "",
        "| Dataset | Rekaman | Sampling rate (Hz) | Konsisten | Unit header | Valid | Invalid |",
        "|---|---:|---|---|---|---:|---:|",
    ]
    for dataset in DATASETS:
        data = summary["by_dataset"].get(dataset, {})
        rates = ", ".join(f"{rate} Hz ({count})" for rate, count in sorted(data.get("sampling_rates_hz", {}).items(), key=lambda item: float(item[0]))) or "—"
        units = ", ".join(f"{unit} ({count})" for unit, count in sorted(data.get("source_units", {}).items())) or "—"
        lines.append(
            f"| {dataset} | {data.get('records_seen', 0):,} | {rates} | {data.get('sampling_rate_consistent', False)} | {units} | "
            f"{data.get('valid_records', 0):,} | {data.get('invalid_records', 0):,} |"
        )
    lines += ["", "Ringkasan alasan rekaman/lead invalid:", "", "| Dataset | Alasan validasi | Jumlah kemunculan |", "|---|---|---:|"]
    any_reasons = False
    for dataset in DATASETS:
        for reason, count in sorted(summary["by_dataset"].get(dataset, {}).get("validation_reason_counts", {}).items()):
            lines.append(f"| {dataset} | `{reason}` | {count:,} |")
            any_reasons = True
    if not any_reasons:
        lines.append("| — | Tidak ada alasan invalid pada rekaman yang diproses | 0 |")
    lines += [
        "",
        "Status deteksi per lead (jumlah adalah pasangan rekaman-lead; mencakup lead tidak valid dan error baca):",
        "",
        "| Dataset | R-peak sukses (lead) | R-peak gagal (lead) | QRS sukses (lead) | QRS gagal (lead) |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        data = summary["by_dataset"].get(dataset, {})
        rpeak = data.get("r_peak_detection", {})
        qrs = data.get("qrs_detection", {})
        lines.append(
            f"| {dataset} | {rpeak.get('success', 0):,} | {rpeak.get('failed', 0):,} | "
            f"{qrs.get('success', 0):,} | {qrs.get('failed', 0):,} |"
        )
    lines += [
        "",
        "## Preview 12 lead rekaman JS00001",
        "",
        "Tabel ini menampilkan 12 lead dari Shaoxing record `JS00001`. Setiap baris menggabungkan fitur amplitudo dan seluruh fitur waveform lead terkait, termasuk status/alasan deteksi serta daftar R-peak, RR, dan durasi QRS. Kolom waveform lengkap tersedia di `feature_preview.csv`; file lengkap untuk seluruh rekaman tersedia pada `features_per_lead.csv.gz` dan `waveform_features.csv.gz`.",
        "",
    ]
    preview_fields = (
        "dataset", "record_id", "lead", "lead_valid", "sampling_rate_hz", "sample_count",
        "mean_amplitude_mv", "standard_deviation_mv", "minimum_amplitude_mv",
        "maximum_amplitude_mv", "peak_to_peak_amplitude_mv", "rms_amplitude_mv",
        "r_peak_detection_status", "r_peak_count", "heart_rate_bpm_from_median_rr",
        "mean_rr_ms", "rr_sdnn_ms", "rr_rmssd_ms", "qrs_detection_status",
        "median_qrs_duration_ms",
    )
    lines += _markdown_table(preview_rows, preview_fields)
    lines += [
        "",
        "## File keluaran dan interpretasi validitas",
        "",
        "- `features_per_lead.csv.gz`: satu baris per rekaman × lead standar; status `lead_valid` mengontrol apakah nilai amplitudo boleh dipakai. Baris invalid tetap ditulis dengan nilai fitur kosong.",
        "- `waveform_features.csv.gz`: satu baris per rekaman × lead standar; ekstraksi dilakukan independen per lead, dengan status R-peak dan QRS terpisah. Nilai metrik yang gagal dikosongkan.",
        "- `record_validation.csv.gz`: alasan rekaman valid/tidak valid, missing lead, durasi, sampling rate, unit, dan jumlah nilai non-finite.",
        "- `feature_preview.csv`: 12 baris untuk 12 lead Shaoxing `JS00001`, berisi fitur amplitudo dan semua kolom fitur waveform.",
        "- `validation_summary.json`: rekap hitungan, penyebab invalid, sampling rate, unit, dan kegagalan deteksi.",
        "",
        "Ini adalah fitur eksploratori untuk karakterisasi dataset, bukan diagnosis klinis. Deteksi puncak/interval perlu validasi manual atau anotasi rujukan sebelum dipakai sebagai ground truth.",
        "",
    ]
    (output_dir / "feature_extraction_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(
    dataset_names: list[str],
    output_dir: Path,
    limit: int | None = None,
    header_start: int = 0,
    header_stop: int | None = None,
) -> dict[str, Any]:
    config = load_config(PROJECT_ROOT / "configs/preprocessing.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    lead_stream, lead_writer = _csv_writer(output_dir / "features_per_lead.csv.gz", LEAD_FEATURE_FIELDS)
    waveform_stream, waveform_writer = _csv_writer(output_dir / "waveform_features.csv.gz", WAVEFORM_FIELDS)
    validation_stream, validation_writer = _csv_writer(output_dir / "record_validation.csv.gz", VALIDATION_FIELDS)
    lead_writer.writeheader()
    waveform_writer.writeheader()
    validation_writer.writeheader()

    counters: dict[str, Any] = {
        "valid_records": Counter(), "invalid_records": Counter(), "sampling_rates": defaultdict(Counter),
        "units": defaultdict(Counter), "r_peak_status": defaultdict(Counter), "qrs_status": defaultdict(Counter),
        "record_errors": defaultdict(Counter),
    }
    preview_rows: list[dict[str, Any]] = []
    waveform_preview: list[dict[str, Any]] = []
    records_seen = 0
    records_header_parsed = 0
    raw_windows_loaded = 0
    valid_lead_rows = 0
    invalid_lead_rows = 0
    valid_lead_rows_by_dataset: Counter[str] = Counter()
    invalid_lead_rows_by_dataset: Counter[str] = Counter()
    nonfinite_value_count = 0
    seen_by_dataset: Counter[str] = Counter()
    windows_loaded_by_dataset: Counter[str] = Counter()
    validation_reason_counts: dict[str, Counter[str]] = defaultdict(Counter)
    rate_counts = defaultdict(Counter)
    unit_counts = defaultdict(Counter)
    record_errors = defaultdict(Counter)
    valid_records = Counter()
    invalid_records = Counter()
    r_peak_status = defaultdict(Counter)
    qrs_status = defaultdict(Counter)
    try:
        for dataset in dataset_names:
            all_headers = _headers(dataset)
            headers = all_headers[header_start:header_stop]
            if limit is not None:
                headers = headers[:limit]
            seen_by_dataset[dataset] = len(headers)
            for index, header_path in enumerate(headers, start=1):
                records_seen += 1
                before_valid = counters["valid_records"][dataset]
                before_invalid = counters["invalid_records"][dataset]
                row = _extract_record(
                    dataset, header_path, config, lead_writer, waveform_writer,
                    preview_rows, waveform_preview, counters,
                )
                validation_writer.writerow(row)
                records_header_parsed += int(bool(row["sampling_rate_hz"]))
                raw_windows_loaded += int(bool(row["source_payload"]))
                windows_loaded_by_dataset[dataset] += int(bool(row["source_payload"]))
                nonfinite_value_count += int(row["nonfinite_value_count"] or 0)
                for reason in filter(None, str(row["validation_reasons"]).split(";")):
                    validation_reason_counts[dataset][reason] += 1
                if counters["valid_records"][dataset] > before_valid:
                    valid_records[dataset] += 1
                if counters["invalid_records"][dataset] > before_invalid:
                    invalid_records[dataset] += 1
                valid_lead_rows += int(row["valid_lead_count"] or 0)
                invalid_lead_rows += 12 - int(row["valid_lead_count"] or 0)
                valid_lead_rows_by_dataset[dataset] += int(row["valid_lead_count"] or 0)
                invalid_lead_rows_by_dataset[dataset] += 12 - int(row["valid_lead_count"] or 0)
                if index % 1000 == 0:
                    print(f"{dataset}: {index:,}/{len(headers):,} headers", flush=True)
        rate_counts = counters["sampling_rates"]
        unit_counts = counters["units"]
        record_errors = counters["record_errors"]
        r_peak_status = counters["r_peak_status"]
        qrs_status = counters["qrs_status"]
    finally:
        lead_stream.close()
        waveform_stream.close()
        validation_stream.close()

    by_dataset: dict[str, Any] = {}
    for dataset in dataset_names:
        by_dataset[dataset] = {
            "records_seen": seen_by_dataset[dataset],
            "records_header_parsed": sum(rate_counts[dataset].values()),
            "raw_windows_loaded": int(windows_loaded_by_dataset[dataset]),
            "valid_records": int(valid_records[dataset]),
            "invalid_records": int(invalid_records[dataset]),
            "valid_lead_rows": int(valid_lead_rows_by_dataset[dataset]),
            "invalid_lead_rows": int(invalid_lead_rows_by_dataset[dataset]),
            "sampling_rates_hz": dict(rate_counts[dataset]),
            "source_units": dict(unit_counts[dataset]),
            "sampling_rate_consistent": len(rate_counts[dataset]) <= 1,
            "validation_reason_counts": dict(validation_reason_counts[dataset]),
            "record_error_reasons": dict(record_errors[dataset]),
            "r_peak_detection": dict(r_peak_status[dataset]),
            "qrs_detection": dict(qrs_status[dataset]),
        }
    summary = {
        "source": "local original raw WFDB records; no generated or synthetic ECG values",
        "window_start_seconds": config.window_start_seconds,
        "window_duration_seconds": config.duration_seconds,
        "basic_features_from": "raw source signal in mV; no filtering, resampling, or normalization",
        "waveform_features_from": "each valid lead independently; separate copy after 2nd-order Butterworth bandpass 5-20 Hz",
        "record_qc_thresholds": {
            "flat_std_threshold_mv": config.flat_std_threshold_mv,
            "max_absolute_amplitude_mv": config.max_absolute_amplitude_mv,
            "saturation_fraction_threshold": config.saturation_fraction_threshold,
            "complete_standard_leads_required_for_record_valid": True,
            "shorter_than_window": "invalid; no padding",
        },
        "records_seen": records_seen,
        "records_header_parsed": records_header_parsed,
        "raw_windows_loaded": raw_windows_loaded,
        "valid_records": sum(valid_records.values()),
        "invalid_records": sum(invalid_records.values()),
        "valid_lead_rows": valid_lead_rows,
        "invalid_lead_rows": invalid_lead_rows,
        "nonfinite_value_count": nonfinite_value_count,
        "r_peak_success": sum(values["success"] for values in r_peak_status.values()),
        "r_peak_failure": sum(values["failed"] for values in r_peak_status.values()),
        "qrs_success": sum(values["success"] for values in qrs_status.values()),
        "qrs_failure": sum(values["failed"] for values in qrs_status.values()),
        "by_dataset": by_dataset,
        "mimic_iv_ecg": "not_available_locally",
        "features_file": "features_per_lead.csv.gz",
        "waveform_features_file": "waveform_features.csv.gz",
        "record_validation_file": "record_validation.csv.gz",
    }
    (output_dir / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    preview_leads, preview_waveforms = _read_record_preview(output_dir)
    combined_preview = _combine_preview_rows(preview_leads, preview_waveforms)
    with (output_dir / "feature_preview.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FEATURE_PREVIEW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined_preview)
    _write_report(output_dir, summary, combined_preview)
    return summary


def _run_partition(dataset: str, output_dir: str, header_start: int, header_stop: int) -> dict[str, Any]:
    return run([dataset], Path(output_dir), header_start=header_start, header_stop=header_stop)


def _add_counts(target: Counter[str], source: dict[str, int]) -> None:
    target.update({str(key): int(value) for key, value in source.items()})


def _read_preview(path: Path, limit: int, valid_only: bool = False) -> list[dict[str, Any]]:
    result = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if valid_only and row.get("lead_valid", "").lower() != "true":
                continue
            result.append(row)
            if len(result) >= limit:
                break
    return result


def _read_record_preview(output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read every lead and waveform row for Shaoxing JS00001, with first-record fallback."""
    target_key = ("shaoxing", "JS00001")
    fallback_key: tuple[str, str] | None = None
    fallback_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    with gzip.open(output_dir / "features_per_lead.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row.get("dataset", ""), row.get("record_id", ""))
            if fallback_key is None:
                fallback_key = key
            if key == fallback_key:
                fallback_rows.append(row)
            if key == target_key:
                target_rows.append(row)
    lead_rows = target_rows or fallback_rows
    selected_key = target_key if target_rows else fallback_key
    if not selected_key:
        return [], []
    lead_order = {lead: index for index, lead in enumerate(LEAD_ORDER)}
    lead_rows.sort(key=lambda row: lead_order.get(row.get("lead", ""), len(lead_order)))
    waveform_rows = []
    with gzip.open(output_dir / "waveform_features.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("dataset"), row.get("record_id")) == selected_key:
                waveform_rows.append(row)
    waveform_rows.sort(key=lambda row: lead_order.get(row.get("lead", ""), len(lead_order)))
    return lead_rows, waveform_rows


def run_parallel(dataset_names: list[str], output_dir: Path, workers: int) -> dict[str, Any]:
    """Parallelize independent raw records, then merge compressed CSV shards."""

    output_dir.mkdir(parents=True, exist_ok=True)
    partitions: list[tuple[str, int, int, Path]] = []
    with tempfile.TemporaryDirectory(prefix=".feature_shards_", dir=output_dir) as temporary_root:
        temporary_path = Path(temporary_root)
        partition_index = 0
        for dataset in dataset_names:
            total = len(_headers(dataset))
            shard_size = max(1000, math.ceil(total / max(1, workers * 3)))
            if total == 0:
                continue
            for start in range(0, total, shard_size):
                shard_dir = temporary_path / f"part_{partition_index:04d}"
                partitions.append((dataset, start, min(total, start + shard_size), shard_dir))
                partition_index += 1

        completed: dict[tuple[str, int], dict[str, Any]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_run_partition, dataset, str(shard_dir), start, stop): (dataset, start, shard_dir)
                for dataset, start, stop, shard_dir in partitions
            }
            for future in concurrent.futures.as_completed(futures):
                dataset, start, _shard_dir = futures[future]
                completed[(dataset, start)] = future.result()

        output_names = ("features_per_lead.csv.gz", "waveform_features.csv.gz", "record_validation.csv.gz")
        dataset_order = {dataset: index for index, dataset in enumerate(dataset_names)}
        ordered_parts = sorted(partitions, key=lambda item: (dataset_order[item[0]], item[1]))
        for filename in output_names:
            with gzip.open(output_dir / filename, "wt", encoding="utf-8", newline="") as destination:
                wrote_header = False
                for _dataset, _start, _stop, shard_dir in ordered_parts:
                    shard_path = shard_dir / filename
                    with gzip.open(shard_path, "rt", encoding="utf-8", newline="") as source:
                        for line_number, line in enumerate(source):
                            if line_number == 0 and wrote_header:
                                continue
                            destination.write(line)
                        wrote_header = True

        by_dataset: dict[str, dict[str, Any]] = {
            dataset: {
                "records_seen": 0,
                "records_header_parsed": 0,
                "raw_windows_loaded": 0,
                "valid_records": 0,
                "invalid_records": 0,
                "valid_lead_rows": 0,
                "invalid_lead_rows": 0,
                "sampling_rates_hz": Counter(),
                "source_units": Counter(),
                "sampling_rate_consistent": True,
                "validation_reason_counts": Counter(),
                "record_error_reasons": Counter(),
                "r_peak_detection": Counter(),
                "qrs_detection": Counter(),
            }
            for dataset in dataset_names
        }
        for (dataset, _start), partial in completed.items():
            target = by_dataset[dataset]
            source = partial["by_dataset"][dataset]
            for field in ("records_seen", "records_header_parsed", "raw_windows_loaded", "valid_records", "invalid_records", "valid_lead_rows", "invalid_lead_rows"):
                target[field] += int(source[field])
            for field in ("sampling_rates_hz", "source_units", "validation_reason_counts", "record_error_reasons", "r_peak_detection", "qrs_detection"):
                _add_counts(target[field], source[field])
        for data in by_dataset.values():
            data["sampling_rate_consistent"] = len(data["sampling_rates_hz"]) <= 1
            for field in ("sampling_rates_hz", "source_units", "validation_reason_counts", "record_error_reasons", "r_peak_detection", "qrs_detection"):
                data[field] = dict(data[field])

        preview_rows, waveform_preview = _read_record_preview(output_dir)
        summary = {
            "source": "local original raw WFDB records; no generated or synthetic ECG values",
            "window_start_seconds": load_config(PROJECT_ROOT / "configs/preprocessing.json").window_start_seconds,
            "window_duration_seconds": load_config(PROJECT_ROOT / "configs/preprocessing.json").duration_seconds,
            "basic_features_from": "raw source signal in mV; no filtering, resampling, or normalization",
            "waveform_features_from": "each valid lead independently; separate copy after 2nd-order Butterworth bandpass 5-20 Hz",
            "record_qc_thresholds": {
                "flat_std_threshold_mv": load_config(PROJECT_ROOT / "configs/preprocessing.json").flat_std_threshold_mv,
                "max_absolute_amplitude_mv": load_config(PROJECT_ROOT / "configs/preprocessing.json").max_absolute_amplitude_mv,
                "saturation_fraction_threshold": load_config(PROJECT_ROOT / "configs/preprocessing.json").saturation_fraction_threshold,
                "complete_standard_leads_required_for_record_valid": True,
                "shorter_than_window": "invalid; no padding",
            },
            "records_seen": sum(item["records_seen"] for item in by_dataset.values()),
            "records_header_parsed": sum(item["records_header_parsed"] for item in by_dataset.values()),
            "raw_windows_loaded": sum(item["raw_windows_loaded"] for item in by_dataset.values()),
            "valid_records": sum(item["valid_records"] for item in by_dataset.values()),
            "invalid_records": sum(item["invalid_records"] for item in by_dataset.values()),
            "valid_lead_rows": sum(item["valid_lead_rows"] for item in by_dataset.values()),
            "invalid_lead_rows": sum(item["invalid_lead_rows"] for item in by_dataset.values()),
            "nonfinite_value_count": sum(partial["nonfinite_value_count"] for partial in completed.values()),
            "r_peak_success": sum(item["r_peak_detection"].get("success", 0) for item in by_dataset.values()),
            "r_peak_failure": sum(item["r_peak_detection"].get("failed", 0) for item in by_dataset.values()),
            "qrs_success": sum(item["qrs_detection"].get("success", 0) for item in by_dataset.values()),
            "qrs_failure": sum(item["qrs_detection"].get("failed", 0) for item in by_dataset.values()),
            "by_dataset": by_dataset,
            "mimic_iv_ecg": "not_available_locally",
            "features_file": "features_per_lead.csv.gz",
            "waveform_features_file": "waveform_features.csv.gz",
            "record_validation_file": "record_validation.csv.gz",
            "workers": workers,
        }
        (output_dir / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        combined_preview = _combine_preview_rows(preview_rows, waveform_preview)
        with (output_dir / "feature_preview.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FEATURE_PREVIEW_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(combined_preview)
        _write_report(output_dir, summary, combined_preview)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N headers per selected dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support/generated_feature_extraction_all_leads")
    parser.add_argument("--workers", type=int, default=8, help="Worker processes for full-corpus extraction")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir = output_dir.resolve()
    summary = run(datasets, output_dir, args.limit) if args.limit is not None or args.workers == 1 else run_parallel(datasets, output_dir, args.workers)
    print(json.dumps({key: summary[key] for key in ("records_seen", "valid_records", "invalid_records", "r_peak_success", "qrs_success")}, indent=2))
    print(f"Report: {(output_dir / 'feature_extraction_report.md').relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

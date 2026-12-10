"""Run a deterministic raw/F0/F1/F2 signal-level pilot on fixed real records."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.preprocessing import LEAD_ORDER  # noqa: E402
from preprocessing.filters import FilterError, apply_filter_variant, load_filter_config  # noqa: E402
from scripts.compare_ecg_filtering import EXAMPLES, RAW_FIGURES, _example_label, _load_comparison  # noqa: E402
from scripts.extract_ecg_features import _detect_waveform_features  # noqa: E402


VARIANT_COLORS = {"F0": "#146c94", "F1": "#805ad5", "F2": "#d97706"}
VARIANT_FILES = {"F0": "butterworth_pilot", "F1": "blackman", "F2": "chebyshev2"}
SUMMARY_FIELDS = (
    "dataset", "record_id", "representation", "lead", "sampling_rate_hz", "duration_seconds",
    "units", "mean_amplitude_mv", "standard_deviation_mv", "minimum_amplitude_mv",
    "maximum_amplitude_mv", "peak_to_peak_amplitude_mv", "rms_amplitude_mv",
    "r_peak_detection_status", "r_peak_detection_reason", "r_peak_count",
    "heart_rate_bpm_from_median_rr", "rr_sdnn_ms", "rr_rmssd_ms",
    "qrs_detection_status", "qrs_detection_reason", "qrs_valid_beat_count", "median_qrs_duration_ms",
    "filter_failure", "filter_failure_reason", "edge_change_ratio",
)


def _signal_metrics(signal: np.ndarray) -> dict[str, float]:
    return {
        "mean_amplitude_mv": float(np.mean(signal)),
        "standard_deviation_mv": float(np.std(signal, ddof=0)),
        "minimum_amplitude_mv": float(np.min(signal)),
        "maximum_amplitude_mv": float(np.max(signal)),
        "peak_to_peak_amplitude_mv": float(np.max(signal) - np.min(signal)),
        "rms_amplitude_mv": float(np.sqrt(np.mean(np.square(signal)))),
    }


def _edge_change_ratio(raw: np.ndarray, filtered: np.ndarray, sampling_rate_hz: float, edge_seconds: float) -> float:
    edge_samples = int(round(edge_seconds * sampling_rate_hz))
    if edge_samples <= 0 or 2 * edge_samples >= raw.shape[-1]:
        raise FilterError("edge comparison interval is not supported by this window")
    change = filtered - raw
    edge = np.concatenate((change[:edge_samples], change[-edge_samples:]))
    interior = change[edge_samples:-edge_samples]
    edge_rms = float(np.sqrt(np.mean(np.square(edge))))
    interior_rms = float(np.sqrt(np.mean(np.square(interior))))
    return edge_rms / max(interior_rms, np.finfo(np.float64).eps)


def _plot_comparison(
    dataset: str,
    record_id: str,
    raw: np.ndarray,
    filtered: np.ndarray,
    sampling_rate_hz: float,
    variant: str,
    label: str,
    output_dir: Path,
    parameters: str,
) -> Path:
    times = np.arange(raw.shape[1]) / sampling_rate_hz
    fig, axes = plt.subplots(12, 1, figsize=(15, 20), sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(times, raw[index], color="#9aa0a6", linewidth=0.65, alpha=0.8, label="Raw")
        axis.plot(times, filtered[index], color=VARIANT_COLORS[variant], linewidth=0.8, label=variant)
        axis.set_ylabel(f"{LEAD_ORDER[index]}\n(mV)", rotation=0, labelpad=30, va="center")
        axis.grid(True, color="#d9e1f2", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    axes[-1].set_xlabel("Waktu (detik)")
    fig.suptitle(
        f"{dataset.upper()} | record {record_id} | raw vs {variant}, {sampling_rate_hz:g} Hz\n"
        f"{parameters} | Label sumber: {label[:120]}",
        fontsize=12,
        y=0.998,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.973))
    name = f"{VARIANT_FILES[variant]}_comparison_{dataset}_{record_id}.png"
    path = output_dir / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _filter_parameter_text(variant: str, config: dict[str, Any], sampling_rate_hz: float) -> str:
    shared = config["shared"]
    spec = config["filters"][variant]
    padlen = int(round(shared["edge_handling"]["pad_duration_seconds"] * sampling_rate_hz))
    if variant == "F0":
        return f"Butterworth order={spec['order']}, cutoff={shared['low_cutoff_hz']}–{shared['high_cutoff_hz']} Hz, odd pad={padlen}"
    if variant == "F1":
        return f"Blackman FIR taps={spec['numtaps']}, cutoff={shared['low_cutoff_hz']}–{shared['high_cutoff_hz']} Hz, odd pad={padlen}"
    return (
        f"Chebyshev II order={spec['order']}, Rs={spec['stopband_attenuation_db']} dB, "
        f"cutoff={shared['low_cutoff_hz']}–{shared['high_cutoff_hz']} Hz, odd pad={padlen}"
    )


def run_pilot(config_path: Path, output_dir: Path, report_dir: Path) -> list[dict[str, Any]]:
    config = load_filter_config(config_path)
    pilot = config["pilot"]
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    record_results: list[dict[str, Any]] = []
    for record in pilot["records"]:
        dataset = record["dataset"]
        if dataset not in EXAMPLES:
            raise FilterError(f"pilot dataset {dataset!r} has no configured raw loader")
        # This loader reads the original header/payload and returns raw mV plus the fixed source metadata.
        # Its legacy Butterworth result is ignored; F0/F1/F2 below all use this same raw array.
        from ecg_classifier.preprocessing import PreprocessingConfig

        default_config = PreprocessingConfig(
            target_sampling_rate_hz=500,
            duration_seconds=float(pilot["duration_seconds"]),
            filter_enabled=True,
            highpass_hz=float(config["shared"]["low_cutoff_hz"]),
            lowpass_hz=float(config["shared"]["high_cutoff_hz"]),
            normalization="none",
        )
        example = _load_comparison(dataset, default_config)
        if example["record_id"] != record["record_id"]:
            raise FilterError(
                f"pilot record mismatch for {dataset}: expected {record['record_id']}, got {example['record_id']}"
            )
        raw = np.array(example["raw_mv"], dtype=np.float64, copy=True)
        fs = float(example["sampling_rate_hz"])
        if raw.shape[0] != 12 or raw.shape[1] < 2 or not np.isfinite(raw).all():
            raise FilterError(f"invalid raw ECG input for {dataset}/{example['record_id']}: {raw.shape}")
        representations: dict[str, np.ndarray] = {"RAW": raw}
        failures: dict[str, str] = {}
        for variant in ("F0", "F1", "F2"):
            try:
                representations[variant] = apply_filter_variant(raw, fs, variant, config)
            except FilterError as error:
                failures[variant] = str(error)

        figure_paths = {}
        for variant in ("F0", "F1", "F2"):
            if variant in representations:
                figure_paths[variant] = _plot_comparison(
                    dataset,
                    example["record_id"],
                    raw,
                    representations[variant],
                    fs,
                    variant,
                    example["label"],
                    output_dir,
                    _filter_parameter_text(variant, config, fs),
                )

        for representation, matrix in representations.items():
            edge_seconds = float(pilot["edge_change_measure_seconds"])
            for lead_index, lead in enumerate(LEAD_ORDER):
                values = matrix[lead_index]
                detect = _detect_waveform_features(values, fs)
                edge_ratio = ""
                if representation != "RAW":
                    edge_ratio = _edge_change_ratio(raw[lead_index], values, fs, edge_seconds)
                row = {
                    "dataset": dataset,
                    "record_id": example["record_id"],
                    "representation": representation,
                    "lead": lead,
                    "sampling_rate_hz": fs,
                    "duration_seconds": raw.shape[1] / fs,
                    "units": "mV",
                    **_signal_metrics(values),
                    "r_peak_detection_status": detect["r_peak_detection_status"],
                    "r_peak_detection_reason": detect["r_peak_detection_reason"],
                    "r_peak_count": detect["r_peak_count"] if detect["r_peak_detection_status"] == "success" else "",
                    "heart_rate_bpm_from_median_rr": detect["heart_rate_bpm_from_median_rr"],
                    "rr_sdnn_ms": detect["rr_sdnn_ms"],
                    "rr_rmssd_ms": detect["rr_rmssd_ms"],
                    "qrs_detection_status": detect["qrs_detection_status"],
                    "qrs_detection_reason": detect["qrs_detection_reason"],
                    "qrs_valid_beat_count": detect["qrs_valid_beat_count"],
                    "median_qrs_duration_ms": detect["median_qrs_duration_ms"],
                    "filter_failure": False,
                    "filter_failure_reason": "",
                    "edge_change_ratio": edge_ratio,
                }
                rows.append(row)
        for variant, reason in failures.items():
            for lead in LEAD_ORDER:
                rows.append({
                    "dataset": dataset,
                    "record_id": example["record_id"],
                    "representation": variant,
                    "lead": lead,
                    "sampling_rate_hz": fs,
                    "duration_seconds": raw.shape[1] / fs,
                    "units": "mV",
                    "filter_failure": True,
                    "filter_failure_reason": reason,
                    "r_peak_detection_status": "not_run_filter_failed",
                    "qrs_detection_status": "not_run_filter_failed",
                })
        record_results.append({
            "dataset": dataset,
            "record_id": example["record_id"],
            "sampling_rate_hz": fs,
            "duration_seconds": raw.shape[1] / fs,
            "source_label": example["label"],
            "source_header": example["header_path"].relative_to(PROJECT_ROOT).as_posix(),
            "source_payload": example["payload_path"].relative_to(PROJECT_ROOT).as_posix(),
            "raw_shape": list(raw.shape),
            "figures": {variant: path.relative_to(PROJECT_ROOT).as_posix() for variant, path in figure_paths.items()},
            "filter_failures": failures,
        })

    summary_path = report_dir / "filter_comparison_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    _write_markdown_report(config, rows, record_results, report_dir, output_dir)
    return rows


def _write_markdown_report(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    report_dir: Path,
    figure_dir: Path,
) -> None:
    by_representation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_representation[row["representation"]].append(row)
    shared = config["shared"]
    lines = [
        "# Pilot Perbandingan Filter ECG — F0/F1/F2",
        "",
        "## Cakupan dan keputusan konfigurasi",
        "",
        "Pilot memakai tiga contoh yang sudah ditetapkan sebelumnya: Shaoxing `JS00001`, Leipzig `x001`, dan PTB-XL `00001_hr`. Pemilihan lintas-dataset ini ditentukan sebelum membandingkan hasil dan tidak didasarkan pada tampilan filter. Untuk setiap rekaman, semua varian membaca array raw mV yang sama, pada urutan lead I, II, III, aVR, aVL, aVF, V1–V6 dan sampling rate asli header. Tidak ada data raw yang ditulis ulang.",
        "",
        "Angka cutoff, sampling rate per rekaman, zero-phase, metode edge, durasi padding, dan unit dibuat sama untuk F0/F1/F2. Sampling rate aktual mengikuti header (karena file Leipzig adalah 977 Hz; Shaoxing/PTB-XL 500 Hz). Parameter orde, jumlah tap, dan Rs adalah parameter khusus keluarga filter dan tidak dapat disamakan secara matematis; nilainya dinyatakan eksplisit di bawah sebagai kandidat pilot, bukan parameter riset final.",
        "",
        "| Parameter bersama | Nilai yang dipakai persis pada F0, F1, F2 |",
        "|---|---|",
        f"| Cutoff bandpass nominal | {shared['low_cutoff_hz']}–{shared['high_cutoff_hz']} Hz |",
        f"| Sampling rate | Sampling rate asli header; per-record sama untuk ketiga varian |",
        f"| Sampling rate per record | {', '.join(f'{r['dataset']} {r['record_id']}: {r['sampling_rate_hz']:g} Hz' for r in records)} |",
        f"| Zero-phase | {shared['zero_phase']} — {shared['zero_phase_method']} |",
        f"| Edge handling | {shared['edge_handling']['method']}; {shared['edge_handling']['pad_duration_seconds']} s padding; padlen samples: {', '.join(f'{r['dataset']} {int(round(shared['edge_handling']['pad_duration_seconds'] * r['sampling_rate_hz']))}' for r in records)} |",
        f"| Unit / shape | {shared['signal_units']}; [12, samples] → [12, samples] |",
        "| Posisi pipeline | Filtering sebelum resampling dan normalisasi |",
        "",
        "## Parameter keluarga filter (kandidat pilot, belum final)",
        "",
        "| Varian | Keluarga dan desain | Parameter khusus | Implementasi zero-phase |",
        "|---|---|---|---|",
        f"| F0 | {config['filters']['F0']['name']} | orde {config['filters']['F0']['order']}; SOS | `scipy.signal.sosfiltfilt` |",
        f"| F1 | {config['filters']['F1']['name']} | {config['filters']['F1']['numtaps']} tap (orde FIR {config['filters']['F1']['fir_order']}); window Blackman; sidelobe nominal {config['filters']['F1']['nominal_blackman_sidelobe_attenuation_db']} dB | `scipy.signal.filtfilt` |",
        f"| F2 | {config['filters']['F2']['name']} | orde {config['filters']['F2']['order']}; stopband attenuation Rs={config['filters']['F2']['stopband_attenuation_db']} dB; SOS | `scipy.signal.sosfiltfilt` |",
        "",
        "Implementasi/rumus: F0 memakai prototipe Butterworth dengan respons low-pass prototipe `|H(jΩ)|² = 1 / (1 + (Ω/Ωc)^(2n))`, transformasi bandpass SciPy, dan SOS forward-backward. F1 membentuk koefisien `b[n] = h_ideal[n] · w_Blackman[n]` (501 taps), lalu `filtfilt`; forward-backward memberi respons magnitudo efektif `|H|²`. F2 memakai desain invers-Chebyshev `scipy.signal.cheby2(..., rs=74 dB, output='sos')` lalu `sosfiltfilt`. Fungsi implementasi detail berada di `src/preprocessing/filters.py`.",
        "",
        "## Inspeksi pipeline preprocessing yang sudah ada",
        "",
        "`src/ecg_classifier/preprocessing.py::process_record` membaca window WFDB asli mulai dari `window_start_seconds` (konfigurasi aktif 0 s) dengan durasi 10 s, menyusun lead ke urutan `I, II, III, aVR, aVL, aVF, V1–V6`, memeriksa header, missing lead, satuan, clipping, sinyal flat, amplitudo ekstrem, dan noise. Loader menerima sinyal yang header-nya menyatakan mV dan mengubah ADC menjadi mV menggunakan gain/baseline header.",
        "",
        "Sampling rate sumber pilot: Shaoxing 500 Hz, Leipzig 977 Hz, PTB-XL records500 500 Hz. Pipeline M3 kemudian melakukan resampling polyphase ke 500 Hz dan memotong/memastikan window 10 s menjadi `[12, 5000]`. `configs/preprocessing.json` saat ini mengaktifkan Butterworth bandpass orde 4, 0.05–40 Hz pada sampling rate sumber sebelum resampling, lalu normalisasi fixed-per-lead dari statistik training. Implementasi existing memakai `scipy.signal.sosfiltfilt` dengan padding default SciPy; F0 pilot mempertahankan family/order/cutoff, tetapi memakai padding eksplisit 3 s yang sama dengan F1/F2 agar edge handling per varian terkontrol dan setara.",
        "",
        "Feature extraction dasar membaca amplitudo dari sinyal raw mV. Fitur waveform memakai salinan analisis per lead dengan Butterworth orde 2 5–20 Hz sebagai tahap detektor R/QRS. Skrip filter comparison lama memakai Butterworth M3 dan menghasilkan artefak awal yang tidak ditimpa oleh pilot ini.",
        "",
        "FIR Blackman 501 tap dipilih agar beban komputasi tetap terukur pada window 10 detik. Resolusi transition band frekuensi rendahnya jauh lebih lebar daripada cutoff 0,05 Hz; ini adalah batas penting dari kandidat saat ini, bukan klaim kesetaraan respons. Cutoff pada fungsi desain SciPy juga memiliki konvensi family-specific. Karena itu, band numerik sama tetapi bentuk respons aktual tidak diasumsikan sama.",
        "",
        "## Hasil ringkasan pilot",
        "",
        "Statistik amplitudo di bawah adalah rerata statistik per lead pada tiga rekaman (36 lead-record per representasi). Deteksi denyut dihitung terpisah untuk semua lead menggunakan fungsi detector project yang sama pada setiap representasi; detector membuat salinan analisis Butterworth 5–20 Hz yang tetap untuk deteksi. Status ini eksploratori, bukan anotasi rujukan atau ground truth klinis.",
        "",
        "| Representasi | Mean std (mV) | Mean peak-to-peak (mV) | Mean RMS (mV) | R-peak sukses / gagal rate | QRS sukses / gagal rate | Filter gagal (lead) | Mean edge-change ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for representation in ("RAW", "F0", "F1", "F2"):
        subset = by_representation.get(representation, [])
        valid = [row for row in subset if not row.get("filter_failure")]
        r_success = sum(row.get("r_peak_detection_status") == "success" for row in valid)
        q_success = sum(row.get("qrs_detection_status") == "success" for row in valid)
        r_failure_rate = 100.0 * (1 - r_success / len(valid)) if valid else float("nan")
        q_failure_rate = 100.0 * (1 - q_success / len(valid)) if valid else float("nan")
        edge_values = [float(row["edge_change_ratio"]) for row in valid if row.get("edge_change_ratio") not in ("", None)]
        mean = lambda key: float(np.mean([float(row[key]) for row in valid])) if valid else float("nan")
        edge_summary = f"{float(np.mean(edge_values)):.5g}" if edge_values else "—"
        lines.append(
            f"| {representation} | {mean('standard_deviation_mv'):.5g} | {mean('peak_to_peak_amplitude_mv'):.5g} | "
            f"{mean('rms_amplitude_mv'):.5g} | {r_success}/{len(valid)} ({r_failure_rate:.2f}%) | "
            f"{q_success}/{len(valid)} ({q_failure_rate:.2f}%) | "
            f"{sum(bool(row.get('filter_failure')) for row in subset)} | {edge_summary} |"
        )
    lines += ["", "## Contoh grafik raw vs filtered", ""]
    for record in records:
        ds, rid = record["dataset"], record["record_id"]
        lines += [f"### {ds.upper()} — {rid}", "", f"Raw: {record['sampling_rate_hz']:g} Hz, {record['duration_seconds']:.3f} s, shape `{record['raw_shape']}`; label `{record['source_label']}`.", ""]
        for variant, figure in record["figures"].items():
            # Figures are stored beside the existing raw-versus-Butterworth Chapter III artifacts.
            relative = Path("..") / figure_dir.relative_to(PROJECT_ROOT) / Path(figure).name
            lines += [f"**{variant}**", "", f"![{variant} raw comparison {ds}](<{relative.as_posix()}>)", ""]
    lines += [
        "## Validasi dan interpretasi batas",
        "",
        f"Input dataset/sample dimensions are unchanged by filtering; each successful result is finite and has the original shape. Filtering failures: {sum(bool(row.get('filter_failure')) for row in rows)} lead-variant rows. The CSV contains per-record, per-lead amplitude metrics, R/QRS statuses, failure reasons, and edge-change proxy.",
        "",
        "`edge_change_ratio` is RMS of (filtered − raw) in the first/last 0.5 s divided by the same change in the interior. It measures where the filter changes the waveform more; it is only an edge-sensitivity proxy and does not prove or disprove a physical edge artifact.",
        "",
        "All filters can change baseline and waveform morphology. A 0.05 Hz high-pass and zero-phase forward-backward magnitude response may alter ST segments even though phase delay is removed. The 501-tap Blackman candidate has insufficiently narrow low-frequency transition for a 0.05 Hz design in a 10-second window. Do not claim ST/QRS clinical preservation from these signal-only comparisons. No classifier was trained and no classification improvement was measured.",
        "",
        "## Recommendation",
        "",
        "Use **A — raw 12-lead ECG as the baseline model input**. This project objective specifies raw as primary, and the pilot has no model-level evidence that any filter improves classification. Preserve F0/F1/F2 as separate controlled ablation conditions for a later approved model comparison (option E); do not replace raw with a filtered-only representation.",
        "",
        "## Reproducibility and artifacts",
        "",
        "- Configuration: `configs/filter_config.yaml` (candidate parameters, fixed record list, and selection rule).",
        "- Per-lead summary: `reports/filter_comparison_summary.csv`.",
        "- Filter functions: `src/preprocessing/filters.py`; tests: `tests/test_filters.py`.",
        "- Graphs: `paper_support/generated_data_filtering/` (new variant files; previous Butterworth artifacts remain unchanged).",
        "- Existing M3 default remains Butterworth; this pilot does not change preprocessing config or materialize filtered datasets.",
        "",
    ]
    (report_dir / "filter_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/filter_config.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support/generated_data_filtering")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    report_dir = args.report_dir if args.report_dir.is_absolute() else PROJECT_ROOT / args.report_dir
    rows = run_pilot(args.config, output_dir, report_dir)
    print(f"Pilot summary rows: {len(rows)}")
    print(f"Report: {(report_dir / 'filter_comparison.md').relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

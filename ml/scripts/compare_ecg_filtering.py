"""Create raw-versus-Butterworth ECG comparisons for Chapter III.

Run from the project root with ``python scripts/compare_ecg_filtering.py``.
Only a short window from one representative record per available dataset is
read. Source recordings are never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_classifier.preprocessing import (  # noqa: E402
    LEAD_ORDER,
    PreprocessingConfig,
    _filter_ecg,
    load_config,
    parse_wfdb_header,
    read_digital_window,
)


EXAMPLES = {
    "shaoxing": Path("datasets/raw/shaoxing/WFDBRecords/01/010/JS00001.hea"),
    "leipzig": Path("datasets/raw/leipzig/x001.hea"),
    "ptb_xl": Path("datasets/raw/ptb_xl/records500/00000/00001_hr.hea"),
}
RAW_FIGURES = {
    "shaoxing": "raw_ecg_12lead_shaoxing_JS00001.png",
    "leipzig": "raw_ecg_12lead_leipzig_x001.png",
    "ptb_xl": "raw_ecg_12lead_ptb_xl_00001_hr.png",
}


def _example_label(dataset: str) -> str:
    info_path = PROJECT_ROOT / "paper_support/generated_raw_data/dataset_information.json"
    if not info_path.is_file():
        return "Lihat anotasi sumber"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        return str(info.get("examples", {}).get(dataset, {}).get("source_label", "Lihat anotasi sumber"))
    except (OSError, json.JSONDecodeError):
        return "Lihat anotasi sumber"


def _load_comparison(dataset: str, config: PreprocessingConfig) -> dict[str, Any]:
    header_path = PROJECT_ROOT / EXAMPLES[dataset]
    if not header_path.is_file():
        raise FileNotFoundError(f"Contoh {dataset} tidak ditemukan: {header_path}")
    header = parse_wfdb_header(header_path)
    if config.lowpass_hz >= header.sampling_rate_hz / 2:
        raise ValueError(
            f"lowpass {config.lowpass_hz:g} Hz harus di bawah Nyquist "
            f"({header.sampling_rate_hz / 2:g} Hz) untuk {dataset}"
        )
    indexes = {spec.lead_name: i for i, spec in enumerate(header.signals)}
    missing = [lead for lead in LEAD_ORDER if lead not in indexes]
    if missing:
        raise ValueError(f"Lead ECG standar tidak lengkap pada {header_path}: {missing}")
    ordered_specs = [header.signals[indexes[lead]] for lead in LEAD_ORDER]
    unsupported_units = sorted({spec.units for spec in ordered_specs if spec.units.lower() != "mv"})
    if unsupported_units:
        raise ValueError(f"Satuan amplitudo tidak didukung di {header_path}: {unsupported_units}")

    sample_count = min(header.sample_count, int(round(config.duration_seconds * header.sampling_rate_hz)))
    digital, payload_path = read_digital_window(header_path, header, 0, sample_count)
    digital = digital[:, [indexes[lead] for lead in LEAD_ORDER]]
    raw_mv = np.stack(
        [
            (digital[:, channel].astype(np.float64) - spec.baseline) / spec.gain
            for channel, spec in enumerate(ordered_specs)
        ],
        axis=0,
    )
    filtered_mv = _filter_ecg(raw_mv, header.sampling_rate_hz, config)
    if not np.isfinite(filtered_mv).all():
        raise ValueError(f"Hasil filter berisi nilai non-finite: {header_path}")
    return {
        "dataset": dataset,
        "record_id": header.record_id,
        "header_path": header_path,
        "payload_path": payload_path,
        "sampling_rate_hz": header.sampling_rate_hz,
        "duration_seconds": sample_count / header.sampling_rate_hz,
        "raw_mv": raw_mv,
        "filtered_mv": filtered_mv,
        "label": _example_label(dataset),
    }


def _plot(comparison: dict[str, Any], output_path: Path, config: PreprocessingConfig) -> None:
    raw = comparison["raw_mv"]
    filtered = comparison["filtered_mv"]
    fs = comparison["sampling_rate_hz"]
    times = np.arange(raw.shape[1]) / fs
    figure, axes = plt.subplots(12, 1, figsize=(15, 20), sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(times, raw[index], color="#9aa0a6", linewidth=0.65, alpha=0.75, label="Raw")
        axis.plot(times, filtered[index], color="#146c94", linewidth=0.8, label="Butterworth")
        axis.set_ylabel(f"{LEAD_ORDER[index]}\n(mV)", rotation=0, labelpad=30, va="center")
        axis.grid(True, color="#d9e1f2", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    axes[-1].set_xlabel("Waktu (detik)")
    figure.suptitle(
        f"{comparison['dataset'].upper()} | record {comparison['record_id']} | "
        f"raw vs Butterworth, {fs:g} Hz\n"
        f"Bandpass orde {config.filter_order}: {config.highpass_hz:g}–{config.lowpass_hz:g} Hz | "
        f"Label sumber: {comparison['label'][:140]}",
        fontsize=13,
        y=0.998,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _write_report(results: list[dict[str, Any]], output_dir: Path, config: PreprocessingConfig) -> None:
    report = {
        "title": "BAB III — Perbandingan Filtering ECG",
        "filter": {
            "type": "Butterworth bandpass, second-order sections, forward-backward (zero-phase) filtering",
            "order": config.filter_order,
            "highpass_hz": config.highpass_hz,
            "lowpass_hz": config.lowpass_hz,
            "sampling_rate_policy": "Use sampling rate from each source header; filter before any resampling or normalization",
        },
        "examples": [
            {
                "dataset": item["dataset"],
                "record_id": item["record_id"],
                "sampling_rate_hz": item["sampling_rate_hz"],
                "duration_seconds": item["duration_seconds"],
                "source_label": item["label"],
                "source_header": item["header_path"].relative_to(PROJECT_ROOT).as_posix(),
                "source_payload": item["payload_path"].relative_to(PROJECT_ROOT).as_posix(),
                "figure": f"butterworth_comparison_{item['dataset']}_{item['record_id']}.png",
                "raw_figure": f"../generated_raw_data/{RAW_FIGURES[item['dataset']]}",
                "input_shape_leads_by_samples": list(item["raw_mv"].shape),
            }
            for item in results
        ],
    }
    (output_dir / "filtering_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# BAB III — Hasil Filtering ECG",
        "",
        "Grafik membandingkan segmen awal sinyal raw dengan hasil Butterworth untuk contoh rekaman dari setiap dataset yang tersedia. Sumbu amplitudo dan waktu dibuat sama per rekaman agar keduanya dapat dibandingkan langsung.",
        "",
        "## Konfigurasi filter",
        "",
        f"- Filter: Butterworth bandpass, orde {config.filter_order}.",
        f"- Cutoff: {config.highpass_hz:g}–{config.lowpass_hz:g} Hz.",
        "- Implementasi: second-order sections dengan `sosfiltfilt` (zero-phase / forward-backward).",
        "- Sampling rate header asli tiap rekaman digunakan untuk merancang filter. Filtering dilakukan sebelum resampling dan tanpa normalisasi.",
        "- Sinyal raw hanya dikonversi dari hitungan ADC ke mV memakai gain dan baseline di header; berkas sumber tidak diubah.",
        "",
        "## Perbandingan per dataset",
        "",
    ]
    for item in results:
        dataset = item["dataset"]
        image = f"butterworth_comparison_{dataset}_{item['record_id']}.png"
        raw_figure = f"../generated_raw_data/{RAW_FIGURES[dataset]}"
        lines += [
            f"### {dataset.upper()} — {item['record_id']}",
            "",
            f"Sampling rate: {item['sampling_rate_hz']:g} Hz; durasi yang ditampilkan: {item['duration_seconds']:.3f} detik; label sumber: `{item['label']}`.",
            "",
            f"Raw sebelum preprocessing tersedia pada [gambar raw](<{raw_figure}>). Overlay raw (abu-abu) dan hasil Butterworth (biru):",
            "",
            f"![Perbandingan raw dan Butterworth {dataset}](<{image}>)",
            "",
        ]
    lines += [
        "## Interpretasi",
        "",
        "Filter bandpass meredam komponen frekuensi di bawah 0.05 Hz dan di atas 40 Hz. `sosfiltfilt` memproses sinyal maju dan balik sehingga tidak menambahkan pergeseran fase. Plot menunjukkan efek filter pada contoh yang ditampilkan; ini bukan klaim bahwa seluruh rekaman dataset telah diperiksa atau difilter dan disimpan.",
        "",
        "MIMIC-IV-ECG tidak ditampilkan karena dataset tersebut belum tersedia lokal.",
        "",
    ]
    (output_dir / "filtering_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*EXAMPLES, "all"), default="all")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "paper_support/generated_data_filtering",
        help="Direktori output; default berada di paper_support/generated_data_filtering",
    )
    args = parser.parse_args()
    config = load_config(PROJECT_ROOT / "configs/preprocessing.json")
    results = []
    datasets = list(EXAMPLES) if args.dataset == "all" else [args.dataset]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        result = _load_comparison(dataset, config)
        image_path = args.output_dir / f"butterworth_comparison_{dataset}_{result['record_id']}.png"
        _plot(result, image_path, config)
        result["figure_path"] = image_path
        results.append(result)
        print(f"{dataset}: {image_path.relative_to(PROJECT_ROOT).as_posix()}")
    _write_report(results, args.output_dir, config)
    print(f"Report: {(args.output_dir / 'filtering_results.md').relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

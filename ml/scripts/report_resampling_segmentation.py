"""Build BAB III reports for ECG resampling and fixed-window segmentation.

Run from the repository root with ``python scripts/report_resampling_segmentation.py``.
The script reads at most one 10-second source window per selected dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly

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
LABELS = {
    "shaoxing": "AFIB, RBBB, TWC",
    "leipzig": "AVRT",
    "ptb_xl": '{"NORM": 100.0, "LVOLT": 0.0, "SR": 0.0}',
}


def _read_native_window(dataset: str, config: PreprocessingConfig) -> dict[str, Any]:
    header_path = PROJECT_ROOT / EXAMPLES[dataset]
    header = parse_wfdb_header(header_path)
    lead_indexes = {spec.lead_name: index for index, spec in enumerate(header.signals)}
    missing = [lead for lead in LEAD_ORDER if lead not in lead_indexes]
    if missing:
        raise ValueError(f"{dataset} {header.record_id} missing standard leads: {missing}")
    ordered_specs = [header.signals[lead_indexes[lead]] for lead in LEAD_ORDER]
    bad_units = sorted({spec.units for spec in ordered_specs if spec.units.lower() != "mv"})
    if bad_units:
        raise ValueError(f"Unsupported lead units in {header_path}: {bad_units}")

    fs = header.sampling_rate_hz
    start = int(round(config.window_start_seconds * fs))
    source_window_samples = int(round(config.duration_seconds * fs))
    if start + source_window_samples > header.sample_count:
        raise ValueError(
            f"{dataset} {header.record_id} is shorter than the configured "
            f"{config.duration_seconds:g}-second window"
        )
    digital, payload_path = read_digital_window(header_path, header, start, source_window_samples)
    digital = digital[:, [lead_indexes[lead] for lead in LEAD_ORDER]]
    native_mv = np.stack(
        [
            (digital[:, channel].astype(np.float64) - spec.baseline) / spec.gain
            for channel, spec in enumerate(ordered_specs)
        ],
        axis=0,
    )
    if config.filter_enabled:
        native_mv = _filter_ecg(native_mv, fs, config)

    fs_integer = int(round(fs))
    divisor = math.gcd(config.target_sampling_rate_hz, fs_integer)
    up = config.target_sampling_rate_hz // divisor
    down = fs_integer // divisor
    resampled = resample_poly(native_mv, up=up, down=down, axis=1)
    if resampled.shape[1] < config.target_samples:
        raise ValueError(
            f"resampling {dataset}/{header.record_id} produced {resampled.shape[1]} "
            f"samples; expected {config.target_samples}"
        )
    resampled = resampled[:, : config.target_samples]
    return {
        "dataset": dataset,
        "record_id": header.record_id,
        "header_path": header_path,
        "payload_path": payload_path,
        "source_fs_hz": fs,
        "target_fs_hz": config.target_sampling_rate_hz,
        "source_record_samples": header.sample_count,
        "source_record_duration_seconds": header.sample_count / fs,
        "window_start_seconds": config.window_start_seconds,
        "window_end_seconds": config.window_start_seconds + source_window_samples / fs,
        "native_window_samples": source_window_samples,
        "resampled_samples_before_crop": int(resample_poly(native_mv[:1], up=up, down=down, axis=1).shape[1]),
        "output_samples": int(resampled.shape[1]),
        "raw_window_mv": native_mv,
        "resampled_mv": resampled,
        "label": LABELS[dataset],
        "resample_ratio": {"up": up, "down": down},
    }


def _resampling_plot(result: dict[str, Any], output_path: Path) -> None:
    fs_source = result["source_fs_hz"]
    fs_target = result["target_fs_hz"]
    # Show the first 2 seconds of Lead II. Both traces are filtered identically;
    # the plot isolates the sample-grid change caused by resampling.
    duration = min(2.0, result["window_end_seconds"] - result["window_start_seconds"])
    source_count = min(result["raw_window_mv"].shape[1], int(round(duration * fs_source)))
    target_count = min(result["resampled_mv"].shape[1], int(round(duration * fs_target)))
    t_source = np.arange(source_count) / fs_source
    t_target = np.arange(target_count) / fs_target
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(t_source, result["raw_window_mv"][1, :source_count], color="#9aa0a6", linewidth=0.8, label=f"Sebelum resampling ({fs_source:g} Hz)")
    ax.plot(t_target, result["resampled_mv"][1, :target_count], color="#146c94", linewidth=1.0, label=f"Sesudah resampling ({fs_target:g} Hz)")
    ax.set_title(f"{result['dataset'].upper()} | {result['record_id']} | Lead II setelah filtering")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo (mV)")
    ax.grid(True, color="#d9e1f2", linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write_outputs(results: list[dict[str, Any]], output_dir: Path, config: PreprocessingConfig) -> None:
    json_records = []
    for item in results:
        json_records.append(
            {
                key: value
                for key, value in item.items()
                if key not in {"raw_window_mv", "resampled_mv", "header_path", "payload_path"}
            }
            | {
                "source_header": item["header_path"].relative_to(PROJECT_ROOT).as_posix(),
                "source_payload": item["payload_path"].relative_to(PROJECT_ROOT).as_posix(),
                "figure": f"resampling_{item['dataset']}_{item['record_id']}.png",
                "tensor_shape_after_segmentation": [12, config.target_samples],
            }
        )
    report = {
        "target_sampling_rate_hz": config.target_sampling_rate_hz,
        "target_duration_seconds": config.duration_seconds,
        "target_samples": config.target_samples,
        "lead_order": list(LEAD_ORDER),
        "resampling_method": "scipy.signal.resample_poly; ratio reduced by greatest common divisor",
        "filter_applied_before_resampling": config.filter_enabled,
        "examples": json_records,
    }
    (output_dir / "resampling_segmentation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# BAB III — Resampling dan Segmentasi ECG",
        "",
        "Bagian ini menjelaskan harmonisasi sampling rate dan pembentukan input dengan panjang tetap. Data diambil sebagai window 10 detik mulai pada waktu yang ditentukan konfigurasi; filtering M3 diterapkan pada sampling rate sumber sebelum resampling.",
        "",
        "## Resampling",
        "",
        f"Sampling rate target adalah **{config.target_sampling_rate_hz} Hz**. Metode yang digunakan adalah polyphase resampling (`scipy.signal.resample_poly`) dengan rasio up/down yang direduksi menggunakan FPB. Pada durasi tetap {config.duration_seconds:g} detik, jumlah sampel target menjadi {config.target_samples:,} per lead.",
        "",
        "| Dataset / rekaman | Sampling rate sumber | Target | Sampel window sumber | Sampel sesudah resampling | Rasio up/down |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        ratio = item["resample_ratio"]
        lines.append(
            f"| {item['dataset']} / {item['record_id']} | {item['source_fs_hz']:g} Hz | "
            f"{item['target_fs_hz']} Hz | {item['native_window_samples']:,} | "
            f"{item['output_samples']:,} | {ratio['up']}/{ratio['down']} |"
        )
    lines += ["", "Perbandingan grid sampel Lead II setelah filtering (abu-abu: sumber; biru: target):", ""]
    for item in results:
        figure = f"resampling_{item['dataset']}_{item['record_id']}.png"
        lines += [f"### {item['dataset'].upper()} — {item['record_id']}", "", f"![Perbandingan resampling {item['dataset']}](<{figure}>)", ""]

    lines += [
        "## Segmentasi / window 10 detik",
        "",
        "Sesuai konfigurasi M3, satu window sepanjang 10 detik dipilih mulai dari `window_start_seconds`. Rekaman yang lebih panjang hanya membaca window tersebut sehingga tidak seluruh payload dimuat. Rekaman yang lebih pendek dari window yang diminta ditolak, bukan dipad diam-diam. Setelah resampling, tiap contoh memiliki 5.000 sampel per lead dan bentuk tensor **[12, 5000]**.",
        "",
        "| Dataset / rekaman | Durasi rekaman di header | Window yang dipilih | Sampel sumber → sampel output | Bentuk output |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in results:
        lines.append(
            f"| {item['dataset']} / {item['record_id']} | {item['source_record_duration_seconds']:.3f} s | "
            f"{item['window_start_seconds']:.3f}–{item['window_end_seconds']:.3f} s | "
            f"{item['native_window_samples']:,} → {item['output_samples']:,} | `[12, {item['output_samples']}]` |"
        )
    lines += [
        "",
        "MIMIC-IV-ECG tidak ditampilkan karena dataset belum tersedia lokal. Angka dan grafik di atas berasal dari satu contoh rekaman per dataset lokal; ringkasan tidak menyatakan bahwa seluruh corpus telah diproses ulang.",
        "",
    ]
    (output_dir / "resampling_segmentation.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*EXAMPLES, "all"), default="all")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/preprocessing.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support/generated_resampling_segmentation")
    args = parser.parse_args()
    config = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = list(EXAMPLES) if args.dataset == "all" else [args.dataset]
    results = [_read_native_window(dataset, config) for dataset in datasets]
    for item in results:
        _resampling_plot(
            item,
            args.output_dir / f"resampling_{item['dataset']}_{item['record_id']}.png",
        )
    _write_outputs(results, args.output_dir, config)
    print(f"Report: {args.output_dir / 'resampling_segmentation.md'}")


if __name__ == "__main__":
    main()

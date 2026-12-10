"""Fit training-only per-lead normalization stats and create BAB III artifacts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _fit_training_stats(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, int, int]:
    counts = 0
    mean = np.zeros(12, dtype=np.float64)
    m2 = np.zeros(12, dtype=np.float64)
    paths_by_key: dict[tuple[str, str], Path] = {}
    for dataset in sorted({row["dataset"].lower() for row in rows}):
        manifest = PROJECT_ROOT / "datasets" / "processed" / "m3" / dataset / "manifest.jsonl"
        for record in _read_jsonl(manifest):
            paths_by_key[(dataset.upper(), str(record["record_id"]))] = Path(record["signal_path"])

    train_rows = [row for row in rows if row["split"] == "train"]
    records = len(train_rows)
    for row_number, row in enumerate(train_rows, start=1):
        key = (row["dataset"], row["record_id"])
        signal_path = paths_by_key.get(key)
        if signal_path is None or not signal_path.is_file():
            raise FileNotFoundError(f"Processed signal missing for train row {key}: {signal_path}")
        signal = np.asarray(np.load(signal_path, mmap_mode="r"), dtype=np.float64)
        if signal.shape != (12, 5000) or not np.isfinite(signal).all():
            raise ValueError(f"Invalid processed signal {signal_path}: shape={signal.shape}")
        batch_n = signal.shape[1]
        batch_mean = signal.mean(axis=1)
        batch_m2 = np.square(signal - batch_mean[:, None]).sum(axis=1)
        delta = batch_mean - mean
        combined_n = counts + batch_n
        mean += delta * (batch_n / combined_n)
        m2 += batch_m2 + np.square(delta) * (counts * batch_n / combined_n)
        counts = combined_n
        if row_number % 2000 == 0 or row_number == len(train_rows):
            print(f"Fitting training normalization stats: {row_number:,}/{len(train_rows):,} records", flush=True)
    if records == 0 or counts == 0:
        raise ValueError("No training records found in the patient split manifest")
    std = np.sqrt(m2 / counts)
    if np.any(std <= 0):
        raise ValueError("At least one lead has a zero training standard deviation")
    return mean, std, records, counts


def _plot_comparison(dataset: str, row: dict[str, str], signal_path: Path, mean: np.ndarray, std: np.ndarray, output_path: Path) -> dict[str, Any]:
    signal = np.asarray(np.load(signal_path), dtype=np.float64)
    normalized = (signal - mean[:, None]) / std[:, None]
    time = np.arange(signal.shape[1]) / 500.0
    fig, axes = plt.subplots(12, 2, figsize=(14, 21), sharex="col")
    for lead_index, lead in enumerate(LEAD_ORDER):
        axes[lead_index, 0].plot(time, signal[lead_index], color="#536d8a", linewidth=0.7)
        axes[lead_index, 0].set_ylabel(f"{lead}\n(mV)", rotation=0, labelpad=30, va="center")
        axes[lead_index, 1].plot(time, normalized[lead_index], color="#146c94", linewidth=0.7)
        axes[lead_index, 1].set_ylabel(f"{lead}\n(z)", rotation=0, labelpad=30, va="center")
        for axis in axes[lead_index]:
            axis.grid(True, color="#d9e1f2", linewidth=0.45)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_title("Sebelum normalisasi")
    axes[0, 1].set_title("Sesudah normalisasi")
    axes[-1, 0].set_xlabel("Waktu (detik)")
    axes[-1, 1].set_xlabel("Waktu (detik)")
    fig.suptitle(
        f"{dataset} | {row['record_id']} (training) | standardisasi per lead dari statistik training",
        fontsize=13,
        y=0.998,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    lead_stats = []
    for index, lead in enumerate(LEAD_ORDER):
        lead_stats.append(
            {
                "lead": lead,
                "before_mean_mv": float(signal[index].mean()),
                "before_std_mv": float(signal[index].std()),
                "before_min_mv": float(signal[index].min()),
                "before_max_mv": float(signal[index].max()),
                "after_mean_z": float(normalized[index].mean()),
                "after_std_z": float(normalized[index].std()),
                "after_min_z": float(normalized[index].min()),
                "after_max_z": float(normalized[index].max()),
            }
        )
    return {"dataset": dataset, "record_id": row["record_id"], "figure": output_path.name, "lead_statistics": lead_stats}


def _write_candidate_config(mean: np.ndarray, std: np.ndarray, config_path: Path) -> str:
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = json.loads((PROJECT_ROOT / "configs/preprocessing.json").read_text(encoding="utf-8"))
    config["normalization"] = "fixed_per_lead"
    config["normalization_mean_mv"] = [float(value) for value in mean]
    config["normalization_std_mv"] = [float(value) for value in std]
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config_path.relative_to(PROJECT_ROOT).as_posix()


def generate(split_path: Path, output_dir: Path, config_output: Path) -> dict[str, Any]:
    rows = _read_jsonl(split_path)
    split_summary_path = split_path.with_name(f"{split_path.stem}_summary.json")
    split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
    mean, std, train_records, train_samples = _fit_training_stats(rows)
    dataset_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        dataset_counts[row["dataset"].lower()][row["split"]] += 1

    paths_by_key: dict[tuple[str, str], Path] = {}
    for dataset in sorted({row["dataset"].lower() for row in rows}):
        for record in _read_jsonl(PROJECT_ROOT / "datasets" / "processed" / "m3" / dataset / "manifest.jsonl"):
            paths_by_key[(dataset.upper(), str(record["record_id"]))] = Path(record["signal_path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for dataset in sorted({row["dataset"].lower() for row in rows}):
        train_rows = sorted(
            (row for row in rows if row["dataset"].lower() == dataset and row["split"] == "train"),
            key=lambda row: row["record_id"],
        )
        if not train_rows:
            continue
        row = train_rows[0]
        examples.append(
            _plot_comparison(
                dataset.upper(),
                row,
                paths_by_key[(row["dataset"], row["record_id"])],
                mean,
                std,
                output_dir / f"normalization_{dataset}_{row['record_id']}.png",
            )
        )

    candidate_config = _write_candidate_config(mean, std, config_output)
    limitations = []
    if "shaoxing" in dataset_counts:
        limitations.append(
            "Shaoxing patient_id values use the project-owner-directed record_id proxy; they are not an independent source-dataset patient crosswalk."
        )
    limitations.append("Statistics were fitted only from records assigned to train; validation and test were excluded.")
    stats = {
        "method": "fixed_per_lead z-score using training-set mean and population standard deviation",
        "formula": "z[lead, time] = (x_mV[lead, time] - training_mean_mV[lead]) / training_std_mV[lead]",
        "fit_split": split_path.relative_to(PROJECT_ROOT).as_posix(),
        "candidate_preprocessing_config": candidate_config,
        "split_seed": split_summary["seed"],
        "split_ratios": split_summary["ratios"],
        "fit_unit": "each 500 Hz time sample from training records; validation/test records excluded",
        "training_record_count": train_records,
        "training_sample_count_per_lead": train_samples,
        "lead_order": list(LEAD_ORDER),
        "training_mean_mV": [float(value) for value in mean],
        "training_std_mV": [float(value) for value in std],
        "patient_id_sources": {
            row["dataset"].lower(): row.get("patient_id_source", "source_dataset_metadata") for row in rows
        },
        "training_records_by_dataset_and_split": {key: dict(value) for key, value in dataset_counts.items()},
        "excluded_datasets": {},
        "examples": examples,
        "limitations": limitations,
    }
    (output_dir / "normalization_training_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# BAB III — Normalisasi ECG",
        "",
        "## Metode",
        "",
        "Normalisasi yang dipakai adalah standardisasi per lead menggunakan statistik dari data training saja. Untuk setiap lead, semua sampel waktu pada rekaman training digabung untuk menghitung mean dan standard deviation populasi. Validasi dan test tidak digunakan saat fitting.",
        "",
        "Grafik before/after menerapkan statistik tersebut pada contoh M3 yang sudah difilter, di-resample, dan disegmentasi. File `.npy` M3 yang sudah ada tidak ditimpa; konfigurasi aktif dipakai untuk preprocessing run berikutnya.",
        "",
        "`z[lead, time] = (x_mV[lead, time] - mean_training[lead]) / std_training[lead]`",
        "",
        f"Split pasien dibuat deterministik dengan seed **{split_summary['seed']}** dan rasio **{split_summary['ratios']['train']:.0%}/{split_summary['ratios']['validation']:.0%}/{split_summary['ratios']['test']:.0%}**. Fitting mencakup **{train_records:,} rekaman training** dan **{train_samples:,} sampel per lead** dari dataset yang masuk ke split: {', '.join(sorted(dataset_counts))}.",
        "",
        f"Konfigurasi hasil fit training set: `{candidate_config}`. Statistik mencakup seluruh dataset yang disebut di atas.",
        "",
        "## Statistik training per lead",
        "",
        "| Lead | Mean training (mV) | Std training (mV) |",
        "|---|---:|---:|",
    ]
    for index, lead in enumerate(LEAD_ORDER):
        md.append(f"| {lead} | {mean[index]:.8f} | {std[index]:.8f} |")
    md += ["", "## Contoh sebelum dan sesudah", ""]
    for example in examples:
        md += [
            f"### {example['dataset']} — {example['record_id']} (rekaman training)",
            "",
            f"![Sinyal sebelum dan sesudah normalisasi {example['dataset']}](<{example['figure']}>)",
            "",
            "Ringkasan per-lead untuk rekaman contoh (sebelum dalam mV, sesudah dalam z-score):",
            "",
            "| Lead | Mean sebelum | Std sebelum | Min–maks sebelum (mV) | Mean sesudah | Std sesudah | Min–maks sesudah (z) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for item in example["lead_statistics"]:
            md.append(
                f"| {item['lead']} | {item['before_mean_mv']:.4f} | {item['before_std_mv']:.4f} | "
                f"{item['before_min_mv']:.4f}–{item['before_max_mv']:.4f} | {item['after_mean_z']:.4f} | "
                f"{item['after_std_z']:.4f} | {item['after_min_z']:.4f}–{item['after_max_z']:.4f} |"
            )
        md.append("")
    md += [
        "## Cakupan dan batas penggunaan",
        "",
        "Untuk Shaoxing, `patient_id` ditetapkan sama dengan `record_id` yang sudah diparse dari header WFDB berdasarkan instruksi pemilik project. Ini adalah proxy ID pasien sesuai kebijakan project, bukan crosswalk pasien independen dari sumber dataset. Leipzig dan PTB-XL memakai ID pasien dari metadata sumber.",
        "",
        "Normalisasi mengubah satuan amplitudo menjadi z-score; filter, resampling, dan window 10 detik tetap dilakukan lebih dahulu. Plot memperlihatkan skala amplitudo sebelum/sesudah, bukan hasil evaluasi klinis ST.",
        "",
    ]
    (output_dir / "normalization_results.md").write_text("\n".join(md), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "datasets/splits/m3_patient_split_record_id_proxy.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support/generated_normalization_recordid_proxy")
    parser.add_argument(
        "--config-output",
        type=Path,
        default=PROJECT_ROOT / "configs/preprocessing_train_stats_m3_all_recordid_proxy.json",
    )
    args = parser.parse_args()
    stats = generate(args.split, args.output_dir, args.config_output)
    print(f"Fitted per-lead stats from {stats['training_record_count']:,} training records.")
    print(f"Report: {args.output_dir / 'normalization_results.md'}")


if __name__ == "__main__":
    main()

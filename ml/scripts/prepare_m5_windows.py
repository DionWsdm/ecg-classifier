"""Create immutable M5 RAW windows using M4 patient assignments and VT timing."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import wfdb

from ecg_classifier.m5.labels import HEADS, labels_for_m5


PROJECT_ROOT = Path(__file__).resolve().parents[1]
M4_MANIFEST = PROJECT_ROOT / "datasets/splits/m4_baseline_raw_patient_split.jsonl"
OUTPUT_MANIFEST = PROJECT_ROOT / "datasets/splits/m5_raw_training_windows.jsonl.gz"
REPORT = PROJECT_ROOT / "reports/m5_window_label_audit.md"
TARGET_FS = 500
WINDOW_SECONDS = 10.0
LEIPZIG_FS = 977
LEIPZIG_WINDOW_SAMPLES = int(WINDOW_SECONDS * LEIPZIG_FS)


def read_m4_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in M4_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_row(
    base: dict[str, Any],
    segment_id: str,
    window_start_seconds: float,
    labels: dict[str, int],
    label_source: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "dataset": base["dataset"],
        "record_id": base["record_id"],
        "segment_id": segment_id,
        "patient_id": base["patient_id"],
        "patient_id_source": base["patient_id_source"],
        "split": base["split"],
        "source_header_path": base["source_header_path"],
        "source_label_codes": base["source_label_codes"],
        "label_source": label_source,
        "sampling_rate_hz": TARGET_FS,
        "duration_seconds": WINDOW_SECONDS,
        "shape": [12, 5000],
        "lead_order": base["lead_order"],
        "signal_representation": "raw_unfiltered",
        "window_start_seconds": float(window_start_seconds),
        "labels": labels,
        **extra,
    }


def leipzig_vt_windows(base_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for base in base_rows:
        record_id = base["record_id"]
        header = PROJECT_ROOT / base["source_header_path"]
        ann = wfdb.rdann(str(header.with_suffix("")), "atr")
        rhythms = [
            (int(sample), (aux or "").strip().removeprefix("("))
            for sample, symbol, aux in zip(ann.sample, ann.symbol, ann.aux_note)
            if symbol == "+"
        ]
        for index, (episode_start, rhythm) in enumerate(rhythms):
            if rhythm != "VT":
                continue
            episode_end = rhythms[index + 1][0] if index + 1 < len(rhythms) else int(ann.sample[-1])
            full_windows = max(0, (episode_end - episode_start) // LEIPZIG_WINDOW_SAMPLES)
            for window_index in range(full_windows):
                start_sample = episode_start + window_index * LEIPZIG_WINDOW_SAMPLES
                start_seconds = start_sample / LEIPZIG_FS
                labels = {head: -1 for head in HEADS}
                labels["rhythm"] = 4  # Rhythm.VT class index in the M4 schema.
                rows.append(
                    make_row(
                        base,
                        f"{record_id}__vt_{window_index:04d}_{start_sample}",
                        start_seconds,
                        labels,
                        "Leipzig WFDB rhythm interval + (VT); complete 10-second window",
                        source_window_start_sample=start_sample,
                        source_sampling_rate_hz=LEIPZIG_FS,
                        rhythm_episode_end_sample=episode_end,
                    )
                )
    return rows


def build_manifest() -> dict[str, Any]:
    if OUTPUT_MANIFEST.exists() or REPORT.exists():
        raise FileExistsError("M5 window manifest/report exists; refusing to overwrite")
    m4_rows = read_m4_rows()
    rows: list[dict[str, Any]] = []
    norm_conflicts: Counter[str] = Counter()
    for base in m4_rows:
        dataset = base["dataset"]
        if dataset == "LEIPZIG":
            continue
        labels, conflicts = labels_for_m5(base)
        norm_conflicts.update(conflicts)
        rows.append(
            make_row(
                base,
                f"{base['record_id']}__w0000",
                0.0,
                labels,
                base["label_source"],
                source_window_start_sample=0,
                source_sampling_rate_hz=None,
                label_conflicts=conflicts,
            )
        )
    leipzig_rows = [row for row in m4_rows if row["dataset"] == "LEIPZIG"]
    rows.extend(leipzig_vt_windows(leipzig_rows))
    rows.sort(key=lambda row: (row["dataset"], row["record_id"], row["window_start_seconds"]))

    assignments: dict[tuple[str, str], tuple[str, str]] = {}
    labels_by_split: dict[str, dict[str, Counter[int]]] = {
        split: {head: Counter() for head in HEADS} for split in ("train", "validation", "test")
    }
    records_by_split: Counter[str] = Counter()
    patients_by_split: dict[str, set[tuple[str, str]]] = defaultdict(set)
    windows_by_dataset_split: dict[str, Counter[str]] = defaultdict(Counter)
    unique_segments: set[str] = set()
    for row in rows:
        segment_key = f"{row['dataset']}/{row['segment_id']}"
        if segment_key in unique_segments:
            raise ValueError(f"duplicate segment ID: {segment_key}")
        unique_segments.add(segment_key)
        patient_key = (row["dataset"], row["patient_id"])
        prior_split = assignments.setdefault(patient_key, (row["split"], row["patient_id"]))
        if prior_split[0] != row["split"]:
            raise ValueError(f"patient leakage in M5 windows: {patient_key}")
        records_by_split[row["split"]] += 1
        patients_by_split[row["split"]].add(patient_key)
        windows_by_dataset_split[row["dataset"]][row["split"]] += 1
        for head in HEADS:
            labels_by_split[row["split"]][head][int(row["labels"][head])] += 1

    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUTPUT_MANIFEST, "xt", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    md = [
        "# M5 RAW Window and Label Audit", "",
        "M5 uses the M4 patient assignments unchanged. SHAOXING/PTB-XL use the M4 10-second raw-source window; Leipzig contributes only complete 10-second windows fully contained in an annotated `+ (VT` rhythm interval. No M4 file or split assignment is overwritten.", "",
        f"Manifest: `{OUTPUT_MANIFEST.relative_to(PROJECT_ROOT).as_posix()}` ({len(rows):,} windows).", "",
        "## Window counts", "",
        "| Split | Patients | Windows | SHAOXING windows | PTB-XL windows | Leipzig VT windows |", "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        md.append(
            f"| {split} | {len(patients_by_split[split]):,} | {records_by_split[split]:,} | "
            f"{windows_by_dataset_split['SHAOXING'][split]:,} | {windows_by_dataset_split['PTB_XL'][split]:,} | "
            f"{windows_by_dataset_split['LEIPZIG'][split]:,} |"
        )
    md += ["", "Leipzig has no validation VT windows in this fixed patient split. Validation cannot select/tune a VT-specific checkpoint; validation metrics must mark VT unavailable, and test remains sealed until final evaluation.", "", "## Label counts by split", "", "Counts list known target classes followed by UNKNOWN. PTB-XL PVC/PAC are left UNKNOWN per owner instruction; only Shaoxing supplies these target heads. Shaoxing records with source diagnosis codes but no VPB/APB are assigned explicit absent labels per owner instruction. PTB-XL NORM provides absent targets for BBB, AV Block, and ST Elevation unless it conflicts with a direct positive diagnosis, in which case that head stays UNKNOWN.", ""]
    for split in ("train", "validation", "test"):
        md += [f"### {split.title()}", "", "| Head | Class counts | Unknown |", "|---|---|---:|"]
        for head in HEADS:
            counts = labels_by_split[split][head]
            if head == "rhythm":
                names = {0: "NSR", 1: "Sinus tachy", 2: "Sinus brady", 3: "SVT", 4: "VT", 5: "VFib", 6: "AFib"}
            elif head == "bbb":
                names = {0: "None", 1: "RBBB", 2: "LBBB"}
            elif head == "av_block":
                names = {0: "None", 1: "First-degree", 2: "Mobitz-I", 3: "Mobitz-II", 4: "Complete"}
            else:
                names = {0: "Absent", 1: "Present"}
            class_counts = ", ".join(f"{names[index]}: {counts[index]:,}" for index in names)
            md.append(f"| {head} | {class_counts} | {counts[-1]:,} |")
        md.append("")
    md += [
        "## Conflicts and limitations", "",
        f"PTB-XL NORM/direct-positive conflicts retained as UNKNOWN: `{dict(norm_conflicts)}`.",
        "VFib is disabled in `configs/m5_training.json` (class index 5); its output remains present but is excluded from loss and predictions.",
        "The M4 Shaoxing patient ID remains the project-owner-directed record-ID proxy. Leipzig VT windows keep the source patient assignment and split.",
        "PVC/PAC negatives now rely on the explicitly approved completeness assumption for Shaoxing diagnosis codes. PTB-XL and Leipzig do not supply PVC/PAC labels in this M5 manifest.",
        "",
    ]
    REPORT.write_text("\n".join(md), encoding="utf-8")
    return {
        "manifest": OUTPUT_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
        "records": len(rows),
        "windows_by_split": dict(records_by_split),
        "patients_by_split": {key: len(value) for key, value in patients_by_split.items()},
        "windows_by_dataset_split": {key: dict(value) for key, value in windows_by_dataset_split.items()},
        "label_counts": {
            split: {head: dict(counter) for head, counter in heads.items()}
            for split, heads in labels_by_split.items()
        },
        "norm_conflicts": dict(norm_conflicts),
    }


if __name__ == "__main__":
    print(json.dumps(build_manifest(), indent=2))

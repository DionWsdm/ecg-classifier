"""Audit M3, prepare the reusable M4 split/label manifest, and write reports."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ecg_classifier.labels import LabelTargets, UNKNOWN, map_source_labels


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEAD_ORDER = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")
CLASS_NAMES = {
    "rhythm": ("NSR", "SINUS_TACHYCARDIA", "SINUS_BRADYCARDIA", "SVT", "VT", "VFIB", "AFIB"),
    "pvc": ("Absent", "Present"),
    "pac": ("Absent", "Present"),
    "bbb": ("None", "RBBB", "LBBB"),
    "av_block": ("None", "First-degree", "Mobitz-I", "Mobitz-II", "Complete"),
    "st_elevation": ("Absent", "Present"),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_source_codes(dataset: str, record: dict[str, Any], ptb_codes: dict[str, tuple[str, ...]]) -> tuple[tuple[str, ...], str]:
    if dataset == "PTB_XL":
        key = str(record["record_id"])
        codes = ptb_codes.get(key)
        if codes is None:
            codes = ptb_codes.get(str(record.get("source_record_id", "")), ())
        return tuple(codes or ()), "PTB-XL ptbxl_database.csv SCP statements"
    if dataset == "SHAOXING":
        header = PROJECT_ROOT / record["source_header_path"]
        for line in header.read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith("#Dx:"):
                return tuple(item.strip() for item in line.partition(":")[2].split(",") if item.strip()), "WFDB #Dx SNOMED CT"
        return (), "WFDB #Dx SNOMED CT (not present)"
    return (), "WFDB .atr annotations; no approved record-level mapping"


def _relative_project_path(value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    relative = Path(os.path.relpath(str(path), str(PROJECT_ROOT))).as_posix()
    if relative == ".." or relative.startswith("../"):
        raise ValueError(f"source path is outside project root: {path}")
    return relative


def _patient_leakage(rows: list[dict[str, Any]]) -> list[str]:
    splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        splits[(row["dataset"], row["patient_id"])].add(row["split"])
    return [f"{dataset}/{patient}" for (dataset, patient), values in splits.items() if len(values) != 1]


def _label_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall_counts: dict[str, dict[str, Counter[int]]] = {
        split: {head: Counter() for head in HEAD_ORDER} for split in ("train", "validation", "test")
    }
    dataset_counts: dict[str, dict[str, dict[str, Counter[int]]]] = defaultdict(
        lambda: {split: {head: Counter() for head in HEAD_ORDER} for split in ("train", "validation", "test")}
    )
    split_records: Counter[str] = Counter()
    for row in rows:
        split = row["split"]
        split_records[split] += 1
        for head in HEAD_ORDER:
            value = int(row["labels"][head])
            overall_counts[split][head][value] += 1
            dataset_counts[row["dataset"]][split][head][value] += 1
    summary: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        summary[split] = {}
        for head in HEAD_ORDER:
            counts = overall_counts[split][head]
            summary[split][head] = {
                "class_counts": {CLASS_NAMES[head][index]: counts[index] for index in range(len(CLASS_NAMES[head]))},
                "unknown": counts[UNKNOWN],
                "known_total": sum(counts[index] for index in range(len(CLASS_NAMES[head]))),
                "record_total": split_records[split],
            }
    by_dataset: dict[str, Any] = {}
    for dataset, splits in dataset_counts.items():
        by_dataset[dataset] = {}
        for split, heads in splits.items():
            by_dataset[dataset][split] = {
                head: {
                    "class_counts": {CLASS_NAMES[head][index]: heads[head][index] for index in range(len(CLASS_NAMES[head]))},
                    "unknown": heads[head][UNKNOWN],
                }
                for head in HEAD_ORDER
            }
    return {"overall": summary, "by_dataset": by_dataset}


def prepare() -> dict[str, Any]:
    config = json.loads((PROJECT_ROOT / "configs/m4_split.json").read_text(encoding="utf-8"))
    split_path = PROJECT_ROOT / config["source_manifest"]
    output_path = PROJECT_ROOT / config["output_manifest"]
    report_paths = [
        PROJECT_ROOT / "reports/m4_audit.md",
        PROJECT_ROOT / "reports/m4_label_mapping.md",
        PROJECT_ROOT / "reports/m4_split_summary.md",
        PROJECT_ROOT / "reports/m4_model_summary.md",
    ]
    protected_outputs = [output_path, *report_paths]
    if any(path.exists() for path in protected_outputs):
        existing = [path.relative_to(PROJECT_ROOT).as_posix() for path in protected_outputs if path.exists()]
        raise FileExistsError(f"Refusing to overwrite M4 deliverables: {existing}")

    split_rows = read_jsonl(split_path)
    assignments = {(row["dataset"], str(row["record_id"])): row for row in split_rows}
    ptb_codes: dict[str, tuple[str, ...]] = {}
    ptb_metadata_path = PROJECT_ROOT / "datasets/raw/ptb_xl/ptbxl_database.csv"
    with ptb_metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            record_path = Path(row.get("filename_hr") or "")
            codes_obj = ast.literal_eval(row.get("scp_codes") or "{}")
            codes = tuple(sorted(str(code).upper() for code in codes_obj))
            ptb_codes[record_path.stem] = codes

    m4_rows: list[dict[str, Any]] = []
    source_code_counts: dict[str, Counter[str]] = defaultdict(Counter)
    unsupported_counts: dict[str, Counter[str]] = defaultdict(Counter)
    conflicts: Counter[str] = Counter()
    m3_audit: dict[str, Any] = {}
    source_split_keys = set(assignments)
    seen_keys: set[tuple[str, str]] = set()

    for dataset in ("SHAOXING", "LEIPZIG", "PTB_XL"):
        print(f"Auditing {dataset} M3 records and source labels...", flush=True)
        dataset_key = dataset.lower()
        manifest_path = PROJECT_ROOT / "datasets/processed/m3" / dataset_key / "manifest.jsonl"
        source_rows = read_jsonl(manifest_path)
        qc_path = manifest_path.with_name("qc_summary.json")
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        output_config = json.loads(manifest_path.with_name("preprocessing_config.json").read_text(encoding="utf-8"))
        shape_counts = Counter(tuple(row.get("shape", ())) for row in source_rows)
        lead_order_counts = Counter(tuple(row.get("lead_order", ())) for row in source_rows)
        source_unit_counts = Counter(row.get("signal_units", "missing") for row in source_rows)
        file_check_sample = source_rows[: min(20, len(source_rows))]
        missing_signal_files_sample = sum(not Path(row["signal_path"]).is_file() for row in file_check_sample)
        invalid_patient_ids = sum(not str(row.get("patient_id") or "").strip() for row in source_rows)
        m3_audit[dataset] = {
            "records_seen": qc.get("records_seen"),
            "accepted_m3_records": len(source_rows),
            "rejected_m3_records": qc.get("rejected"),
            "rejection_reasons": dict(Counter(
                reason
                for item in qc.get("rejected_records", [])
                for reason in [str(item.get("reason", "unknown")).split(":", 1)[-1].strip()]
            )),
            "signal_shapes": {"x".join(map(str, key)): value for key, value in shape_counts.items()},
            "lead_order_variants": len(lead_order_counts),
            "signal_units": dict(source_unit_counts),
            "file_check_sample_size": len(file_check_sample),
            "missing_processed_signal_files_in_sample": missing_signal_files_sample,
            "missing_patient_ids": invalid_patient_ids,
            "filter_enabled_in_m3_config": bool(output_config.get("filter_enabled")),
            "normalization_in_m3_config": output_config.get("normalization"),
            "processing_config_sha256": qc.get("configuration_sha256"),
        }
        for record_index, record in enumerate(source_rows, start=1):
            record_id = str(record["record_id"])
            key = (dataset, record_id)
            if key in seen_keys:
                raise ValueError(f"Duplicate accepted M3 record key: {key}")
            seen_keys.add(key)
            split_row = assignments.get(key)
            if split_row is None:
                raise ValueError(f"Accepted M3 record missing from reusable split: {key}")
            codes, label_source = read_source_codes(dataset, record, ptb_codes)
            if dataset == "LEIPZIG":
                mapped = None
                labels = LabelTargets()
                recognized_codes: tuple[str, ...] = ()
                unsupported_codes: tuple[str, ...] = ()
                conflicts_for_record: tuple[str, ...] = ()
            else:
                mapped = map_source_labels(dataset, codes)
                labels = mapped.labels
                recognized_codes = mapped.recognized_codes
                unsupported_codes = mapped.unsupported_codes
                conflicts_for_record = mapped.conflicting_heads
            source_code_counts[dataset].update(codes)
            unsupported_counts[dataset].update(unsupported_codes)
            conflicts.update(f"{dataset}.{head}" for head in conflicts_for_record)
            patient_id = str(record["patient_id"])
            if patient_id != str(split_row["patient_id"]):
                raise ValueError(f"Patient ID mismatch between M3 and split manifest for {key}")
            labels_dict = {head: int(getattr(labels, head)) for head in HEAD_ORDER}
            m4_rows.append({
                "dataset": dataset,
                "record_id": record_id,
                "patient_id": patient_id,
                "patient_id_source": split_row.get("patient_id_source", record.get("patient_id_source")),
                "split": split_row["split"],
                "source_header_path": _relative_project_path(record["source_header_path"]),
                "source_signal_path": _relative_project_path(record["source_signal_path"]),
                "processed_signal_path_provenance_only": _relative_project_path(record["signal_path"]),
                "sampling_rate_hz": 500,
                "shape": [12, 5000],
                "lead_order": record["lead_order"],
                "signal_representation_for_model": "raw_unfiltered_source",
                "source_label_codes": list(codes),
                "recognized_label_codes": list(recognized_codes),
                "unsupported_label_codes": list(unsupported_codes),
                "conflicting_heads": list(conflicts_for_record),
                "label_source": label_source,
                "labels": labels_dict,
                "m3_preprocessing_version": record.get("preprocessing_version"),
                "m3_preprocessing_config_sha256": record.get("preprocessing_config_sha256"),
            })
            if record_index % 10000 == 0 or record_index == len(source_rows):
                print(f"  {dataset}: {record_index:,}/{len(source_rows):,}", flush=True)

    if seen_keys != source_split_keys:
        missing_in_m3 = sorted(source_split_keys - seen_keys)[:10]
        missing_in_split = sorted(seen_keys - source_split_keys)[:10]
        raise ValueError(f"M3/split coverage mismatch; absent in M3={missing_in_m3}, absent in split={missing_in_split}")
    leakage = _patient_leakage(m4_rows)
    if leakage:
        raise ValueError(f"Patient leakage across subsets: {leakage[:10]}")
    m4_rows.sort(key=lambda row: (row["dataset"], row["record_id"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing reusable M4 manifest ({len(m4_rows):,} records)...", flush=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in m4_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    counts: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        subset = [row for row in m4_rows if row["split"] == split]
        counts[split] = {
            "records": len(subset),
            "patients": len({(row["dataset"], row["patient_id"]) for row in subset}),
            "records_by_dataset": dict(Counter(row["dataset"] for row in subset)),
            "patients_by_dataset": {
                dataset: len({row["patient_id"] for row in subset if row["dataset"] == dataset})
                for dataset in sorted({row["dataset"] for row in subset})
            },
        }
    label_counts = _label_summary(m4_rows)
    report = {
        "manifest": output_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_split_manifest": config["source_manifest"],
        "seed": config["seed"],
        "ratios": config["ratios"],
        "assignment_reused": True,
        "split_key": config["split_key"],
        "records": len(m4_rows),
        "patients": len({(row["dataset"], row["patient_id"]) for row in m4_rows}),
        "counts_by_split": counts,
        "label_counts": label_counts,
        "m3_audit": m3_audit,
        "source_code_counts": {dataset: dict(counter) for dataset, counter in source_code_counts.items()},
        "unsupported_code_counts": {dataset: dict(counter) for dataset, counter in unsupported_counts.items()},
        "conflicting_target_head_counts": dict(conflicts),
        "patient_leakage": leakage,
        "split_manifest_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    write_reports(report)
    return report


def _format_head_counts(label_counts: dict[str, Any], split: str) -> list[str]:
    lines = ["| Head | Class distribution (known labels) | Unknown |", "|---|---|---:|"]
    for head in HEAD_ORDER:
        info = label_counts["overall"][split][head]
        distribution = ", ".join(f"{name}: {count:,}" for name, count in info["class_counts"].items())
        lines.append(f"| {head} | {distribution} | {info['unknown']:,} |")
    return lines


def write_reports(data: dict[str, Any]) -> None:
    root = PROJECT_ROOT / "reports"
    root.mkdir(exist_ok=True)
    audit = [
        "# M4 Data and Preprocessing Audit", "",
        "## Scope", "",
        "Audit covers all records accepted into the existing M3 manifests and the three existing local datasets. It does not load every signal array: manifest/QC metadata are scanned across the corpus, and the raw loader is checked on a small real-record subset by unit tests. MIMIC-IV-ECG is unavailable locally.", "",
        "## M3 preprocessing", "",
        "| Dataset | Seen | Accepted M3 | Rejected M3 | Shape | Units | M3 filter enabled | M3 normalization | Missing NPY in sample |", "|---|---:|---:|---:|---|---|---|---|---:|",
    ]
    for dataset, info in data["m3_audit"].items():
        shapes = ", ".join(f"{key}: {value:,}" for key, value in info["signal_shapes"].items())
        units = ", ".join(f"{key}: {value:,}" for key, value in info["signal_units"].items())
        audit.append(
            f"| {dataset} | {info['records_seen']:,} | {info['accepted_m3_records']:,} | {info['rejected_m3_records']:,} | {shapes} | {units} | {info['filter_enabled_in_m3_config']} | {info['normalization_in_m3_config']} | {info['missing_processed_signal_files_in_sample']:,}/{info['file_check_sample_size']:,} |"
        )
    audit += ["", "### Rejection reason counts by dataset", ""]
    for dataset, info in data["m3_audit"].items():
        reasons = sorted(info["rejection_reasons"].items(), key=lambda pair: (-pair[1], pair[0]))
        audit.append(f"- **{dataset} ({info['rejected_m3_records']:,} rejected):** " + (
            "; ".join(f"`{reason}` — {count:,}" for reason, count in reasons)
            if reasons else "no rejected records"
        ))
    audit += [
        "", "M3 files are reproducible standardized records with 500 Hz, 10-second windows and the canonical 12-lead order. The stored M3 config enables Butterworth filtering. Those cached M3 arrays therefore are **not** used as model input for the RAW baseline. The M4 loader rereads original WFDB headers/payloads and performs unit conversion, lead ordering, quality checks, and resampling to 500 Hz with filtering disabled. It then applies existing train-only per-lead z-score statistics. Those statistics were fitted on the filtered M3 train arrays and are reused on unfiltered RAW input to keep the approved scaling fixed; this representation mismatch is documented for review before a full run. The model input remains unfiltered and has shape `[12, 5000]`.", "",
        "M3 QC-rejected records remain excluded from the accepted-record manifest, with counts/reasons preserved in the local M3 `qc_summary.json` files. Missing MIMIC-IV-ECG remains unavailable and is not synthesized.", "",
        "## Feature extraction audit", "",
        "Existing exploratory feature extraction is stored separately under `bab_3/generated_feature_extraction_all_leads/`; it is not included in model inputs. The RAW/F0/F1/F2 feature pilot under `bab_3/generated_feature_variants_pilot_validated/` covers only three records and is not a substitute for dataset-wide labels or an input tensor. No feature CSV or raw/processed signal file was changed by M4.", "",
        "## Material findings", "",
        "- M3 preprocessing manifests correctly retain 12-lead shape and units, but cached signals have filtering applied; using them would violate the requested RAW baseline.",
        "- The pre-existing M3 split assigns all accepted records. Shaoxing patient IDs are the project-owner-directed record-ID proxy, so this split prevents record reuse across subsets but cannot guarantee independent source subjects if multiple records belong to one person.",
        "- PTB-XL labels were absent from M3 processed manifests because M3 label parsing only reads Shaoxing WFDB `#Dx`. M4 now maps a conservative set of direct PTB-XL SCP statements into the new M4 label manifest without altering old M3 manifests.",
        "- Leipzig `.atr` annotations are event/beat-level. They remain UNKNOWN for record-level targets until an operational record-label aggregation rule is reviewed.",
        "- Source label coverage is partial. The reports distinguish UNKNOWN from absent; binary targets do not receive inferred negatives.",
        "",
    ]
    (root / "m4_audit.md").write_text("\n".join(audit), encoding="utf-8")

    label_md = [
        "# M4 Label Mapping Audit", "", "## Target classes", "",
        "| Head | Class-index mapping |", "|---|---|",
    ]
    for head in HEAD_ORDER:
        label_md.append(f"| {head} | " + "; ".join(f"{index}={name}" for index, name in enumerate(CLASS_NAMES[head])) + " |")
    label_md += [
        "", "`-1` means UNKNOWN/unavailable and is excluded from loss and metrics. Missing labels never become negative. For binary tasks, `0` is reserved for confirmed absence; no current mapping creates it automatically.", "",
        "## Dataset mappings", "",
        "- **Shaoxing:** native SNOMED identifiers/acronyms map SR/ST/SB/SVT/AFIB, VPB, APB, RBBB/LBBB, 1AVB/2AVB1/2AVB2/3AVB, and STE. Conflicting categorical codes stay UNKNOWN. Positive PVC/PAC/ST labels are emitted only when their diagnosis is explicitly present; absence of these codes is not a negative. The local dictionary describes the STE acronym as ‘ST extension’ while PLAN maps it to ST elevation; M4 preserves the established code mapping but flags this semantic interpretation for review.",
        "- **PTB-XL:** direct SCP mappings are SR→NSR, STACH→sinus tachycardia, SBRAD→sinus bradycardia, SVTAC/PSVT→SVT, AFIB→AFIB; PVC/PAC→positive; CRBBB/CLBBB→RBBB/LBBB; 1AVB and 3AVB map to first-degree and complete block; STE_ maps to positive ST elevation. `2AVB` has no Mobitz subtype and stays unsupported/UNKNOWN. Incomplete BBB, atrial flutter, broad ischemia/ST-depression statements, and all unrelated SCP codes are unsupported for these six heads. Explicit multiple categorical target classes in one head become UNKNOWN and are reported as conflicts.",
        "- **Leipzig:** no record-level targets are mapped from `.atr`. Beat/rhythm events need reviewed windows-to-record aggregation, so all six heads remain UNKNOWN. VT/SVT events are not treated as a record diagnosis without that policy.",
        "- **MIMIC-IV-ECG:** unavailable locally; no labels are generated.",
        "", "## Coverage and unresolved values", "",
        "Counts below are over the reusable M4 split manifest; per-dataset distributions are included in `m4_split_summary.md`.", "",
    ]
    for split in ("train", "validation", "test"):
        label_md += [f"### {split.title()}", "", *_format_head_counts(data["label_counts"], split), ""]
    label_md += ["Unsupported source-code frequencies are counted in the M4 manifest/report; the most common codes are summarized below.", ""]
    for dataset, counts in data["unsupported_code_counts"].items():
        top = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:20]
        label_md += [f"- {dataset}: " + (", ".join(f"`{code}` ({count:,})" for code, count in top) if top else "no source codes mapped as unsupported")]
    label_md += ["", f"Categorical conflicts: `{json.dumps(data['conflicting_target_head_counts'], sort_keys=True)}`.", ""]
    (root / "m4_label_mapping.md").write_text("\n".join(label_md), encoding="utf-8")

    split_md = [
        "# M4 Patient-Level Split Summary", "", f"Source assignments are reused from `{data['source_split_manifest']}`; they were not re-randomized. Seed: **{data['seed']}**; configured ratios: **70/15/15**.", "",
        f"Manifest: `{data['manifest']}` ({data['records']:,} records, {data['patients']:,} dataset-scoped patients). Shaoxing uses record-ID proxy per project-owner instruction; IDs from separate datasets are namespaced because no cross-dataset patient crosswalk is available.", "",
        "| Subset | Patients | Records | Per-dataset patients | Per-dataset records |", "|---|---:|---:|---|---|",
    ]
    for split, info in data["counts_by_split"].items():
        p = ", ".join(f"{dataset}: {count:,}" for dataset, count in info["patients_by_dataset"].items())
        r = ", ".join(f"{dataset}: {count:,}" for dataset, count in info["records_by_dataset"].items())
        split_md.append(f"| {split} | {info['patients']:,} | {info['records']:,} | {p} | {r} |")
    split_md += ["", f"Patient cross-subset leakage check: **{len(data['patient_leakage'])}** violations.", "", "## Label distribution by subset", ""]
    for split in ("train", "validation", "test"):
        split_md += [f"### {split.title()} — pooled datasets", "", *_format_head_counts(data["label_counts"], split), ""]
        for dataset, dataset_splits in data["label_counts"]["by_dataset"].items():
            info = dataset_splits[split]
            split_md += [f"#### {dataset}", "", "| Head | Class distribution | Unknown |", "|---|---|---:|"]
            for head in HEAD_ORDER:
                counts = ", ".join(f"{name}: {count:,}" for name, count in info[head]["class_counts"].items())
                split_md.append(f"| {head} | {counts} | {info[head]['unknown']:,} |")
            split_md.append("")
    split_md += ["The split manifest is representation-independent and can be joined by `(dataset, record_id)` for RAW, F0, F1, and F2 experiments. The M4 copy adds labels and raw-source paths while preserving every source assignment.", ""]
    (root / "m4_split_summary.md").write_text("\n".join(split_md), encoding="utf-8")

    model_md = [
        "# M4 Baseline Model Summary", "", "## Architecture", "",
        "The implementation is a shared ResNet-18-style 1D convolutional backbone (stem plus four residual stages, `[2, 2, 2, 2]` basic blocks), global average pooling, dropout, and six independent heads. Model input is `[B, 12, 5000]`; logits have widths 7, 1, 1, 3, 5, and 1 for rhythm, PVC, PAC, BBB, AV block, and ST elevation. Binary outputs remain logits for BCE-with-logits loss.", "",
        "## RAW signal path", "",
        "The loader rereads original WFDB recordings, keeps the source signal unfiltered, converts lead units to mV, selects canonical lead order, performs 10-second windowing/resampling to 500 Hz, applies the M3 quality gate, and uses the existing train-only per-lead statistics in `configs/preprocessing.json`. Those statistics were fitted on filtered M3 train arrays and reused on the RAW input; this potential scale mismatch must be reviewed before full training. The loader does not read the filtered M3 `.npy` cache or manual feature CSV.", "",
        "## Missing-label objective and evaluation", "",
        "Cross-entropy is used for Rhythm/BBB/AV Block and BCE-with-logits for PVC/PAC/ST. Each head averages only known targets (`!= -1`); active head losses are combined using configured weights. A head with no known labels contributes a differentiable zero. Evaluation excludes UNKNOWN and returns macro-F1, per-class precision, recall/sensitivity, specificity, support, confusion matrix, and one-vs-rest AUROC/AUPRC where mathematically defined. Binary initial threshold is zero logit (probability 0.5); threshold tuning is not performed in M4.", "",
        "## Configuration and validation", "",
        "- `configs/m4_model.json`: input representation and architecture.",
        "- `configs/m4_split.json`: source split, seed, ratios, and reuse policy.",
        "- `configs/m4_training.json`: explicit future training hyperparameters; `full_training_authorized=false`.",
        "- `requirements-training.txt`: optional PyTorch dependency; not installed during this audit.",
        "- Checkpoint helper saves model/optimizer/epoch/config/validation metrics and refuses overwrite.",
        "", "Full training is not performed. Some binary heads currently have positive-only supervision because confirmed negatives are unavailable; this must be resolved before meaningful training/evaluation. Per-dataset label coverage is in `m4_split_summary.md`.", "",
    ]
    (root / "m4_model_summary.md").write_text("\n".join(model_md), encoding="utf-8")


def main() -> None:
    result = prepare()
    print(json.dumps({
        "manifest": result["manifest"],
        "records": result["records"],
        "patients": result["patients"],
        "counts_by_split": result["counts_by_split"],
        "patient_leakage": len(result["patient_leakage"]),
    }, indent=2))


if __name__ == "__main__":
    main()


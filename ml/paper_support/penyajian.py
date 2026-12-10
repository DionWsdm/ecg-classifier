"""Generate Chapter III raw ECG figures, numeric samples, and dataset facts.

Run from the project root with:
    python paper_support/penyajian.py

Raw payloads are decoded only for a short example window. No filtering,
resampling, normalization, or quality rejection is applied to plotted samples.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import statistics
import sys
from collections import Counter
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
    parse_wfdb_header,
    patient_lookup,
    read_digital_window,
)


DATASET_NAMES = ("shaoxing", "leipzig", "ptb_xl")
LEIPZIG_BEAT_LABELS = {
    "N": "normal beat (also used with aux strings for preexcitation)",
    "R": "complete right bundle branch block",
    "L": "complete left bundle branch block",
    "b": "first-degree AV block",
    "j": "junctional escape beat",
    "X": "tachycardia class; aux string distinguishes VT, IVR, SVT subtypes, AFIB, EAT, AFL",
    "A": "premature atrial beat",
    "a": "aberrated premature atrial beat",
    "V": "premature ventricular beat",
    "F": "fusion beat",
    "J": "premature junctional beat",
    "/": "paced beat; aux string distinguishes atrial/ventricular pacing",
    "f": "fusion of ventricular paced and normal beat",
}
LEIPZIG_RHYTHM_AUX = (
    "(N", "(VT", "(IVR", "(AVRT", "(AVNRT", "(AFIB", "(EAT", "(AFL", "(A", "(B", "(J", "(/A", "(/V"
)


def _dataset_paths(dataset: str) -> tuple[Path, list[Path]]:
    raw = PROJECT_ROOT / "datasets" / "raw"
    if dataset == "shaoxing":
        base = raw / "shaoxing"
        return base, sorted(base.rglob("*.hea")) if base.exists() else []
    if dataset == "leipzig":
        base = raw / "leipzig"
        return base, sorted(base.glob("*.hea")) if base.exists() else []
    base = raw / "ptb_xl"
    high_rate = base / "records500"
    return base, sorted(high_rate.rglob("*_hr.hea")) if high_rate.exists() else []


def _all_header_sets(dataset: str) -> list[tuple[str, list[Path]]]:
    raw = PROJECT_ROOT / "datasets" / "raw"
    if dataset != "ptb_xl":
        base, headers = _dataset_paths(dataset)
        return [(dataset, headers)] if base.exists() else []
    base = raw / "ptb_xl"
    sets = []
    for resolution, pattern in ((100, "*_lr.hea"), (500, "*_hr.hea")):
        folder = base / f"records{resolution}"
        if folder.exists():
            sets.append((str(resolution), sorted(folder.rglob(pattern))))
    return sets


def _diagnosis_dictionary(path: Path) -> dict[str, tuple[str, str]]:
    """Read Chapman vocabulary despite its malformed first CSV header cell."""

    result: dict[str, tuple[str, str]] = {}
    if not path.exists():
        return result
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows, None)
        for row in rows:
            if len(row) >= 3:
                acronym, description, snomed = row[0].strip(), row[1].strip(), row[2].strip()
                if snomed:
                    result[snomed] = (acronym, description)
    return result


def _scan_headers(dataset: str, header_sets: list[tuple[str, list[Path]]]) -> dict[str, Any]:
    """Inspect all small collections and deterministic samples of large header sets."""

    result: dict[str, Any] = {"header_sets": {}, "parse_errors": []}
    label_dictionary = _diagnosis_dictionary(PROJECT_ROOT / "datasets/raw/shaoxing/ConditionNames_SNOMED-CT.csv")
    for set_name, headers in header_sets:
        rates: Counter[str] = Counter()
        leads: Counter[str] = Counter()
        formats: Counter[str] = Counter()
        durations: list[float] = []
        parse_errors = 0
        if len(headers) <= 100:
            sampled_headers = headers
        else:
            sample_indexes = sorted({round(index * (len(headers) - 1) / 4) for index in range(5)})
            sampled_headers = [headers[index] for index in sample_indexes]
        for path in sampled_headers:
            try:
                header = parse_wfdb_header(path)
                rates[f"{header.sampling_rate_hz:g}"] += 1
                leads[str(header.signal_count)] += 1
                durations.append(header.sample_count / header.sampling_rate_hz)
                formats[",".join(sorted({spec.format_token for spec in header.signals}))] += 1
            except Exception as error:
                parse_errors += 1
                if len(result["parse_errors"]) < 20:
                    result["parse_errors"].append({"path": path.relative_to(PROJECT_ROOT).as_posix(), "error": str(error)})
        duration_info: dict[str, float | None] = {"minimum": None, "median": None, "maximum": None}
        if durations:
            duration_info = {
                "minimum": round(min(durations), 3),
                "median": round(statistics.median(durations), 3),
                "maximum": round(max(durations), 3),
            }
        result["header_sets"][set_name] = {
            "headers_found": len(headers),
            "headers_sampled": len(sampled_headers),
            "headers_parsed": len(sampled_headers) - parse_errors,
            "sample_parse_errors": parse_errors,
            "sampling_rate_header_counts": dict(sorted(rates.items(), key=lambda item: float(item[0]))),
            "lead_count_header_counts": dict(sorted(leads.items(), key=lambda item: int(item[0]))),
            "format_counts": dict(formats),
            "duration_seconds": duration_info,
        }
    if dataset == "shaoxing":
        result["diagnosis_labels"] = [
            {"source_code": code, "acronym": acronym, "description": description}
            for code, (acronym, description) in sorted(label_dictionary.items())
        ]
    return result


def _ptb_xl_info() -> dict[str, Any]:
    base = PROJECT_ROOT / "datasets/raw/ptb_xl"
    database = base / "ptbxl_database.csv"
    statements_path = base / "scp_statements.csv"
    patient_ids: set[str] = set()
    diagnosis_counts: Counter[str] = Counter()
    record_count = 0
    with database.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            record_count += 1
            if row.get("patient_id"):
                patient_ids.add(row["patient_id"])
            try:
                codes = ast.literal_eval(row.get("scp_codes") or "{}")
            except (ValueError, SyntaxError):
                codes = {}
            if isinstance(codes, dict):
                diagnosis_counts.update(str(code) for code in codes)
    statements: dict[str, str] = {}
    diagnostic_codes: set[str] = set()
    if statements_path.exists():
        with statements_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                code = row.get("") or row.get("Unnamed: 0") or ""
                # CSV stores the statement code in the first, unnamed column.
                if not code:
                    code = next(iter(row.values()), "")
                if code:
                    statements[code] = row.get("description", "")
                    if row.get("diagnostic", "").strip() == "1.0":
                        diagnostic_codes.add(code)
    available = [
        {"source_code": code, "description": statements.get(code, ""), "record_count": count}
        for code, count in diagnosis_counts.most_common()
        if code in diagnostic_codes
    ]
    return {
        "record_count": record_count,
        "patient_count": len(patient_ids),
        "sampling_rates_hz": [100, 500],
        "duration_seconds": 10,
        "lead_count": 12,
        "label_source": "scp_codes in ptbxl_database.csv; descriptions in scp_statements.csv",
        "diagnostic_label_count": len({code for code in diagnosis_counts if code in diagnostic_codes}),
        "diagnostic_labels": available,
    }


def _leipzig_info(record_count: int) -> dict[str, Any]:
    base = PROJECT_ROOT / "datasets/raw/leipzig"
    subjects = 0
    subject_group_counts: dict[str, int] = {}
    diagnoses: list[str] = []
    for filename in ("adults-subject-info.csv", "children-subject-info.csv"):
        path = base / filename
        count = 0
        if path.exists():
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    count += 1
                    diagnosis = row.get("diagnosis", "").strip()
                    if diagnosis:
                        diagnoses.append(diagnosis)
        subjects += count
        subject_group_counts[filename.removesuffix("-subject-info.csv")] = count
    return {
        "record_count": record_count,
        "patient_count": subjects,
        "patient_count_source": "adults-subject-info.csv + children-subject-info.csv",
        "patient_group_counts": subject_group_counts,
        "sampling_rates_hz": [977],
        "lead_count": "12 surface ECG leads plus variable intracardiac leads; inspect each header",
        "label_source": "expert WFDB beat/rhythm annotations (.atr) and subject diagnosis tables",
        "subject_diagnosis_examples": sorted(set(diagnoses)),
        "documented_beat_annotation_symbols": LEIPZIG_BEAT_LABELS,
        "documented_rhythm_aux_codes": list(LEIPZIG_RHYTHM_AUX),
    }


def _shaoxing_info(header_summary: dict[str, Any]) -> dict[str, Any]:
    header_counts = header_summary.get("header_sets", {}).get("shaoxing", {})
    return {
        "record_count": header_counts.get("headers_found", 0),
        "patient_count": None,
        "patient_count_note": "Belum terverifikasi lokal; PLAN.md menyebut 45.152 subjek.",
        "sampling_rates_hz": sorted(float(rate) for rate in header_counts.get("sampling_rate_header_counts", {})),
        "duration_seconds": header_counts.get("duration_seconds", {}),
        "header_audit": header_counts,
        "lead_count_header_counts": header_counts.get("lead_count_header_counts", {}),
        "label_source": "SNOMED CT codes in WFDB #Dx lines; acronym descriptions in ConditionNames_SNOMED-CT.csv",
        "diagnosis_labels": header_summary.get("diagnosis_labels", []),
    }


def _example_label(dataset: str, record_id: str, header_path: Path) -> str:
    if dataset == "shaoxing":
        dictionary = _diagnosis_dictionary(PROJECT_ROOT / "datasets/raw/shaoxing/ConditionNames_SNOMED-CT.csv")
        for line in header_path.read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith("#Dx:"):
                values = []
                for code in line.partition(":")[2].split(","):
                    code = code.strip()
                    if code:
                        values.append(dictionary.get(code, (code, ""))[0])
                return ", ".join(values) or "not supplied"
    if dataset == "leipzig":
        for filename in ("adults-subject-info.csv", "children-subject-info.csv"):
            path = PROJECT_ROOT / "datasets/raw/leipzig" / filename
            if path.exists():
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if Path(row.get("file_name", "")).stem == record_id:
                            return row.get("diagnosis", "not supplied")
    if dataset == "ptb_xl":
        base = PROJECT_ROOT / "datasets/raw/ptb_xl"
        with (base / "ptbxl_database.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                filename = Path(row.get("filename_hr", "")).stem
                if filename == record_id:
                    try:
                        return json.dumps(ast.literal_eval(row.get("scp_codes") or "{}"), ensure_ascii=False)
                    except (ValueError, SyntaxError):
                        return row.get("scp_codes", "not supplied")
    return "not supplied"


def _write_raw_example(dataset: str, header_path: Path, output_dir: Path, numeric_rows: int) -> dict[str, Any]:
    header = parse_wfdb_header(header_path)
    sample_count = min(header.sample_count, int(round(header.sampling_rate_hz * 10)))
    if sample_count <= 0:
        raise ValueError(f"record {header.record_id} has no usable samples")
    digital, payload_path = read_digital_window(header_path, header, 0, sample_count)
    index_by_lead = {signal.lead_name: index for index, signal in enumerate(header.signals)}
    missing = [lead for lead in LEAD_ORDER if lead not in index_by_lead]
    if missing:
        raise ValueError(f"record {header.record_id} lacks standard 12-lead channels: {missing}")
    indexes = [index_by_lead[lead] for lead in LEAD_ORDER]
    digital = digital[:, indexes]
    specs = [header.signals[index] for index in indexes]
    millivolts = np.stack(
        [(digital[:, index].astype(np.float64) - spec.baseline) / spec.gain for index, spec in enumerate(specs)],
        axis=0,
    )
    times = np.arange(sample_count, dtype=np.float64) / header.sampling_rate_hz
    display_seconds = sample_count / header.sampling_rate_hz
    label = _example_label(dataset, header.record_id, header_path)

    figure, axes = plt.subplots(12, 1, figsize=(14, 18), sharex=True)
    for channel, axis in enumerate(axes):
        axis.plot(times, millivolts[channel], color="#1f4e79", linewidth=0.55)
        axis.set_ylabel(f"{LEAD_ORDER[channel]}\n(mV)", rotation=0, labelpad=30, va="center")
        axis.grid(True, color="#d9e1f2", linewidth=0.45)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Waktu (detik)")
    figure.suptitle(
        f"{dataset.upper()} | record {header.record_id} | raw {display_seconds:.2f}s @ {header.sampling_rate_hz:g} Hz\n"
        f"Label sumber: {label[:150]}",
        fontsize=13,
        y=0.998,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    image_path = output_dir / f"raw_ecg_12lead_{dataset}_{header.record_id}.png"
    figure.savefig(image_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    numeric_count = min(max(numeric_rows, 1), sample_count)
    for suffix, values in (("digital", digital), ("mV", millivolts.T)):
        csv_path = output_dir / f"raw_samples_{dataset}_{header.record_id}_{suffix}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_index", "time_seconds", *LEAD_ORDER])
            for index in range(numeric_count):
                writer.writerow([index, f"{times[index]:.6f}", *[f"{value:.6f}" if suffix == "mV" else int(value) for value in values[index]]])

    return {
        "record_id": header.record_id,
        "patient_id": patient_lookup(dataset, PROJECT_ROOT / "datasets/raw").get(header_path.stem),
        "source_header": header_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_signal": payload_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_sampling_rate_hz": header.sampling_rate_hz,
        "source_duration_seconds": header.sample_count / header.sampling_rate_hz,
        "displayed_duration_seconds": display_seconds,
        "channel_count": header.signal_count,
        "lead_order_displayed": list(LEAD_ORDER),
        "source_label": label,
        "figure": image_path.relative_to(PROJECT_ROOT).as_posix(),
        "digital_samples_csv": f"paper_support/generated_raw_data/raw_samples_{dataset}_{header.record_id}_digital.csv",
        "millivolt_samples_csv": f"paper_support/generated_raw_data/raw_samples_{dataset}_{header.record_id}_mV.csv",
        "numeric_rows_saved": numeric_count,
        "processing_applied": "none; source ADC values decoded and scaled to mV only for display",
    }


def _choose_example(dataset: str, headers: list[Path]) -> Path | None:
    preferred = {"shaoxing": "JS00001", "leipzig": "x001", "ptb_xl": "00001_hr"}[dataset]
    return next((path for path in headers if path.stem == preferred), headers[0] if headers else None)


def _markdown_report(information: dict[str, Any], examples: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# BAB III — Penyajian Raw Data ECG",
        "",
        "File ini dibuat oleh `paper_support/penyajian.py`. Plot dan angka merepresentasikan sinyal sumber sebelum filtering, resampling, segmentasi model, atau normalisasi.",
        "",
        "> Nilai CSV `digital` adalah hitungan ADC asli. CSV `mV` mengubah hitungan tersebut memakai gain/baseline header WFDB; ini konversi satuan untuk pembacaan, bukan preprocessing sinyal.",
        "",
        "## Ringkasan dataset",
        "",
        "| Dataset | Rekaman lokal | Pasien/subjek | Sampling rate | Durasi pada header yang diperiksa | Lead | Sumber label diagnosis |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for dataset in DATASET_NAMES:
        info = information[dataset]
        if info.get("status") != "present":
            lines.append(f"| {dataset} | tidak tersedia | tidak tersedia | — | — | — | belum dapat diaudit |")
            continue
        record_count = info.get("record_count", "?")
        patient_count = info.get("patient_count")
        patient_text = str(patient_count) if patient_count is not None else info.get("patient_count_note", "belum terverifikasi")
        rate_text = ", ".join(f"{rate:g}" for rate in info.get("sampling_rates_hz", [])) + " Hz"
        duration = info.get("duration_seconds")
        if isinstance(duration, dict):
            duration_text = f"{duration.get('minimum')}–{duration.get('maximum')} s (min–maks)"
        elif duration is not None:
            duration_text = f"{duration} s"
        else:
            duration_text = "lihat header"
        leads = info.get("lead_count", "lihat header")
        if "lead_count_header_counts" in info:
            leads = ", ".join(
                f"{count} lead pada {number} header yang diperiksa"
                for count, number in info["lead_count_header_counts"].items()
            )
        lines.append(
            f"| {dataset} | {record_count} | {patient_text} | {rate_text} | {duration_text} | {leads} | {info.get('label_source', '—')} |"
        )
    lines += ["", "MIMIC-IV-ECG tidak tersedia lokal dan tidak termasuk contoh gambar pada laporan ini.", ""]

    for dataset in DATASET_NAMES:
        info = information[dataset]
        example = examples.get(dataset)
        lines += [f"## {dataset.upper()}", ""]
        if info.get("status") != "present" or not example:
            lines += ["Dataset tidak tersedia atau tidak memiliki rekaman contoh yang dapat dibaca.", ""]
            continue
        lines += [
            f"- Jumlah rekaman: **{info.get('record_count')}**.",
            f"- Jumlah pasien/subjek: **{info.get('patient_count') if info.get('patient_count') is not None else info.get('patient_count_note')}**.",
            f"- Sampling rate sumber: **{', '.join(str(rate) for rate in info.get('sampling_rates_hz', []))} Hz**.",
            f"- Jumlah lead pada contoh: **{example['channel_count']}**; grafik menampilkan 12 lead ECG standar dalam urutan proyek.",
            f"- Rekaman contoh `{example['record_id']}`: durasi sumber {example['source_duration_seconds']:.3f}s, ditampilkan {example['displayed_duration_seconds']:.3f}s; label sumber: `{example['source_label']}`.",
            f"- Label tersedia: {info.get('available_label_summary', 'lihat file inventory JSON dan dokumentasi dataset')}.",
            "",
            f"![Raw 12-lead ECG {dataset}]({Path(example['figure']).name})",
            "",
            f"Contoh angka digital ADC: [`{Path(example['digital_samples_csv']).name}`]({Path(example['digital_samples_csv']).name}); amplitudo mV: [`{Path(example['millivolt_samples_csv']).name}`]({Path(example['millivolt_samples_csv']).name}). Tabel memuat {example['numeric_rows_saved']} baris sampel pertama.",
            "",
        ]
        if dataset == "shaoxing":
            labels = info.get("diagnosis_labels", [])[:20]
            lines.append("Label/kode diagnosis pada kamus sumber (kode SNOMED CT): " + ", ".join(f"{item['acronym']} ({item['source_code']})" for item in labels) + ".")
            lines.append("")
        elif dataset == "ptb_xl":
            labels = info.get("diagnostic_labels", [])[:20]
            lines.append("Kode diagnostik SCP yang paling sering tercantum (jumlah rekaman dengan kode; bobot sumber tidak ditafsirkan): " + ", ".join(f"{item['source_code']} ({item['record_count']})" for item in labels) + ".")
            lines.append("")
        elif dataset == "leipzig":
            lines.append("Jenis anotasi beat yang didokumentasikan: " + ", ".join(f"`{code}`" for code in info["documented_beat_annotation_symbols"]) + ". Anotasi `.atr` bersifat beat/rhythm; bukan satu label rekaman yang otomatis setara dengan seluruh target model.")
            lines.append("Kode rhythm aux yang didokumentasikan: " + ", ".join(f"`{code}`" for code in info["documented_rhythm_aux_codes"]) + ". Diagnosis subjek pada tabel sumber: " + ", ".join(info["subject_diagnosis_examples"]) + ".")
            lines.append("")

    lines += [
        "## Catatan metode",
        "",
        "Jumlah rekaman dihitung dari seluruh header/database lokal. Untuk korpus besar, sampling rate, durasi, format, dan jumlah kanal diperiksa pada lima header yang tersebar secara deterministik; seluruh 39 header Leipzig diperiksa. Ringkasan label Shaoxing berasal dari kamus sumber, sedangkan label PTB-XL dihitung dari `scp_codes`. Shaoxing patient count tidak dinyatakan sebagai angka terverifikasi: PLAN.md menyebut 45.152 subjek, tetapi crosswalk pasien tidak ditemukan. Leipzig memakai daftar subjek yang tersedia; PTB-XL memakai distinct `patient_id` dari `ptbxl_database.csv`.",
        "",
        "Untuk semua grafik, segmen awal sampai 10 detik dibaca langsung dari sumber. Sinyal tidak difilter, di-resample, dinormalisasi, atau ditolak oleh QC. Label yang ditampilkan tetap label sumber, bukan prediksi dan bukan pemetaan kelas final.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate(output_dir: Path, numeric_rows: int = 5, datasets: tuple[str, ...] = DATASET_NAMES) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    information: dict[str, Any] = {}
    examples: dict[str, Any] = {}
    for dataset in datasets:
        base, headers = _dataset_paths(dataset)
        if not base.exists():
            information[dataset] = {"status": "not_downloaded", "record_count": 0}
            continue
        header_sets = _all_header_sets(dataset) if dataset == "ptb_xl" else [(dataset, headers)]
        metadata = _scan_headers(dataset, header_sets)
        if dataset == "shaoxing":
            info = _shaoxing_info(metadata)
        elif dataset == "leipzig":
            info = _leipzig_info(len(headers))
            info["header_audit"] = metadata["header_sets"].get("leipzig", {})
            info["sampling_rates_hz"] = [
                float(rate)
                for rate in info["header_audit"].get("sampling_rate_header_counts", {})
            ]
            info["lead_count_header_counts"] = info["header_audit"].get("lead_count_header_counts", {})
            info["duration_seconds"] = info["header_audit"].get("duration_seconds")
        else:
            info = _ptb_xl_info()
            info["header_audit_by_resolution"] = metadata["header_sets"]
        info["status"] = "present"
        info["header_parse_errors"] = metadata["parse_errors"]
        info["raw_path"] = base.relative_to(PROJECT_ROOT).as_posix()
        if dataset == "shaoxing":
            info["available_label_summary"] = ", ".join(
                item["acronym"] for item in info["diagnosis_labels"]
            )
        elif dataset == "ptb_xl":
            info["available_label_summary"] = ", ".join(
                f"{item['source_code']} ({item['record_count']})" for item in info["diagnostic_labels"][:15]
            )
        else:
            info["available_label_summary"] = "anotasi beat/rhythm ahli dalam .atr dan diagnosis subjek pada tabel metadata"
        information[dataset] = info
        example_path = _choose_example(dataset, headers)
        if example_path is not None:
            try:
                examples[dataset] = _write_raw_example(dataset, example_path, output_dir, numeric_rows)
            except Exception as error:
                info["example_error"] = f"{type(error).__name__}: {error}"

    mimic_path = PROJECT_ROOT / "datasets/raw/mimic_iv_ecg"
    information["mimic_iv_ecg"] = {
        "status": "present" if mimic_path.exists() else "not_downloaded",
        "raw_path": "datasets/raw/mimic_iv_ecg",
        "note": "not included in local raw-data figures" if not mimic_path.exists() else "present but not configured for this presentation script",
    }
    report = {
        "title": "BAB III — Penyajian Raw Data ECG",
        "generated_from_raw_data": True,
        "datasets": information,
        "examples": examples,
    }
    json_path = output_dir / "dataset_information.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path = output_dir / "raw_data_overview.md"
    _markdown_report(information, examples, markdown_path)
    return {"json": json_path, "markdown": markdown_path, "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASET_NAMES, "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper_support" / "generated_raw_data")
    parser.add_argument("--numeric-rows", type=int, default=5)
    args = parser.parse_args()
    if args.numeric_rows < 1:
        parser.error("--numeric-rows must be at least 1")
    datasets = DATASET_NAMES if args.dataset == "all" else (args.dataset,)
    outputs = generate(args.output_dir, args.numeric_rows, datasets)
    print(json.dumps({"json": str(outputs["json"]), "markdown": str(outputs["markdown"]), "examples": outputs["examples"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

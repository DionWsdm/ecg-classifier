"""Create a lightweight local dataset inventory without loading waveforms."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _count_files(root: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if root.exists():
        for path in root.rglob("*"):
            if path.is_file():
                counts[path.suffix.lower() or "[no extension]"] += 1
    return dict(sorted(counts.items()))


def _read_first_nonempty_line(path: Path) -> str | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.strip():
                return line.strip()
    return None


def _csv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as stream:
        return max(sum(1 for _ in csv.reader(stream)) - 1, 0)


def _text_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        return sum(1 for line in stream if line.strip())


def audit(root: Path) -> dict[str, Any]:
    datasets = root / "datasets" / "raw"

    shaoxing = datasets / "shaoxing"
    shaoxing_headers = sorted(shaoxing.rglob("*.hea"))
    shaoxing_sample = []
    for header in shaoxing_headers[:3]:
        lines = header.read_text(encoding="utf-8", errors="replace").splitlines()
        first = lines[0].split() if lines else []
        channel_count = int(first[1]) if len(first) > 1 and first[1].isdigit() else 0
        lead_names = [line.split()[-1] for line in lines[1 : 1 + channel_count] if line.split()]
        shaoxing_sample.append({
            "path": header.relative_to(root).as_posix(),
            "record_id": first[0] if first else None,
            "lead_count": channel_count or None,
            "sampling_rate_hz": int(first[2]) if len(first) > 2 and first[2].isdigit() else None,
            "sample_count": int(first[3]) if len(first) > 3 and first[3].isdigit() else None,
            "lead_names": lead_names,
            "diagnosis_line": next((line for line in lines if line.startswith("#Dx:")), None),
        })

    ptb = datasets / "ptb_xl"
    leipzig = datasets / "leipzig"
    mimic = datasets / "mimic_iv_ecg"
    leipzig_records = _csv_rows(leipzig / "dataset_info.csv")

    return {
        "project_root": str(root),
        "datasets": {
            "SHAOXING": {
                "status": "present",
                "path": "datasets/raw/shaoxing/",
                "files_by_extension": _count_files(shaoxing),
                "header_count": len(shaoxing_headers),
                "metadata": {
                    "record_group_entries": _text_lines(shaoxing / "RECORDS"),
                    "record_list_is_plain_text": (shaoxing / "RECORDS").exists(),
                    "sample_headers": shaoxing_sample,
                    "label_vocabulary_path": "datasets/raw/shaoxing/ConditionNames_SNOMED-CT.csv",
                    "license_path": "datasets/raw/shaoxing/LICENSE.txt",
                },
            },
            "LEIPZIG": {
                "status": "present",
                "path": "datasets/raw/leipzig/",
                "files_by_extension": _count_files(leipzig),
                "metadata": {
                    "record_entries": _text_lines(leipzig / "RECORDS"),
                    "subject_tables": {
                        "adults_rows": _csv_rows(leipzig / "adults-subject-info.csv"),
                        "children_rows": _csv_rows(leipzig / "children-subject-info.csv"),
                    },
                    "dataset_info_rows": leipzig_records,
                    "readme_path": "datasets/raw/leipzig/README.md",
                    "license_path": "datasets/raw/leipzig/LICENSE.txt",
                },
            },
            "MIMIC_IV_ECG": {
                "status": "present" if mimic.exists() else "not_downloaded",
                "path": "datasets/raw/mimic_iv_ecg/",
                "files_by_extension": _count_files(mimic),
                "access": "Credentialed/restricted access; not audited until supplied and authorized.",
            },
            "PTB_XL": {
                "status": "present",
                "path": "datasets/raw/ptb_xl/",
                "files_by_extension": _count_files(ptb),
                "metadata": {
                    "database_rows": _csv_rows(ptb / "ptbxl_database.csv"),
                    "scp_statement_rows": _csv_rows(ptb / "scp_statements.csv"),
                    "sampling_directories": [name for name in ("records100", "records500") if (ptb / name).exists()],
                    "license_path": "datasets/raw/ptb_xl/LICENSE.txt",
                },
            },
        },
        "notes": [
            "Counts describe files present locally; no waveform payloads were loaded.",
            "Header sampling is a metadata spot check, not a complete signal quality audit.",
            "Dataset license/access files must be reviewed for each intended use and redistribution.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = audit(args.root.resolve())
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

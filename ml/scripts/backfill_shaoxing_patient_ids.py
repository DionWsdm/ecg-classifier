"""Set accepted Shaoxing M3 patient IDs to the record IDs in their WFDB headers.

This applies the project owner's explicit record-ID proxy rule to the existing
M3 manifest. Processed waveform files and raw dataset files are not modified.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATIENT_ID_SOURCE = "wfdb_header_record_id (project_owner_directed_proxy)"


def backfill(manifest_path: Path, dry_run: bool = False) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    updated_rows: list[dict[str, Any]] = []
    updated = 0
    unchanged = 0
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            header_value = row.get("source_header_path")
            if not header_value:
                raise ValueError(f"Missing source_header_path at manifest line {line_number}")
            header_path = Path(header_value)
            if not header_path.is_absolute():
                header_path = PROJECT_ROOT / header_path
            if not header_path.is_file():
                raise FileNotFoundError(f"Missing Shaoxing header at line {line_number}: {header_path}")
            # The M3 adapter sets record_id directly from parse_wfdb_header().record_id
            # and also stores the same value as source_record_id. Verify that lineage.
            source_record_id = str(row.get("source_record_id", ""))
            if not source_record_id or str(row.get("record_id")) != source_record_id:
                raise ValueError(
                    f"Record mismatch at line {line_number}: manifest={row.get('record_id')!r}, "
                    f"source_record_id={source_record_id!r}"
                )
            desired_patient_id = source_record_id
            if row.get("patient_id") != desired_patient_id or row.get("patient_id_source") != PATIENT_ID_SOURCE:
                row["patient_id"] = desired_patient_id
                row["patient_id_source"] = PATIENT_ID_SOURCE
                updated += 1
            else:
                unchanged += 1
            updated_rows.append(row)

    if not dry_run and updated:
        temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in updated_rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temporary_path, manifest_path)
    return {
        "manifest": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "records_checked": len(updated_rows),
        "records_updated": updated,
        "records_already_matching": unchanged,
        "dry_run": dry_run,
        "patient_id_source": PATIENT_ID_SOURCE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "datasets/processed/m3/shaoxing/manifest.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(backfill(args.manifest, args.dry_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

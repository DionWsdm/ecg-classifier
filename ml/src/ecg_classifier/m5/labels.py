"""M5 label extensions approved after the M4 audit."""

from __future__ import annotations

from typing import Any


HEADS = ("rhythm", "pvc", "pac", "bbb", "av_block", "st_elevation")
UNKNOWN = -1


def labels_for_m5(row: dict[str, Any]) -> tuple[dict[str, int], list[str]]:
    """Apply approved explicit-negative rules without changing the M4 manifest.

    Shaoxing's diagnosis list is used for PVC/PAC: explicit VPB/APB means
    present, and a record with source diagnosis codes but no such code means
    absent, per the latest project-owner instruction. PTB-XL PVC/PAC remain
    UNKNOWN because the owner designated Shaoxing as their source. PTB-XL
    NORM supports absence for BBB, AV block, and ST elevation unless a direct
    positive target code conflicts, in which case that head stays UNKNOWN.
    """

    labels = {head: int(row.get("labels", {}).get(head, UNKNOWN)) for head in HEADS}
    codes = {str(code).strip().upper() for code in row.get("source_label_codes", ()) if str(code).strip()}
    conflicts: list[str] = []
    dataset = row["dataset"].upper()
    if dataset == "SHAOXING":
        if codes:
            labels["pvc"] = 1 if "17338001" in codes or "VPB" in codes else 0
            labels["pac"] = 1 if "284470004" in codes or "APB" in codes else 0
        # Shaoxing WFDB headers are stored as SNOMED CT identifiers; accept
        # the acronym too for older/local manifests. M4 index 3 is Mobitz-II.
        if "2AVB2" in codes or "28189009" in codes:
            if labels["av_block"] in (UNKNOWN, 3):
                labels["av_block"] = 3
            else:
                # Conflicting AV-block diagnoses are not a safe categorical target.
                labels["av_block"] = UNKNOWN
                conflicts.append("av_block")
    elif dataset == "PTB_XL":
        labels["pvc"] = UNKNOWN
        labels["pac"] = UNKNOWN
        if "NORM" in codes:
            for head in ("bbb", "av_block", "st_elevation"):
                if labels[head] > 0:
                    labels[head] = UNKNOWN
                    conflicts.append(head)
                elif labels[head] == UNKNOWN:
                    labels[head] = 0
    elif dataset == "LEIPZIG":
        labels = {head: UNKNOWN for head in HEADS}
        labels["rhythm"] = 4
    return labels, conflicts

"""Internal label schema and conservative Shaoxing label harmonization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Mapping


UNKNOWN = -1


class Rhythm(IntEnum):
    NSR = 0
    SINUS_TACHYCARDIA = 1
    SINUS_BRADYCARDIA = 2
    SVT = 3
    VT = 4
    VFIB = 5
    AFIB = 6


class BBB(IntEnum):
    NONE = 0
    RBBB = 1
    LBBB = 2


class AVBlock(IntEnum):
    NONE = 0
    FIRST_DEGREE = 1
    MOBITZ_I = 2
    MOBITZ_II = 3
    COMPLETE = 4


@dataclass(frozen=True)
class LabelTargets:
    """Targets for the six heads; -1 always means unavailable/unknown."""

    rhythm: int = UNKNOWN
    pvc: int = UNKNOWN
    pac: int = UNKNOWN
    bbb: int = UNKNOWN
    av_block: int = UNKNOWN
    st_elevation: int = UNKNOWN

    def __post_init__(self) -> None:
        _validate_class(self.rhythm, len(Rhythm), "rhythm")
        _validate_binary(self.pvc, "pvc")
        _validate_binary(self.pac, "pac")
        _validate_class(self.bbb, len(BBB), "bbb")
        _validate_class(self.av_block, len(AVBlock), "av_block")
        _validate_binary(self.st_elevation, "st_elevation")


@dataclass(frozen=True)
class MasterRecord:
    """Dataset-independent record metadata while preserving source provenance."""

    record_id: str
    patient_id: str | None
    dataset: str
    signal_path: str | None
    sampling_rate: int | None
    labels: LabelTargets
    source_record_id: str
    original_sampling_rate: int | None
    label_source: str | None
    source_labels: tuple[str, ...] = ()


RHYTHM_CODES: Mapping[str, int] = {
    "SR": Rhythm.NSR,
    "ST": Rhythm.SINUS_TACHYCARDIA,
    "SB": Rhythm.SINUS_BRADYCARDIA,
    "SVT": Rhythm.SVT,
    "AFIB": Rhythm.AFIB,
}
BBB_CODES: Mapping[str, int] = {"RBBB": BBB.RBBB, "LBBB": BBB.LBBB}
AV_BLOCK_CODES: Mapping[str, int] = {
    "1AVB": AVBlock.FIRST_DEGREE,
    "2AVB1": AVBlock.MOBITZ_I,
    "2AVB2": AVBlock.MOBITZ_II,
    "3AVB": AVBlock.COMPLETE,
}
BINARY_POSITIVE_CODES: Mapping[str, str] = {
    "VPB": "pvc",
    "APB": "pac",
    "STE": "st_elevation",
}

# The local Shaoxing headers store SNOMED CT identifiers in their #Dx lines.
# These identifiers were read from ConditionNames_SNOMED-CT.csv; the acronym
# mappings above remain the human-readable mapping specified by PLAN.md.
SHAOXING_SNOMED_TO_ACRONYM: Mapping[str, str] = {
    "426783006": "SR",
    "427084000": "ST",
    "426177001": "SB",
    "426761007": "SVT",
    "164889003": "AFIB",
    "17338001": "VPB",
    "284470004": "APB",
    "59118001": "RBBB",
    "164909002": "LBBB",
    "270492004": "1AVB",
    "54016002": "2AVB1",
    "28189009": "2AVB2",
    "27885002": "3AVB",
    "164930006": "STE",
}

# PTB-XL SCP statements with a direct match to the project's target vocabulary.
# Incomplete/ambiguous variants (for example IRBBB and unspecified 2AVB) are
# deliberately omitted and remain UNKNOWN.
PTB_RHYTHM_CODES: Mapping[str, int] = {
    "SR": Rhythm.NSR,
    "STACH": Rhythm.SINUS_TACHYCARDIA,
    "SBRAD": Rhythm.SINUS_BRADYCARDIA,
    "SVTAC": Rhythm.SVT,
    "PSVT": Rhythm.SVT,
    "AFIB": Rhythm.AFIB,
}
PTB_BBB_CODES: Mapping[str, int] = {"CRBBB": BBB.RBBB, "CLBBB": BBB.LBBB}
PTB_AV_BLOCK_CODES: Mapping[str, int] = {
    "1AVB": AVBlock.FIRST_DEGREE,
    "3AVB": AVBlock.COMPLETE,
}
PTB_BINARY_POSITIVE_CODES: Mapping[str, str] = {
    "PVC": "pvc",
    "PAC": "pac",
    "STE_": "st_elevation",
}


@dataclass(frozen=True)
class LabelMappingResult:
    """Mapped targets plus source codes that need audit visibility."""

    labels: LabelTargets
    recognized_codes: tuple[str, ...] = ()
    unsupported_codes: tuple[str, ...] = ()
    conflicting_heads: tuple[str, ...] = ()


def map_source_labels(dataset: str, codes: Iterable[str]) -> LabelMappingResult:
    """Map explicitly supported source codes without inferring negatives.

    Shaoxing uses its local SNOMED CT identifiers/acronyms. PTB-XL maps only
    direct SCP statement matches. Leipzig beat/rhythm annotations are not
    collapsed into record-level targets without an approved operational rule.
    """

    normalized = tuple(sorted({str(code).strip().upper() for code in codes if str(code).strip()}))
    dataset_key = dataset.strip().lower().replace("-", "_")
    if dataset_key in {"shaoxing", "shaoxing_nb", "chapman"}:
        recognized = set(SHAOXING_SNOMED_TO_ACRONYM)
        recognized.update(SHAOXING_SNOMED_TO_ACRONYM.values())
        recognized.update(RHYTHM_CODES)
        recognized.update(BBB_CODES)
        recognized.update(AV_BLOCK_CODES)
        recognized.update(BINARY_POSITIVE_CODES)
        labels = harmonize_shaoxing(normalized)
        conflicts = _categorical_conflicts(normalized, RHYTHM_CODES, BBB_CODES, AV_BLOCK_CODES)
    elif dataset_key in {"ptb_xl", "ptbxl"}:
        recognized = set(PTB_RHYTHM_CODES) | set(PTB_BBB_CODES) | set(PTB_AV_BLOCK_CODES) | set(PTB_BINARY_POSITIVE_CODES)
        rhythm = _single_value(normalized, PTB_RHYTHM_CODES)
        bbb = _single_value(normalized, PTB_BBB_CODES)
        av_block = _single_value(normalized, PTB_AV_BLOCK_CODES)
        conflicts = tuple(
            head
            for head, mapping in (("rhythm", PTB_RHYTHM_CODES), ("bbb", PTB_BBB_CODES), ("av_block", PTB_AV_BLOCK_CODES))
            if len({int(mapping[code]) for code in normalized if code in mapping}) > 1
        )
        labels = LabelTargets(
            rhythm=rhythm,
            pvc=1 if "PVC" in normalized else UNKNOWN,
            pac=1 if "PAC" in normalized else UNKNOWN,
            bbb=bbb,
            av_block=av_block,
            st_elevation=1 if "STE_" in normalized else UNKNOWN,
        )
    else:
        return LabelMappingResult(LabelTargets(), (), normalized, ())

    return LabelMappingResult(
        labels=labels,
        recognized_codes=tuple(code for code in normalized if code in recognized),
        unsupported_codes=tuple(code for code in normalized if code not in recognized),
        conflicting_heads=tuple(conflicts),
    )


def _single_value(codes: Iterable[str], mapping: Mapping[str, int]) -> int:
    values = {int(mapping[code]) for code in codes if code in mapping}
    return next(iter(values)) if len(values) == 1 else UNKNOWN


def _categorical_conflicts(
    codes: Iterable[str],
    rhythm_mapping: Mapping[str, int],
    bbb_mapping: Mapping[str, int],
    av_mapping: Mapping[str, int],
) -> tuple[str, ...]:
    conflicts = []
    for head, mapping in (("rhythm", rhythm_mapping), ("bbb", bbb_mapping), ("av_block", av_mapping)):
        if len({int(mapping[code]) for code in codes if code in mapping}) > 1:
            conflicts.append(head)
    return tuple(conflicts)


def harmonize_shaoxing(codes: Iterable[str]) -> LabelTargets:
    """Map Shaoxing acronyms or native SNOMED CT codes; ambiguity stays unknown.

    Negative labels are deliberately not inferred from missing diagnosis codes.
    A categorical target is assigned only when exactly one supported class is
    explicitly present. Unmapped acronyms are ignored but remain available in
    ``MasterRecord.source_labels`` when records are constructed by callers.
    """

    normalized = {str(code).strip().upper() for code in codes if str(code).strip()}
    normalized.update(
        SHAOXING_SNOMED_TO_ACRONYM[code]
        for code in tuple(normalized)
        if code in SHAOXING_SNOMED_TO_ACRONYM
    )
    rhythm_values = {int(RHYTHM_CODES[code]) for code in normalized if code in RHYTHM_CODES}
    bbb_values = {int(BBB_CODES[code]) for code in normalized if code in BBB_CODES}
    av_values = {int(AV_BLOCK_CODES[code]) for code in normalized if code in AV_BLOCK_CODES}

    return LabelTargets(
        rhythm=next(iter(rhythm_values)) if len(rhythm_values) == 1 else UNKNOWN,
        pvc=1 if "VPB" in normalized else UNKNOWN,
        pac=1 if "APB" in normalized else UNKNOWN,
        bbb=next(iter(bbb_values)) if len(bbb_values) == 1 else UNKNOWN,
        av_block=next(iter(av_values)) if len(av_values) == 1 else UNKNOWN,
        st_elevation=1 if "STE" in normalized else UNKNOWN,
    )


def _validate_class(value: int, class_count: int, field: str) -> None:
    if value != UNKNOWN and not 0 <= value < class_count:
        raise ValueError(f"{field} must be UNKNOWN (-1) or in [0, {class_count - 1}], got {value}")


def _validate_binary(value: int, field: str) -> None:
    if value not in (UNKNOWN, 0, 1):
        raise ValueError(f"{field} must be UNKNOWN (-1), 0, or 1, got {value}")

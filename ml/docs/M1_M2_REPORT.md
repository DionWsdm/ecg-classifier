# Milestone Reports: M1 and M2

Date: 2026-11-01

## M1 — Dataset Audit

### Implementation summary

- Corrected the raw dataset paths and documented the local layout, observed formats, record/patient keys, sampling metadata, label sources, and license files in `INVENTORY.md`.
- Added a lightweight inventory command that counts files and samples a few Shaoxing headers without opening any waveform payload.
- MIMIC-IV-ECG is marked `not_downloaded`; the audit utility treats the missing directory as an empty optional source and continues.
- Captured known audit limits: Shaoxing header/processed-file count discrepancy, native SNOMED `#Dx` identifiers, and prior malformed-header report; Leipzig has additional IEGM channels and a 39-record versus 55-row metadata discrepancy; target mappings for PTB-XL/Leipzig remain unapproved.

### Files

- `scripts/audit_datasets.py`
- `datasets/audits_outputs/dataset_audit_2026-11-01.json`
- `INVENTORY.md`
- `docs/M1_M2_REPORT.md`

### Acceptance criteria

- Local source presence/absence and observed formats: **passed**.
- License/access files recorded where present; use obligations still require project review: **partially passed**.
- Complete waveform and label coverage audit: **not claimed; remains outstanding**.
- Missing MIMIC-IV-ECG does not stop the audit: **passed by design; verified in tests**.

## M2 — Label Harmonization

### Implementation summary

- Added the six-head master target schema with explicit class indices and `UNKNOWN = -1`.
- Added a conservative Shaoxing code adapter for mappings explicitly listed in `PLAN.md`; it accepts both human-readable acronyms and native SNOMED CT identifiers from `#Dx` headers.
- Binary positives are assigned only from explicit positive source codes. Missing diagnoses do not become negative labels.
- For mutually exclusive categorical heads, exactly one recognized source class is required; conflicting classes remain UNKNOWN.
- Source acronyms not mapped to a target (including VT/VFib from this source vocabulary) do not generate labels. Original source labels and provenance fields remain available through the master record type.

### Internal class indices

| Head | Internal mapping |
|---|---|
| Rhythm | 0 NSR, 1 sinus tachycardia, 2 sinus bradycardia, 3 SVT, 4 VT, 5 VFib, 6 AFib |
| PVC | 0 absent, 1 present |
| PAC | 0 absent, 1 present |
| BBB | 0 none, 1 RBBB, 2 LBBB |
| AV block | 0 none, 1 first degree, 2 Mobitz I, 3 Mobitz II, 4 complete |
| ST elevation | 0 absent, 1 present |
| All heads | -1 UNKNOWN / unavailable |

For this Shaoxing adapter, only explicitly observed positive binary source codes are assigned 1. The internal 0 values are reserved for a future dataset mapping that can justify absence; this adapter does not assign them.

The adapter accepts the following local source acronyms and corresponding SNOMED CT codes from `ConditionNames_SNOMED-CT.csv`:

| Source acronym | Native SNOMED CT | Target |
|---|---:|---|
| SR | 426783006 | Rhythm 0 (NSR) |
| ST | 427084000 | Rhythm 1 (sinus tachycardia) |
| SB | 426177001 | Rhythm 2 (sinus bradycardia) |
| SVT | 426761007 | Rhythm 3 (SVT) |
| AFIB | 164889003 | Rhythm 6 (AFib) |
| VPB | 17338001 | PVC 1 (present) |
| APB | 284470004 | PAC 1 (present) |
| RBBB | 59118001 | BBB 1 (RBBB) |
| LBBB | 164909002 | BBB 2 (LBBB) |
| 1AVB | 270492004 | AV block 1 (first degree) |
| 2AVB1 | 54016002 | AV block 2 (Mobitz I) |
| 2AVB2 | 28189009 | AV block 3 (Mobitz II) |
| 3AVB | 27885002 | AV block 4 (complete) |
| STE | 164930006 | ST elevation 1 (present), following `PLAN.md` |

Other source codes—including the general `2AVB` code and rhythm classes not present in the Shaoxing vocabulary—are left unmapped pending an approved interpretation.

### Files

- `src/ecg_classifier/__init__.py`
- `src/ecg_classifier/labels.py`
- `tests/test_labels.py`
- `docs/M1_M2_REPORT.md`

### Acceptance criteria

- One schema and documented class-index mapping: **passed**.
- UNKNOWN handling and conservative label mapping: **passed**.
- Unit coverage for mapped, missing, conflicting, and invalid labels: **passed** (see validation in completion report).
- Dataset mappings for Leipzig/PTB-XL/MIMIC-IV-ECG: **not implemented** because `PLAN.md` does not specify reviewed source-code mappings; their targets remain UNKNOWN until mappings are approved.
- Clinical interpretation of Shaoxing `STE`: **needs review**. The project plan maps STE to ST elevation, while the local dictionary expands it as “ST extension.” The adapter follows the plan and preserves the issue for project-owner review.

## Remaining work

M3 preprocessing is documented in `docs/M3_REPORT.md`. Its smoke validation does not replace full-corpus conversion or corpus-wide QC.

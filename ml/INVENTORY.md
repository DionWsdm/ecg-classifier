# Dataset Inventory

Audit basis: files currently present under `datasets/raw/` on 2026-11-01. File counts are local inventory counts, not dataset completeness or eligibility claims. The audit does not load waveform payloads. Licensing/access terms must be rechecked against the supplied license and source terms before redistribution or clinical/research use.

## 1. Shaoxing-Ningbo / Chapman

- **Status:** Present locally.
- **Raw path:** `datasets/raw/shaoxing/` (the prior `data/raw/shaoxing/` path was incorrect).
- **Observed structure:** `WFDBRecords/` with 46 group directories and nested record folders; `RECORDS` lists 452 record-group directories (not ECG records); `ConditionNames_SNOMED-CT.csv`; `LICENSE.txt`; `SHA256SUMS.txt`.
- **Observed files:** 45,152 `.hea` headers and 45,152 `.mat` signal files. The project also has 45,150 `.npy` files under `datasets/processed/shaoxing/`; these are derived files and are not a substitute for the raw source.
- **Signal format:** WFDB headers referencing MATLAB `.mat` payloads. A spot-checked header declares 12 leads, 500 Hz, 5,000 samples (10 seconds), with lead order I, II, III, aVR, aVL, aVF, V1–V6 and gain shown as 1000/mV. This is a spot check, not proof for all records.
- **Record/patient identifiers:** Source record IDs such as `JS00001` are present. A separately verified patient crosswalk was not found in the inspected structure; do not use the record ID as a patient ID without confirming the dataset's subject-level relationship.
- **Label source/vocabulary:** `#Dx` lines in WFDB headers contain SNOMED CT identifiers; `ConditionNames_SNOMED-CT.csv` maps the corresponding acronyms and SNOMED CT identifiers. Its first CSV header cell reads `Acronym Name` although data rows contain acronym, full name, and SNOMED CT fields. Relevant planned acronyms include SR, ST, SB, SVT, AFIB, VPB, APB, RBBB, LBBB, 1AVB, 2AVB1, 2AVB2, 3AVB, and STE. The dictionary expands STE as “ST extension,” while `PLAN.md` maps it to ST elevation; that clinical interpretation needs source-owner review.
- **License/access:** `datasets/raw/shaoxing/LICENSE.txt` contains Creative Commons Attribution 4.0 text. Retain attribution and verify the source-specific terms.
- **Known audit issue:** `datasets/audits_outputs/shaoxing_failed_headers.csv` records a header parse failure for `JS01052.hea` (`1000/mV` was parsed as an integer by an earlier process). The current raw header count and processed `.npy` count also differ; reconcile before using processed records.
- **Not yet audited:** Complete header validity, waveform dimensions, actual units per record, clipping, missing leads, and label distribution.

## 2. Leipzig Heart Center

- **Status:** Present locally.
- **Raw path:** `datasets/raw/leipzig/`.
- **Observed structure:** Flat collection of WFDB `.hea`, `.dat`, and `.atr` files plus `RECORDS`, adult/children subject tables, dataset metadata, documentation, checksums, annotator information, and `LICENSE.txt`.
- **Observed files:** 39 `.hea`, 39 `.dat`, and 39 `.atr` files; `RECORDS` lists 39 recording IDs. Adult and child subject tables list 10 and 29 rows respectively (39 subjects). `dataset_info.csv` has 55 data rows; reconcile its role with the recording list before using it as a record manifest.
- **Signal format:** WFDB. Documentation states 977 Hz and 12 standard ECG leads plus additional intracardiac electrogram channels (which vary by recording). Select the standard 12 leads explicitly; do not assume the first 12 channels or every header has identical channel layout without inspecting headers.
- **Labels:** Expert beat and rhythm annotations in `.atr`; source documentation lists RBBB, LBBB, first-degree AV block and rhythm/beat annotations including SVT/VT. These are event/beat annotations, not automatically record-level targets for all six heads.
- **License/access:** `datasets/raw/leipzig/LICENSE.txt` identifies ODC Attribution License (ODC-By). Review applicable terms and attribution requirements.
- **Not yet audited:** Per-record sampling/channel layouts, annotation vocabulary in the actual WFDB files, and conversion to record-level labels.

## 3. MIMIC-IV-ECG

- **Status:** Not downloaded; `datasets/raw/mimic_iv_ecg/` is absent.
- **Expected path:** `datasets/raw/mimic_iv_ecg/`.
- **Format, counts, labels, and signal metadata:** Not inspected because files are absent; do not treat the approximate counts or label coverage in `PLAN.md` as locally verified facts.
- **Access:** Not verified locally because the dataset is absent. Confirm and follow the source's current access requirements before acquisition.
- **Milestone behavior:** Audit and harmonization utilities represent this dataset as unavailable and continue without raising an error.

## 4. PTB-XL

- **Status:** Present locally.
- **Raw path:** `datasets/raw/ptb_xl/` (the prior `data/raw/ptb_xl/` path was incorrect).
- **Observed structure:** `ptbxl_database.csv`, `scp_statements.csv`, `records100/`, `records500/`, `RECORDS`, version changelogs, example script, checksums, and `LICENSE.txt`.
- **Observed database rows:** 21,799 data rows in `ptbxl_database.csv`. The two signal trees represent low- and high-resolution WFDB recordings; records use `_lr` and `_hr` filename fields. The local directory contains 21,799 headers in each tree.
- **Sampling rate:** 100 Hz and 500 Hz, consistent with the directory names and source database fields. Validate per-record metadata before processing.
- **Record/patient identifiers:** `ecg_id` and `patient_id` fields are present in `ptbxl_database.csv`; preserve both and use patient IDs for splitting.
- **Label source:** `scp_codes` in `ptbxl_database.csv`, interpreted with `scp_statements.csv`. The PTB-XL statements are not automatically equivalent to the project's six target labels; explicit reviewed mappings are still required.
- **License/access:** `datasets/raw/ptb_xl/LICENSE.txt` contains ODC Attribution License (ODC-By) text. Verify dataset-specific terms and attribution.
- **Not yet audited:** Per-record signal integrity, complete label coverage and validated mappings to the six project heads.

## 5. Audit checklist and limitations

- [x] Correct local raw paths and presence/absence recorded.
- [x] File formats, metadata sources, source record/patient key availability, sampling-rate claims, label sources, and local license files recorded where inspectable.
- [x] Missing MIMIC-IV-ECG handled as an unavailable optional source.
- [ ] Confirm license/access obligations for the intended use of each source.
- [ ] Audit all headers, waveform dimensions, units, lead order, and signal quality before preprocessing.
- [ ] Verify dataset patient crosswalks and duplicate records before patient-level splitting.
- [ ] Review and approve dataset-specific mappings for Leipzig, PTB-XL, and MIMIC-IV-ECG.

Run the lightweight filesystem audit with `python scripts/audit_datasets.py`. It writes no data unless `--output` is provided and never loads signal payloads.

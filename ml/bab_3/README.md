# BAB III: Penyajian Raw Data

Generate 12-lead raw ECG plots, numeric ADC/mV examples, and local dataset information with:

```powershell
python bab_3/penyajian.py
```

Artifacts are written to `bab_3/generated_raw_data/` by default:

- `raw_ecg_12lead_<dataset>_<record>.png`: first 10 seconds (or the full record if shorter), before filtering/resampling/normalization.
- `raw_samples_<dataset>_<record>_digital.csv`: first rows as ADC integer counts in standard lead order.
- `raw_samples_<dataset>_<record>_mV.csv`: same rows converted to mV using source header gain and baseline.
- `dataset_information.json`: counts, source sampling rates, duration and lead metadata, patient counts where verified, and label vocabulary/frequencies.
- `raw_data_overview.md`: ready-to-review written summary with embedded figures and numeric-file links.

Choose one dataset with `--dataset shaoxing`, `--dataset leipzig`, or `--dataset ptb_xl`; choose another destination with `--output-dir`; change the numeric sample count with `--numeric-rows`.

The script scans local text headers and dataset metadata, but loads only a short waveform window per example. It does not apply preprocessing. Shaoxing patient count is not presented as verified because a local patient crosswalk was not found; the report distinguishes the count stated in `PLAN.md` from locally verified patient IDs.

Generate the raw-versus-filtered comparison for the target **Data diapakan — filtering** with:

```powershell
python scripts/compare_ecg_filtering.py
```

Artifacts are written to `bab_3/generated_data_filtering/` by default. The script uses the M3 Butterworth bandpass configuration (order 4, 0.05–40 Hz), designs the filter using each source header's native sampling rate, and applies zero-phase `sosfiltfilt` before resampling or normalization. It reads only a 10-second example window from each locally available dataset and leaves the raw files unchanged. Use `--dataset shaoxing`, `--dataset leipzig`, or `--dataset ptb_xl` for one example, and `--output-dir` to change the destination.

Run the F0/F1/F2 filter pilot on the same fixed raw records with:

```powershell
python scripts/evaluate_filter_variants.py
```

Filter candidates are specified in `configs/filter_config.yaml`; the numeric band, per-record source sampling rate, zero-phase mode, odd-reflection edge handling, and 3-second padding are shared across variants. Family-specific order/tap/attenuation values are explicit pilot candidates and are not final research settings. The pilot writes `reports/filter_comparison.md`, `reports/filter_comparison_summary.csv`, and raw-versus-filtered comparison figures into `bab_3/generated_data_filtering/` without replacing the earlier Butterworth artifacts. It does not train a model or write filtered datasets.

Generate the sampling-rate and fixed-window reports with:

```powershell
python scripts/report_resampling_segmentation.py
```

Artifacts are written to `bab_3/generated_resampling_segmentation/`. The report shows source and target rates, the resampling ratio, native and output sample counts, selected time window, and `[12, 5000]` output shape. It reads only one 10-second window per selected example. Normalization uses per-lead training-set statistics by project-owner choice.

Create the approved patient-level split, then fit and report training-only normalization statistics:

```powershell
python scripts/create_patient_split.py
python scripts/report_normalization.py
```

The current split and summary are stored as `datasets/splits/m3_patient_split_record_id_proxy.jsonl` and `datasets/splits/m3_patient_split_record_id_proxy_summary.json`. They include Shaoxing with `patient_id` set to the WFDB header `record_id` according to the project owner's instruction. The updated normalization report and figures are in `bab_3/generated_normalization_recordid_proxy/`. `configs/preprocessing.json` now uses per-lead statistics fitted only on the new training split; the generated config `configs/preprocessing_train_stats_m3_all_recordid_proxy.json` preserves the fit used. To materialize normalized signals, pass that config and a new output root to `scripts/preprocess_datasets.py` so the existing M3 outputs are not overwritten. The prior Leipzig/PTB-XL-only split, report, and config remain available as earlier artifacts.

Generate exploratory features from original raw ECGs with:

```powershell
python scripts/extract_ecg_features.py
```

Outputs are written to `bab_3/generated_feature_extraction_all_leads/`. Basic per-lead amplitudes are measured before filtering and normalization. R-peak, heart-rate, RR, and QRS features are extracted independently for each standard ECG lead using a filtered analysis copy; the waveform table has one row per record × lead and explicit success/failure status. `feature_preview.csv` contains all 12 leads for Shaoxing record `JS00001`, with every waveform feature column joined to its matching lead. The earlier `bab_3/generated_feature_extraction/` artifacts preserve the former Lead-II-only extraction. Use `--limit 10` for an initial bounded run or `--dataset` to select one corpus.

Run feature extraction on the fixed RAW/F0/F1/F2 filter pilot records with:

```powershell
python scripts/extract_filtered_feature_variants.py
```

This pilot writes separate feature folders in `bab_3/generated_feature_variants_pilot_validated/{raw,f0,f1,f2}/` and validation reports in `reports/filtered_feature_extraction.md` and `reports/filtered_feature_validation.csv`. Each condition has its own per-lead amplitude CSV, per-lead waveform CSV, and metadata sidecar with its filter configuration. Only Shaoxing `JS00001`, Leipzig `x001`, and PTB-XL `00001_hr` are processed; the script refuses to overwrite an existing output directory. It does not materialize full-dataset filtered signals or train a model.

Prepare and validate the M4 RAW baseline manifest (no model training):

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_m4_baseline.py
python scripts/validate_m4_manifest.py
```

M4 reuses the approved patient-level assignments in `datasets/splits/m3_patient_split_record_id_proxy.jsonl` and writes a label-enriched manifest to `datasets/splits/m4_baseline_raw_patient_split.jsonl`. The loader rereads raw WFDB sources without filtering, resamples to 500 Hz, and uses the approved train-only per-lead normalization statistics; existing M3 signal arrays and feature outputs are not model inputs or overwritten. M4 audit, label mapping, split distribution, and model summaries are in `reports/m4_*.md`. PyTorch model/loss tests require the optional `requirements-training.txt` dependency. No training is run in M4.

# M3 Preprocessing

## Contract

- Output: float32 NumPy arrays shaped `[12, 5000]`, lead order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`, and 500 Hz.
- Source units must be explicitly declared as mV. WFDB digital values are converted with each channel's gain and baseline before filtering.
- Baseline filter: configurable fourth-order Butterworth, zero-phase forward/backward, 0.05–40 Hz. Normalization defaults to `none` to retain calibrated amplitudes and ST morphology. `fixed_per_lead` requires 12 explicitly supplied training-set means and standard deviations; record-wise normalization is not provided.
- The fixed window starts at 0 seconds by default. Longer records use that deterministic crop; shorter records are rejected. Set `window_start_seconds` to choose another fixed window.
- Available native readers cover the formats observed in the three datasets: Shaoxing MATLAB `val` arrays referenced by WFDB headers, WFDB 16-bit PTB-XL, and WFDB 24-bit Leipzig. Unsupported formats, mixed-file records, missing leads, unknown units, and malformed headers are recorded as rejected records.

## Quality checks and provenance

The pipeline records per-lead range, standard deviation, saturation fraction, and high-frequency residual RMS. Defaults reject a record for a near-flat lead, saturation at/above 1%, peak amplitude above 20 mV, or high-frequency residual RMS above 5 mV. The thresholds are configurable. The per-record QC stream includes accepted/rejected state, warnings, measurements, or error reason.

Each accepted record has a JSONL manifest row with record and patient identifiers when available, source paths and sampling rate, window offsets, labels for Shaoxing, normalization parameters, processing version, configuration hash, header hash, input-window hash, and output-array hash. Shaoxing patient IDs remain null because an independently verified patient crosswalk was not identified. Leipzig and PTB-XL IDs are read from their supplied subject/database tables.

Outputs are isolated under `datasets/processed/m3/{shaoxing,leipzig,ptb_xl}/`, preserving existing `datasets/processed/shaoxing/` files. The tool refuses to overwrite prior M3 outputs. Use a new output root for a distinct preprocessing config.

## Run

Install `requirements.txt`, then process one dataset or all three:

```powershell
python scripts/preprocess_datasets.py --dataset shaoxing
python scripts/preprocess_datasets.py --dataset leipzig
python scripts/preprocess_datasets.py --dataset ptb_xl
```

Use `--limit 1 --output-root datasets/audits_outputs/m3_smoke` for a small validation run. A full Shaoxing/PTB-XL conversion writes many gigabytes of derived arrays, so the full-corpus run should be planned separately.

PTB-XL uses its 500 Hz `records500/` tree. PTB-XL `patient_id` values and Leipzig subject IDs are preserved from source metadata. Labels for Leipzig and PTB-XL remain UNKNOWN until their source mapping is reviewed.

## Limitations

- The start-window crop is deterministic but may not contain a rare event in a long Leipzig recording. Annotation-aligned window selection is a future data/label decision.
- This milestone validates a representative waveform from each corpus; running the CLI across all headers is required to produce full-corpus rejection and QC statistics.
- The thresholds and 0.05 Hz high-pass setting need validation against ST morphology and corpus-specific signal distributions before training.
- Native readers intentionally reject formats outside the observed 16/24-bit WFDB and Shaoxing `.mat` layouts rather than guessing.

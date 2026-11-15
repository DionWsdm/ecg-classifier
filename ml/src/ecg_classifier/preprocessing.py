"""Deterministic 12-lead ECG ingestion and preprocessing for milestone M3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

from ecg_classifier.labels import LabelTargets, harmonize_shaoxing


LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
PROCESSING_VERSION = "m3-1.1.0"


@dataclass(frozen=True)
class PreprocessingConfig:
    target_sampling_rate_hz: int = 500
    duration_seconds: float = 10.0
    lead_order: tuple[str, ...] = LEAD_ORDER
    window_start_seconds: float = 0.0
    filter_enabled: bool = True
    highpass_hz: float = 0.05
    lowpass_hz: float = 40.0
    filter_order: int = 4
    normalization: str = "none"
    normalization_mean_mv: tuple[float, ...] = ()
    normalization_std_mv: tuple[float, ...] = ()
    saturation_fraction_threshold: float = 0.01
    flat_std_threshold_mv: float = 0.0001
    max_absolute_amplitude_mv: float = 20.0
    max_high_frequency_rms_mv: float = 5.0

    def __post_init__(self) -> None:
        if self.target_sampling_rate_hz != 500 or self.duration_seconds != 10.0:
            raise ValueError("PLAN.md fixes standardized records at 500 Hz and 10 seconds")
        if tuple(self.lead_order) != LEAD_ORDER:
            raise ValueError(f"lead_order must match the project order: {LEAD_ORDER}")
        if self.window_start_seconds < 0:
            raise ValueError("window_start_seconds cannot be negative")
        if self.filter_enabled and not (0 < self.highpass_hz < self.lowpass_hz):
            raise ValueError("Filter frequencies must satisfy 0 < highpass < lowpass")
        if self.normalization not in {"none", "fixed_per_lead"}:
            raise ValueError("normalization must be 'none' or 'fixed_per_lead'")
        if self.normalization == "fixed_per_lead":
            if len(self.normalization_mean_mv) != 12 or len(self.normalization_std_mv) != 12:
                raise ValueError("fixed_per_lead normalization requires 12 means and standard deviations")
            if any(value <= 0 for value in self.normalization_std_mv):
                raise ValueError("Normalization standard deviations must be positive")
        if not 0 <= self.saturation_fraction_threshold <= 1:
            raise ValueError("saturation_fraction_threshold must be between 0 and 1")
        if min(
            self.flat_std_threshold_mv,
            self.max_absolute_amplitude_mv,
            self.max_high_frequency_rms_mv,
        ) <= 0:
            raise ValueError("QC amplitude and noise thresholds must be positive")

    @property
    def target_samples(self) -> int:
        return int(round(self.target_sampling_rate_hz * self.duration_seconds))


@dataclass(frozen=True)
class SignalSpec:
    filename: str
    format_token: str
    format_code: int
    gain: float
    baseline: int
    units: str
    lead_name: str


@dataclass(frozen=True)
class RecordHeader:
    record_id: str
    signal_count: int
    sampling_rate_hz: float
    sample_count: int
    signals: tuple[SignalSpec, ...]
    comments: tuple[str, ...] = ()


@dataclass
class QualityReport:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    lead_statistics: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class ProcessedRecord:
    record_id: str
    patient_id: str | None
    dataset: str
    signal: np.ndarray
    labels: LabelTargets
    source_record_id: str
    source_header_path: str
    source_signal_path: str
    original_sampling_rate_hz: float
    source_window_start_sample: int
    source_window_sample_count: int
    source_header_sha256: str
    source_window_sha256: str
    config_sha256: str
    quality: QualityReport
    normalization_parameters: dict[str, list[float]] | None


class RecordRejected(ValueError):
    """A source record cannot be safely standardized under the active config."""


def load_config(path: Path) -> PreprocessingConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "lead_order" in raw:
        raw["lead_order"] = tuple(raw["lead_order"])
    for key in ("normalization_mean_mv", "normalization_std_mv"):
        if key in raw:
            raw[key] = tuple(raw[key])
    return PreprocessingConfig(**raw)


def parse_wfdb_header(path: Path) -> RecordHeader:
    """Parse the supported WFDB header subset and verify every lead definition."""

    lines = path.read_text(encoding="ascii", errors="replace").splitlines()
    content = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not content:
        raise ValueError("empty WFDB header")
    first = content[0].split()
    if len(first) < 3:
        raise ValueError("WFDB record line must specify record id, signal count, and sampling rate")
    signal_count = int(first[1])
    sampling_rate = _parse_frequency(first[2])
    sample_count = int(first[3]) if len(first) > 3 else 0
    if signal_count <= 0 or sampling_rate <= 0 or sample_count <= 0:
        raise ValueError("WFDB header has invalid signal count, sampling rate, or sample count")
    if len(content) < signal_count + 1:
        raise ValueError(f"header declares {signal_count} leads but contains only {len(content) - 1} lead lines")

    specs: list[SignalSpec] = []
    for line_number, line in enumerate(content[1 : signal_count + 1], start=2):
        fields = line.split()
        if len(fields) < 9:
            raise ValueError(f"signal line {line_number} is incomplete")
        fmt_token = fields[1]
        fmt_match = re.match(r"^(\d+)", fmt_token)
        if not fmt_match:
            raise ValueError(f"unsupported WFDB format token {fmt_token!r}")
        format_code = int(fmt_match.group(1))
        gain_match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\((-?\d+)\))?(?:/(\S+))?", fields[2])
        if not gain_match:
            raise ValueError(f"invalid gain/units field {fields[2]!r}")
        gain = float(gain_match.group(1))
        units = (gain_match.group(3) or "").strip()
        adc_zero = int(fields[4])
        baseline = int(gain_match.group(2)) if gain_match.group(2) is not None else adc_zero
        if gain == 0:
            raise ValueError(f"zero ADC gain on lead line {line_number}")
        lead_name = _canonical_lead(fields[8])
        specs.append(SignalSpec(fields[0], fmt_token, format_code, gain, baseline, units, lead_name))

    if len({spec.lead_name for spec in specs}) != len(specs):
        raise ValueError("duplicate lead names in header")
    return RecordHeader(first[0], signal_count, sampling_rate, sample_count, tuple(specs))


def decode_wfdb_24(raw: bytes, sample_count: int, signal_count: int) -> np.ndarray:
    """Decode multiplexed WFDB format 24 into [samples, channels] signed integers."""

    expected_bytes = sample_count * signal_count * 3
    if len(raw) != expected_bytes:
        raise ValueError(f"format 24 payload has {len(raw)} bytes; expected {expected_bytes}")
    triples = np.frombuffer(raw, dtype=np.uint8).reshape(sample_count, signal_count, 3).astype(np.int32)
    values = triples[:, :, 0] | (triples[:, :, 1] << 8) | (triples[:, :, 2] << 16)
    negative = (values & 0x800000) != 0
    values[negative] -= 1 << 24
    return values


def read_digital_window(header_path: Path, header: RecordHeader, start_sample: int, sample_count: int) -> tuple[np.ndarray, Path]:
    """Read only the requested source window, without loading long recordings."""

    if start_sample < 0 or sample_count <= 0 or start_sample + sample_count > header.sample_count:
        raise ValueError("requested source window is outside the record")
    source_files = {spec.filename for spec in header.signals}
    if len(source_files) != 1:
        raise ValueError("records with multiple signal payload files are not supported")
    payload_path = header_path.parent / next(iter(source_files))
    if not payload_path.is_file():
        raise FileNotFoundError(f"signal payload not found: {payload_path}")

    if payload_path.suffix.lower() == ".mat":
        if any(spec.format_code not in (16, 24) for spec in header.signals):
            raise ValueError("unsupported MATLAB-backed WFDB format")
        mat = loadmat(payload_path, variable_names=["val"])
        if "val" not in mat:
            raise ValueError("MATLAB signal file has no 'val' array")
        values = np.asarray(mat["val"])
        if values.ndim != 2:
            raise ValueError("MATLAB 'val' must be a 2D matrix")
        if values.shape[0] == header.signal_count:
            digital = values[:, start_sample : start_sample + sample_count].T
        elif values.shape[1] == header.signal_count:
            digital = values[start_sample : start_sample + sample_count, :]
        else:
            raise ValueError(f"MATLAB signal shape {values.shape} does not match {header.signal_count} declared leads")
        if digital.shape != (sample_count, header.signal_count):
            raise ValueError("MATLAB signal is shorter than declared in its header")
        return np.asarray(digital, dtype=np.int32), payload_path

    formats = {spec.format_code for spec in header.signals}
    if len(formats) != 1:
        raise ValueError("mixed-format multiplexed records are not supported")
    format_code = next(iter(formats))
    if format_code not in (16, 24):
        raise ValueError(f"WFDB format {format_code} is not supported by the local reader")
    bytes_per_sample = 2 if format_code == 16 else 3
    offset = start_sample * header.signal_count * bytes_per_sample
    expected_bytes = sample_count * header.signal_count * bytes_per_sample
    with payload_path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(expected_bytes)
    if len(raw) != expected_bytes:
        raise ValueError(f"truncated signal payload: got {len(raw)} bytes, expected {expected_bytes}")
    if format_code == 16:
        digital = np.frombuffer(raw, dtype="<i2").reshape(sample_count, header.signal_count).astype(np.int32)
    else:
        digital = decode_wfdb_24(raw, sample_count, header.signal_count)
    return digital, payload_path


def process_record(
    header_path: Path,
    dataset: str,
    config: PreprocessingConfig,
    patient_id: str | None = None,
) -> ProcessedRecord:
    """Read, validate, standardize, filter, resample, and quality-check one record."""

    header_path = header_path.resolve()
    header = parse_wfdb_header(header_path)
    if dataset.lower() in {"shaoxing", "shaoxing-nb", "shaoxing_ningbo"}:
        # Project-owner rule: use the record ID declared in the WFDB header as
        # Shaoxing's patient ID proxy when the corpus has no local patient crosswalk.
        patient_id = header.record_id
    lead_indexes = _lead_indexes(header, config.lead_order)
    if any(spec.units.lower() != "mv" for spec in header.signals):
        units = sorted({spec.units or "unspecified" for spec in header.signals})
        raise ValueError(f"amplitude units must be explicitly mV; found {units}")
    if config.filter_enabled and config.lowpass_hz >= header.sampling_rate_hz / 2:
        raise ValueError("configured lowpass frequency must be below the source Nyquist frequency")

    start_sample = int(round(config.window_start_seconds * header.sampling_rate_hz))
    source_samples = int(round(config.duration_seconds * header.sampling_rate_hz))
    if start_sample + source_samples > header.sample_count:
        raise ValueError(
            f"record is too short for {config.duration_seconds:g}s window at "
            f"{config.window_start_seconds:g}s (has {header.sample_count / header.sampling_rate_hz:.3f}s)"
        )
    digital, payload_path = read_digital_window(header_path, header, start_sample, source_samples)
    if not np.isfinite(digital).all():
        raise ValueError("signal payload contains non-finite digital values")
    source_window_sha256 = hashlib.sha256(np.asarray(digital, dtype="<i4").tobytes()).hexdigest()

    digital = digital[:, lead_indexes]
    ordered_specs = [header.signals[index] for index in lead_indexes]
    signal_mv = np.stack(
        [(digital[:, index].astype(np.float64) - spec.baseline) / spec.gain for index, spec in enumerate(ordered_specs)],
        axis=0,
    )
    saturation = _saturation_fractions(digital, ordered_specs)
    quality = _assess_quality(signal_mv, digital, ordered_specs, config, saturation, header.sampling_rate_hz)
    if quality.reasons:
        quality.accepted = False
        raise RecordRejected("; ".join(quality.reasons))

    if config.filter_enabled:
        signal_mv = _filter_ecg(signal_mv, header.sampling_rate_hz, config)
    divisor = math.gcd(config.target_sampling_rate_hz, int(round(header.sampling_rate_hz)))
    up = config.target_sampling_rate_hz // divisor
    down = int(round(header.sampling_rate_hz)) // divisor
    standardized = resample_poly(signal_mv, up=up, down=down, axis=1)
    if standardized.shape[1] < config.target_samples:
        raise ValueError(f"resampling yielded {standardized.shape[1]} samples, expected {config.target_samples}")
    standardized = standardized[:, : config.target_samples]
    normalization_parameters = None
    if config.normalization == "fixed_per_lead":
        means = np.asarray(config.normalization_mean_mv, dtype=np.float64)[:, None]
        stds = np.asarray(config.normalization_std_mv, dtype=np.float64)[:, None]
        standardized = (standardized - means) / stds
        normalization_parameters = {"mean_mv": list(config.normalization_mean_mv), "std_mv": list(config.normalization_std_mv)}

    standardized = np.asarray(standardized, dtype=np.float32)
    if standardized.shape != (12, config.target_samples):
        raise ValueError(f"internal shape error: got {standardized.shape}")
    if not np.isfinite(standardized).all():
        raise ValueError("processed waveform contains non-finite values")

    labels = _labels_from_header(header_path) if dataset.lower() in {"shaoxing", "shaoxing-nb", "shaoxing_ningbo"} else LabelTargets()
    return ProcessedRecord(
        record_id=header.record_id,
        patient_id=patient_id,
        dataset=dataset.upper(),
        signal=standardized,
        labels=labels,
        source_record_id=header.record_id,
        source_header_path=header_path.as_posix(),
        source_signal_path=payload_path.as_posix(),
        original_sampling_rate_hz=header.sampling_rate_hz,
        source_window_start_sample=start_sample,
        source_window_sample_count=source_samples,
        source_header_sha256=hashlib.sha256(header_path.read_bytes()).hexdigest(),
        source_window_sha256=source_window_sha256,
        config_sha256=config_sha256(config),
        quality=quality,
        normalization_parameters=normalization_parameters,
    )


def _filter_ecg(signal_mv: np.ndarray, sampling_rate_hz: float, config: PreprocessingConfig) -> np.ndarray:
    sos = butter(
        config.filter_order,
        [config.highpass_hz, config.lowpass_hz],
        btype="bandpass",
        fs=sampling_rate_hz,
        output="sos",
    )
    return sosfiltfilt(sos, signal_mv, axis=1)


def _assess_quality(
    signal_mv: np.ndarray,
    digital: np.ndarray,
    ordered_specs: list[SignalSpec],
    config: PreprocessingConfig,
    saturation: dict[str, float],
    sampling_rate_hz: float,
) -> QualityReport:
    reasons: list[str] = []
    warnings: list[str] = []
    stats: dict[str, dict[str, float]] = {}
    if not np.isfinite(signal_mv).all():
        reasons.append("non_finite_signal")
        return QualityReport(False, reasons, warnings, stats)
    for index, (lead, spec) in enumerate(zip(config.lead_order, ordered_specs)):
        lead_signal = signal_mv[index]
        peak = float(np.max(np.abs(lead_signal)))
        std = float(np.std(lead_signal))
        saturation_fraction = float(saturation[lead])
        bit_depth = spec.format_code
        # A packed MATLAB header may say 16+24; its loaded matrix dtype is 16 bit.
        if spec.format_token == "16+24":
            bit_depth = 16
        max_code = (1 << (bit_depth - 1)) - 1
        min_code = -(1 << (bit_depth - 1))
        rail_fraction = float(np.mean((digital[:, index] == max_code) | (digital[:, index] == min_code)))
        noise_rms = _high_frequency_rms(lead_signal, sampling_rate_hz=sampling_rate_hz)
        stats[lead] = {
            "mean_mv": float(np.mean(lead_signal)),
            "std_mv": std,
            "peak_abs_mv": peak,
            "saturation_fraction": saturation_fraction,
            "high_frequency_rms_mv": noise_rms,
        }
        if std <= config.flat_std_threshold_mv:
            reasons.append(f"near_flat:{lead}")
        if saturation_fraction >= config.saturation_fraction_threshold:
            reasons.append(f"saturation:{lead}")
        if rail_fraction > 0 and saturation_fraction < config.saturation_fraction_threshold:
            warnings.append(f"rail_samples_below_rejection_threshold:{lead}")
        if peak > config.max_absolute_amplitude_mv:
            reasons.append(f"amplitude_anomaly:{lead}")
        if noise_rms > config.max_high_frequency_rms_mv:
            reasons.append(f"extreme_high_frequency_noise:{lead}")
    return QualityReport(not reasons, reasons, warnings, stats)


def _high_frequency_rms(signal_mv: np.ndarray, sampling_rate_hz: int) -> float:
    cutoff = min(40.0, sampling_rate_hz * 0.4)
    if cutoff <= 0:
        return 0.0
    sos = butter(4, cutoff, btype="lowpass", fs=sampling_rate_hz, output="sos")
    low_frequency = sosfiltfilt(sos, signal_mv)
    return float(np.sqrt(np.mean(np.square(signal_mv - low_frequency))))


def _saturation_fractions(digital: np.ndarray, specs: Iterable[SignalSpec]) -> dict[str, float]:
    fractions: dict[str, float] = {}
    for index, spec in enumerate(specs):
        bit_depth = 16 if spec.format_token == "16+24" else spec.format_code
        high = (1 << (bit_depth - 1)) - 1
        low = -(1 << (bit_depth - 1))
        fractions[spec.lead_name] = float(np.mean((digital[:, index] >= high) | (digital[:, index] <= low)))
    return fractions


def _lead_indexes(header: RecordHeader, required: tuple[str, ...]) -> list[int]:
    index_by_name = {spec.lead_name: index for index, spec in enumerate(header.signals)}
    missing = [lead for lead in required if lead not in index_by_name]
    if missing:
        raise ValueError(f"missing required ECG leads: {missing}")
    return [index_by_name[lead] for lead in required]


def _canonical_lead(value: str) -> str:
    normalized = value.strip().upper()
    aliases = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
    if normalized in aliases:
        return aliases[normalized]
    if normalized in {"I", "II", "III"}:
        return normalized
    if re.fullmatch(r"V[1-6]", normalized):
        return normalized
    return value.strip()


def _parse_frequency(token: str) -> float:
    match = re.match(r"^(\d+(?:\.\d+)?)", token)
    if not match:
        raise ValueError(f"invalid WFDB sampling rate {token!r}")
    return float(match.group(1))


def _labels_from_header(header_path: Path) -> LabelTargets:
    for line in header_path.read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("#Dx:"):
            codes = [value.strip() for value in line.partition(":")[2].split(",") if value.strip()]
            return harmonize_shaoxing(codes)
    return LabelTargets()


def config_sha256(config: PreprocessingConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def patient_lookup(dataset: str, raw_root: Path) -> dict[str, str]:
    """Read verified patient-to-record keys from local metadata when available."""

    result: dict[str, str] = {}
    if dataset == "ptb_xl":
        metadata = raw_root / "ptb_xl" / "ptbxl_database.csv"
        if metadata.exists():
            with metadata.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    record_path = row.get("filename_hr") or ""
                    record_id = Path(record_path).stem
                    patient_id = row.get("patient_id")
                    if record_id and patient_id:
                        result[record_id] = patient_id
    elif dataset == "leipzig":
        base = raw_root / "leipzig"
        for filename in ("adults-subject-info.csv", "children-subject-info.csv"):
            table = base / filename
            if table.exists():
                with table.open("r", encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        record_id = Path(row.get("file_name", "")).stem
                        patient_id = row.get("subject_id")
                        if record_id and patient_id:
                            result[record_id] = patient_id
    return result


def run_dataset(
    dataset: str,
    project_root: Path,
    output_root: Path,
    config: PreprocessingConfig,
    limit: int | None = None,
) -> dict[str, Any]:
    """Process a dataset into isolated M3 outputs and write manifests/QC reports."""

    raw_root = project_root / "datasets" / "raw"
    dataset_dir, headers = _dataset_headers(dataset, raw_root)
    if not dataset_dir.exists():
        return {"dataset": dataset, "status": "not_available", "processed": 0, "rejected": 0}
    if not headers:
        return {"dataset": dataset, "status": "no_headers", "processed": 0, "rejected": 0}
    if limit is not None:
        headers = headers[:limit]
    destination = output_root / dataset
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.jsonl"
    qc_path = destination / "qc_records.jsonl"
    config_path = destination / "preprocessing_config.json"
    summary_path = destination / "qc_summary.json"
    outputs_exist = any(path.exists() for path in (manifest_path, qc_path, config_path, summary_path))
    if outputs_exist:
        raise FileExistsError(f"refusing to overwrite existing M3 output: {destination}")
    config_path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")

    patients = patient_lookup(dataset, raw_root)
    processed_count = 0
    rejected_count = 0
    rejected: list[dict[str, str]] = []
    with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest, qc_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as qc_stream:
        for header_path in headers:
            record_id = header_path.stem
            if dataset == "ptb_xl":
                record_id = record_id.removesuffix("_hr")
            try:
                processed = process_record(header_path, dataset, config, patients.get(header_path.stem))
                output_path = destination / f"{_safe_filename(processed.record_id)}.npy"
                if output_path.exists():
                    raise FileExistsError(f"refusing to overwrite existing waveform: {output_path}")
                array_bytes = _numpy_file_bytes(processed.signal)
                output_path.write_bytes(array_bytes)
                row = _manifest_row(processed, output_path, hashlib.sha256(array_bytes).hexdigest())
                processed_count += 1
                qc_row = {
                    "record_id": processed.record_id,
                    "accepted": True,
                    "reasons": [],
                    "warnings": processed.quality.warnings,
                    "lead_statistics": processed.quality.lead_statistics,
                }
            except Exception as error:  # Every failed record is captured in QC instead of aborting the corpus.
                rejected_count += 1
                reason = f"{type(error).__name__}: {error}"
                rejected.append({"record_id": record_id, "reason": reason})
                row = None
                qc_row = {"record_id": record_id, "accepted": False, "reasons": [reason], "warnings": []}
            qc_stream.write(json.dumps(qc_row, ensure_ascii=False, sort_keys=True) + "\n")
            if row is not None:
                manifest.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "dataset": dataset.upper(),
        "processing_version": PROCESSING_VERSION,
        "status": "completed",
        "records_seen": len(headers),
        "selection_limit": limit,
        "is_partial_run": limit is not None,
        "processed": processed_count,
        "rejected": rejected_count,
        "rejected_records": rejected,
        "output_shape": [12, config.target_samples],
        "sampling_rate_hz": config.target_sampling_rate_hz,
        "lead_order": list(config.lead_order),
        "configuration_sha256": config_sha256(config),
        "window_policy": f"fixed {config.duration_seconds:g}s window starting at {config.window_start_seconds:g}s; short records rejected",
        "qc_records_path": qc_path.as_posix(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _dataset_headers(dataset: str, raw_root: Path) -> tuple[Path, list[Path]]:
    if dataset == "shaoxing":
        base = raw_root / "shaoxing"
        return base, sorted(base.rglob("*.hea")) if base.exists() else []
    if dataset == "leipzig":
        base = raw_root / "leipzig"
        return base, sorted(base.glob("*.hea")) if base.exists() else []
    if dataset == "ptb_xl":
        base = raw_root / "ptb_xl"
        signal_dir = base / "records500"
        return base, sorted(signal_dir.rglob("*_hr.hea")) if signal_dir.exists() else []
    raise ValueError(f"unsupported dataset {dataset!r}; choose shaoxing, leipzig, or ptb_xl")


def _manifest_row(record: ProcessedRecord, output_path: Path, output_sha256: str) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "patient_id": record.patient_id,
        "patient_id_source": (
            "wfdb_header_record_id (project_owner_directed_proxy)"
            if record.dataset == "SHAOXING"
            else ("source_dataset_metadata" if record.patient_id is not None else None)
        ),
        "dataset": record.dataset,
        "signal_path": output_path.as_posix(),
        "sampling_rate_hz": 500,
        "shape": list(record.signal.shape),
        "signal_units": "mV" if record.normalization_parameters is None else "normalized",
        "lead_order": list(LEAD_ORDER),
        "labels": asdict(record.labels),
        "source_record_id": record.source_record_id,
        "source_header_path": record.source_header_path,
        "source_signal_path": record.source_signal_path,
        "original_sampling_rate_hz": record.original_sampling_rate_hz,
        "source_window_start_sample": record.source_window_start_sample,
        "source_window_sample_count": record.source_window_sample_count,
        "source_header_sha256": record.source_header_sha256,
        "source_window_sha256": record.source_window_sha256,
        "processed_signal_sha256": output_sha256,
        "preprocessing_version": PROCESSING_VERSION,
        "preprocessing_config_sha256": record.config_sha256,
        "normalization_parameters": record.normalization_parameters,
    }


def _numpy_file_bytes(array: np.ndarray) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)

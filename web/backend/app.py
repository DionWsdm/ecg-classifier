from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "ml"
sys.path.insert(0, str(ML_ROOT))
sys.path.insert(0, str(ML_ROOT / "src"))

from preprocessing.filters import apply_filter_variant, load_filter_config  # noqa: E402
from scripts.extract_ecg_features import LEAD_ORDER, _detect_waveform_features, _lead_features  # noqa: E402
from scripts.extract_filtered_feature_variants import _sanitize_waveform_features  # noqa: E402

API_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = API_DIR / "config" / "model_registry.json"
FILTER_CONFIG_PATH = ML_ROOT / "configs" / "filter_config.yaml"
DEMO_SIGNAL_PATH = API_DIR.parent / "frontend" / "examples" / "ecg_signal_ptbxl_00002_hr_training.csv"
DISPLAY_NAMES = {
    "rhythm": "Rhythm",
    "pvc": "PVC / VES",
    "pac": "PAC / SVES",
    "bbb": "Bundle branch block",
    "av_block": "AV block",
    "st_elevation": "ST elevation",
}
FEATURES_BY_CONDITION = ("F0", "F1", "F2")
TARGET_FS = 500
TARGET_SAMPLES = 5_000
TARGET_DURATION_SECONDS = 10


class SignalRequest(BaseModel):
    sampling_rate_hz: float = Field(default=500, gt=0)
    lead_order: list[str]
    signal: list[list[float]]


class FeatureRequest(BaseModel):
    features_by_condition: dict[str, dict[str, float | None]]


@lru_cache(maxsize=1)
def _registry() -> dict[str, Any]:
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if data.get("selection_basis") != "validation_metrics" or data.get("test_metrics_used_for_selection") is not False:
        raise RuntimeError("Model registry must select models on validation metrics only")
    return data


@lru_cache(maxsize=1)
def _models() -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for task, selection in _registry()["heads"].items():
        path = ML_ROOT / selection["model_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact for {task} is missing: {path}")
        bundle = joblib.load(path)
        if bundle.get("task") != task or bundle.get("condition") != selection["condition"]:
            raise RuntimeError(f"Artifact/registry mismatch for task {task}")
        loaded[task] = bundle
    return loaded


@lru_cache(maxsize=1)
def _filters() -> dict[str, Any]:
    if not FILTER_CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Missing project filter config: {FILTER_CONFIG_PATH}")
    return load_filter_config(FILTER_CONFIG_PATH)


app = FastAPI(title="ECG Classifier", version="1.0.0", description="Research demonstration inference API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _metric_summary() -> list[dict[str, Any]]:
    result = []
    for task, row in _registry()["heads"].items():
        result.append({
            "task": task,
            "display_name": DISPLAY_NAMES[task],
            "condition": row["condition"],
            "algorithm": row["algorithm"],
            "validation_macro_f1": row["validation_macro_f1"],
            "test_macro_f1": row["test_macro_f1"],
            "supported_class_indices": row["supported_class_indices"],
            "unsupported_class_indices": row["unsupported_class_indices"],
            "selection_rule": row["selection_rule"],
        })
    return result


@app.get("/api/health")
def health() -> dict[str, Any]:
    missing = [
        str(ML_ROOT / row["model_path"])
        for row in _registry()["heads"].values()
        if not (ML_ROOT / row["model_path"]).is_file()
    ]
    return {"status": "ok" if not missing else "degraded", "model_count": 6 - len(missing), "missing_models": missing}


@app.get("/api/model-selection")
def model_selection() -> dict[str, Any]:
    return {"basis": "Validation macro-F1, with class coverage prioritized", "test_metrics_used_for_selection": False, "heads": _metric_summary()}


@lru_cache(maxsize=1)
def _find_demo_record() -> tuple[Path, np.ndarray, float]:
    if not DEMO_SIGNAL_PATH.is_file():
        raise FileNotFoundError(f"Bundled training-split demo signal is missing: {DEMO_SIGNAL_PATH}")
    with DEMO_SIGNAL_PATH.open("r", encoding="utf-8", newline="") as stream:
        header = stream.readline().strip().lstrip("\ufeff").split(",")
    if header != list(LEAD_ORDER):
        raise ValueError(f"Demo signal lead order must be {list(LEAD_ORDER)}")
    samples = np.loadtxt(DEMO_SIGNAL_PATH, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    if samples.shape != (TARGET_SAMPLES, len(LEAD_ORDER)) or not np.isfinite(samples).all():
        raise ValueError(f"Demo signal must contain {TARGET_SAMPLES} finite rows across 12 leads")
    # This bundled sample is real PTB-XL record 00002_hr from the M4 train split.
    return DEMO_SIGNAL_PATH, samples.T, float(TARGET_FS)


@app.get("/api/demo-signal")
def demo_signal() -> dict[str, Any]:
    try:
        _header, signal, fs = _find_demo_record()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Training-set demo signal unavailable: {error}") from error
    # Return a display-only trace; the inference endpoint loads the same fixed record again.
    indices = np.linspace(0, signal.shape[1] - 1, 700, dtype=int)
    return {
        "sampling_rate_hz": fs,
        "duration_seconds": signal.shape[1] / fs,
        "lead_order": list(LEAD_ORDER),
        "display_lead": "II",
        "display_units": "mV",
        "trace": np.round(signal[1, indices], 5).tolist(),
        "source": "actual record from the M4 training split",
    }


@app.post("/api/predict/demo")
def predict_demo() -> dict[str, Any]:
    try:
        _source, signal, fs = _find_demo_record()
        by_condition = _to_feature_map(signal, fs)
        indices = np.linspace(0, signal.shape[1] - 1, 700, dtype=int)
        return _predict(by_condition, "training_demo", {
            "sampling_rate_hz": fs,
            "sample_count": signal.shape[1],
            "duration_seconds": signal.shape[1] / fs,
            "lead_order": list(LEAD_ORDER),
            "display_lead": "II",
            "display_trace": np.round(signal[1, indices], 5).tolist(),
            "units": "mV",
            "filtering": list(FEATURES_BY_CONDITION),
        })
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not classify the bundled training-set ECG: {error}") from error


def _to_feature_map(signal: np.ndarray, fs: float) -> dict[str, dict[str, float | None]]:
    if signal.shape != (12, TARGET_SAMPLES):
        raise ValueError(f"Expected signal shape (12, {TARGET_SAMPLES}), got {signal.shape}")
    result: dict[str, dict[str, float | None]] = {}
    filter_config = _filters()
    feature_columns = {
        condition: list(next(bundle for task, bundle in _models().items() if _registry()["heads"][task]["condition"] == condition)["all_feature_names"])
        for condition in FEATURES_BY_CONDITION
    }
    for condition in FEATURES_BY_CONDITION:
        conditioned = apply_filter_variant(signal, fs, condition, filter_config)
        flat: dict[str, float | None] = {}
        for lead_index, lead_name in enumerate(LEAD_ORDER):
            lead_signal = conditioned[lead_index]
            statistics = _lead_features(lead_signal)
            waveform = _sanitize_waveform_features(_detect_waveform_features(lead_signal, fs))
            for column in feature_columns[condition]:
                lead, feature = column.split("__", 1)
                if lead != lead_name:
                    continue
                value: Any = statistics.get(feature)
                if feature in waveform:
                    value = waveform[feature]
                    if feature in {"qrs_valid_beat_count", "median_qrs_duration_ms"} and waveform.get("qrs_detection_status") != "success":
                        value = None
                elif feature not in statistics:
                    value = None
                flat[column] = None if value in (None, "") else float(value)
        result[condition] = flat
    return result


def _validate_feature_inputs(by_condition: dict[str, dict[str, float | None]]) -> dict[str, dict[str, float | None]]:
    if not by_condition:
        raise ValueError("At least one filter condition with feature values is required")
    unknown_conditions = set(by_condition) - set(FEATURES_BY_CONDITION)
    if unknown_conditions:
        raise ValueError(f"Unknown filter conditions: {sorted(unknown_conditions)}")
    models = _models()
    expected_by_condition: dict[str, set[str]] = {}
    for task, bundle in models.items():
        expected_by_condition.setdefault(_registry()["heads"][task]["condition"], set()).update(bundle["all_feature_names"])
    normalized = {}
    for condition, values in by_condition.items():
        expected = expected_by_condition.get(condition, set())
        extras = set(values) - expected
        if extras:
            raise ValueError(f"{condition} contains unknown feature columns: {sorted(extras)[:5]}")
        row: dict[str, float | None] = {}
        for name, value in values.items():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                row[name] = None
            elif not math.isfinite(float(value)):
                raise ValueError(f"Feature {name} must be finite or null")
            else:
                row[name] = float(value)
        if not any(value is not None for value in row.values()):
            raise ValueError(f"{condition} has no numeric feature values; fill at least one feature")
        normalized[condition] = row
    return normalized


def _apply_saved_median_imputation(bundle: dict[str, Any], full_features: np.ndarray) -> np.ndarray:
    """Apply the training-fitted medians without calling a version-sensitive sklearn transform."""
    observed_mask = np.asarray(bundle["observed_feature_mask"], dtype=bool)
    imputer = bundle["imputer"]
    if getattr(imputer, "strategy", None) != "median":
        raise RuntimeError("Saved inference imputer is not the expected training-fitted median imputer")
    medians = np.asarray(getattr(imputer, "statistics_", None), dtype=np.float64)
    if medians.ndim != 1 or medians.size != int(observed_mask.sum()):
        raise RuntimeError("Saved training median values do not match the observed feature schema")
    if not np.isfinite(medians).all():
        raise RuntimeError("Saved training medians contain non-finite values")
    observed_values = np.asarray(full_features[observed_mask], dtype=np.float64).copy()
    missing_mask = np.isnan(observed_values)
    if missing_mask.any():
        observed_values[missing_mask] = np.broadcast_to(medians, observed_values.shape)[missing_mask]
    if not np.isfinite(observed_values).all():
        raise RuntimeError("Applying saved training medians left non-finite model inputs")
    return observed_values


def _predict(by_condition: dict[str, dict[str, float | None]], mode: str, signal_info: dict[str, Any] | None = None) -> dict[str, Any]:
    selections = _registry()["heads"]
    loaded = _models()
    predictions = []
    used_features = []
    for task, bundle in loaded.items():
        selection = selections[task]
        condition = selection["condition"]
        feature_row = by_condition.get(condition)
        if feature_row is None:
            predictions.append({
                "task": task, "display_name": DISPLAY_NAMES[task], "status": "awaiting_features",
                "condition": condition, "algorithm": selection["algorithm"],
                "message": f"Provide {condition} features to run this classification head.",
            })
            continue
        all_names = list(bundle["all_feature_names"])
        full = np.asarray([np.nan if feature_row.get(name) is None else feature_row[name] for name in all_names], dtype=np.float64)
        imputed_all_observed = _apply_saved_median_imputation(bundle, full)
        selected_positions = np.asarray(bundle["selected_observed_feature_indices"], dtype=int)
        model_values = imputed_all_observed[selected_positions]
        probabilities = np.asarray(bundle["model"].predict_proba(model_values.reshape(1, -1))[0], dtype=float)
        class_codes = np.asarray(bundle["class_codes"], dtype=int)
        if probabilities.size != class_codes.size or not np.isfinite(probabilities).all():
            raise RuntimeError(f"Invalid probability output for {task}")
        predicted_position = int(np.argmax(probabilities))
        predicted_code = int(class_codes[predicted_position])
        class_names = bundle.get("class_names", [])
        class_name = class_names[predicted_code] if predicted_code < len(class_names) else str(predicted_code)
        probability_rows = []
        for position, code in enumerate(class_codes):
            name = class_names[int(code)] if int(code) < len(class_names) else str(int(code))
            probability_rows.append({"label": name, "probability": float(probabilities[position]), "supported": True})
        unsupported = [
            {"label": class_names[index] if index < len(class_names) else str(index), "supported": False}
            for index in range(len(class_names)) if index not in set(class_codes.tolist())
        ]
        selected_names = list(bundle["feature_names"])
        raw_selected = [feature_row.get(name) for name in selected_names]
        for name, raw_value, used_value in zip(selected_names, raw_selected, model_values, strict=True):
            used_features.append({
                "task": task, "task_name": DISPLAY_NAMES[task], "condition": condition,
                "algorithm": selection["algorithm"], "name": name,
                "raw_value": raw_value, "model_value": float(used_value),
                "imputed": raw_value is None,
            })
        predictions.append({
            "task": task, "display_name": DISPLAY_NAMES[task], "status": "complete",
            "label": class_name, "class_index": predicted_code,
            "confidence": float(probabilities[predicted_position]), "probabilities": probability_rows,
            "unsupported_classes": unsupported, "condition": condition,
            "algorithm": selection["algorithm"], "validation_macro_f1": selection["validation_macro_f1"],
            "test_macro_f1": selection["test_macro_f1"],
            "run_id": selection["run_id"],
        })
    return {
        "mode": mode, "predictions": predictions, "features_used": used_features,
        "signal": signal_info, "model_selection": _metric_summary(),
        "notice": "Research demonstration only. Outputs are model classifications, not a clinical diagnosis.",
    }



@app.post("/api/predict/signal")
def predict_signal(payload: SignalRequest) -> dict[str, Any]:
    try:
        if payload.lead_order != list(LEAD_ORDER):
            raise ValueError(f"Lead order must be exactly {list(LEAD_ORDER)}")
        if not math.isclose(payload.sampling_rate_hz, TARGET_FS):
            raise ValueError(f"Sampling rate must be {TARGET_FS} Hz to match the trained input standard")
        signal = np.asarray(payload.signal, dtype=np.float64)
        if signal.shape != (12, TARGET_SAMPLES):
            raise ValueError(f"Signal must have shape [12, {TARGET_SAMPLES}] (12 leads x 10 seconds); got {signal.shape}")
        if not np.isfinite(signal).all():
            raise ValueError("Signal includes NaN or infinite samples")
        for index, lead in enumerate(LEAD_ORDER):
            if float(np.std(signal[index])) < 0.0001:
                raise ValueError(f"Lead {lead} is flat or below the project QC amplitude threshold")
            if float(np.max(np.abs(signal[index]))) > 20.0:
                raise ValueError(f"Lead {lead} exceeds the project QC amplitude limit of 20 mV")
        by_condition = _to_feature_map(signal, payload.sampling_rate_hz)
        trace = np.round(signal[1, np.linspace(0, signal.shape[1] - 1, 700, dtype=int)], 5).tolist()
        return _predict(by_condition, "uploaded_signal", {
            "sampling_rate_hz": payload.sampling_rate_hz, "sample_count": TARGET_SAMPLES,
            "duration_seconds": TARGET_DURATION_SECONDS, "lead_order": list(LEAD_ORDER),
            "display_lead": "II", "display_trace": trace, "units": "mV",
            "filtering": ["F0", "F1", "F2"],
        })
    except Exception as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/predict/features")
def predict_features(payload: FeatureRequest) -> dict[str, Any]:
    try:
        values = _validate_feature_inputs(payload.features_by_condition)
        result = _predict(values, "uploaded_features")
        return result
    except Exception as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/feature-template")
def feature_template() -> dict[str, Any]:
    loaded = _models()
    conditions: dict[str, dict[str, None]] = {}
    for bundle in loaded.values():
        condition = bundle["condition"]
        conditions.setdefault(condition, {name: None for name in bundle["all_feature_names"]})
    return {
        "format": "ecg-classifier-feature-input-v1",
        "description": "Provide extracted feature values in mV/ms/bpm/count units. Keep unavailable values null. Include feature sets for the conditions required by selected heads.",
        "features_by_condition": conditions,
    }


@app.post("/api/predict/features-file")
async def predict_features_file(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or Path(file.filename).suffix.lower() != ".json":
        raise HTTPException(status_code=415, detail="Upload one JSON feature file using the downloaded template")
    try:
        raw = await file.read()
        if len(raw) > 2_000_000:
            raise ValueError("Feature file exceeds the 2 MB limit")
        payload = json.loads(raw)
        feature_map = payload.get("features_by_condition")
        if not isinstance(feature_map, dict):
            raise ValueError("JSON must contain an object named features_by_condition")
        values = _validate_feature_inputs(feature_map)
        return _predict(values, "uploaded_features")
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Invalid feature file: {error}") from error

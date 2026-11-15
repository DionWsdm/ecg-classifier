"""Independent, non-mutating zero-phase filters for 12-lead ECG windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from scipy.signal import butter, cheby2, filtfilt, firwin, sos2zpk, sosfiltfilt


class FilterError(ValueError):
    """Raised when an ECG window or filter configuration cannot be processed safely."""


def _validate_input(
    ecg: np.ndarray,
    sampling_rate_hz: float,
    low_cutoff_hz: float,
    high_cutoff_hz: float,
    padlen: int,
) -> np.ndarray:
    values = np.asarray(ecg)
    if values.ndim != 2 or values.shape[0] != 12:
        raise FilterError(f"ECG must have shape [12, samples], got {values.shape}")
    if values.shape[1] < 2:
        raise FilterError("ECG window must contain at least two samples")
    if not np.issubdtype(values.dtype, np.number):
        raise FilterError("ECG samples must be numeric")
    signal = np.array(values, dtype=np.float64, copy=True)
    if not np.isfinite(signal).all():
        raise FilterError("ECG input contains non-finite values")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise FilterError("sampling_rate_hz must be finite and positive")
    nyquist_hz = sampling_rate_hz / 2.0
    if not (0.0 < low_cutoff_hz < high_cutoff_hz < nyquist_hz):
        raise FilterError(
            f"cutoffs must satisfy 0 < low < high < Nyquist ({nyquist_hz:g} Hz)"
        )
    if not isinstance(padlen, (int, np.integer)) or padlen < 0:
        raise FilterError("padlen must be a non-negative integer")
    if padlen >= signal.shape[1] - 1:
        raise FilterError(
            f"padlen {padlen} must be smaller than the signal length minus one ({signal.shape[1] - 1})"
        )
    return signal


def _check_sos_stability(sos: np.ndarray) -> None:
    if not np.isfinite(sos).all():
        raise FilterError("filter design produced non-finite SOS coefficients")
    _zeros, poles, _gain = sos2zpk(sos)
    if not np.isfinite(poles).all() or np.any(np.abs(poles) >= 1.0):
        raise FilterError("IIR filter is not numerically stable")


def _check_output(filtered: np.ndarray, expected_shape: tuple[int, int]) -> np.ndarray:
    result = np.asarray(filtered, dtype=np.float64)
    if result.shape != expected_shape:
        raise FilterError(f"filter changed signal shape: {expected_shape} -> {result.shape}")
    if not np.isfinite(result).all():
        raise FilterError("filter output contains non-finite values")
    return result


def butterworth_zero_phase(
    ecg: np.ndarray,
    sampling_rate_hz: float,
    *,
    low_cutoff_hz: float = 0.05,
    high_cutoff_hz: float = 40.0,
    order: int = 4,
    padlen: int = 1500,
    padtype: str = "odd",
) -> np.ndarray:
    """Apply an IIR Butterworth bandpass using forward-backward SOS filtering."""
    signal = _validate_input(ecg, sampling_rate_hz, low_cutoff_hz, high_cutoff_hz, padlen)
    if not isinstance(order, int) or order < 1:
        raise FilterError("Butterworth order must be a positive integer")
    if padtype != "odd":
        raise FilterError("only odd-reflection edge handling is supported")
    try:
        sos = butter(
            order,
            [low_cutoff_hz, high_cutoff_hz],
            btype="bandpass",
            fs=sampling_rate_hz,
            output="sos",
        )
        _check_sos_stability(sos)
        filtered = sosfiltfilt(sos, signal, axis=-1, padtype=padtype, padlen=padlen)
    except FilterError:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        raise FilterError(f"Butterworth filtering failed: {error}") from error
    return _check_output(filtered, signal.shape)


def fir_blackman_zero_phase(
    ecg: np.ndarray,
    sampling_rate_hz: float,
    *,
    low_cutoff_hz: float = 0.05,
    high_cutoff_hz: float = 40.0,
    numtaps: int = 501,
    padlen: int = 1500,
    padtype: str = "odd",
) -> np.ndarray:
    """Apply a Blackman-window FIR bandpass with forward-backward filtering."""
    signal = _validate_input(ecg, sampling_rate_hz, low_cutoff_hz, high_cutoff_hz, padlen)
    if not isinstance(numtaps, int) or numtaps < 3 or numtaps % 2 == 0:
        raise FilterError("Blackman FIR numtaps must be an odd integer of at least 3")
    if padtype != "odd":
        raise FilterError("only odd-reflection edge handling is supported")
    try:
        coefficients = firwin(
            numtaps,
            [low_cutoff_hz, high_cutoff_hz],
            pass_zero=False,
            window="blackman",
            fs=sampling_rate_hz,
        )
        if not np.isfinite(coefficients).all():
            raise FilterError("FIR design produced non-finite coefficients")
        filtered = filtfilt(
            coefficients,
            np.array([1.0]),
            signal,
            axis=-1,
            padtype=padtype,
            padlen=padlen,
        )
    except FilterError:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        raise FilterError(f"Blackman FIR filtering failed: {error}") from error
    return _check_output(filtered, signal.shape)


def chebyshev_type_ii_zero_phase(
    ecg: np.ndarray,
    sampling_rate_hz: float,
    *,
    low_cutoff_hz: float = 0.05,
    high_cutoff_hz: float = 40.0,
    order: int = 4,
    stopband_attenuation_db: float = 74.0,
    padlen: int = 1500,
    padtype: str = "odd",
) -> np.ndarray:
    """Apply a Chebyshev Type II bandpass using forward-backward SOS filtering."""
    signal = _validate_input(ecg, sampling_rate_hz, low_cutoff_hz, high_cutoff_hz, padlen)
    if not isinstance(order, int) or order < 1:
        raise FilterError("Chebyshev Type II order must be a positive integer")
    if not np.isfinite(stopband_attenuation_db) or stopband_attenuation_db <= 0:
        raise FilterError("stopband attenuation must be finite and positive")
    if padtype != "odd":
        raise FilterError("only odd-reflection edge handling is supported")
    try:
        sos = cheby2(
            order,
            stopband_attenuation_db,
            [low_cutoff_hz, high_cutoff_hz],
            btype="bandpass",
            fs=sampling_rate_hz,
            output="sos",
        )
        _check_sos_stability(sos)
        filtered = sosfiltfilt(sos, signal, axis=-1, padtype=padtype, padlen=padlen)
    except FilterError:
        raise
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        raise FilterError(f"Chebyshev Type II filtering failed: {error}") from error
    return _check_output(filtered, signal.shape)


FILTER_FUNCTIONS = {
    "F0": butterworth_zero_phase,
    "F1": fir_blackman_zero_phase,
    "F2": chebyshev_type_ii_zero_phase,
}


def load_filter_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate the YAML filter candidate configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("shared"), dict):
        raise FilterError("filter YAML must define a shared mapping")
    if not isinstance(raw.get("filters"), dict):
        raise FilterError("filter YAML must define filters F0, F1, and F2")
    if set(raw["filters"]) != set(FILTER_FUNCTIONS):
        raise FilterError("filter YAML must define exactly F0, F1, and F2")
    shared = raw["shared"]
    required_shared = {"sampling_rate_policy", "low_cutoff_hz", "high_cutoff_hz", "zero_phase", "edge_handling"}
    if not required_shared.issubset(shared):
        raise FilterError(f"filter YAML is missing shared settings: {sorted(required_shared - set(shared))}")
    if shared["zero_phase"] is not True:
        raise FilterError("all configured pilot filters must use zero-phase processing")
    for name, spec in raw["filters"].items():
        if not isinstance(spec, dict) or "family" not in spec:
            raise FilterError(f"filter {name} needs a family entry")
    return raw


def apply_filter_variant(
    ecg: np.ndarray,
    sampling_rate_hz: float,
    variant: str,
    config: Mapping[str, Any],
) -> np.ndarray:
    """Apply one configured filter without mutating the supplied ECG array."""
    if variant not in FILTER_FUNCTIONS:
        raise FilterError(f"unknown filter variant {variant!r}; expected F0, F1, or F2")
    shared = config["shared"]
    spec = config["filters"][variant]
    edge = shared["edge_handling"]
    if edge.get("method") != "odd_reflection" or edge.get("pad_duration_seconds") is None:
        raise FilterError("edge handling must specify odd_reflection and pad_duration_seconds")
    padlen = int(round(float(edge["pad_duration_seconds"]) * sampling_rate_hz))
    params: dict[str, Any] = {
        "low_cutoff_hz": float(shared["low_cutoff_hz"]),
        "high_cutoff_hz": float(shared["high_cutoff_hz"]),
        "padlen": padlen,
        "padtype": "odd",
    }
    if variant == "F0":
        params["order"] = int(spec["order"])
    elif variant == "F1":
        params["numtaps"] = int(spec["numtaps"])
    else:
        params["order"] = int(spec["order"])
        params["stopband_attenuation_db"] = float(spec["stopband_attenuation_db"])
    return FILTER_FUNCTIONS[variant](ecg, sampling_rate_hz, **params)

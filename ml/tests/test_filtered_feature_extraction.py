import unittest

from scripts.extract_filtered_feature_variants import _sanitize_waveform_features, validate_waveform_features


class FilteredWaveformFeatureValidationTests(unittest.TestCase):
    def test_accepted_rr_values_match_adjacent_accepted_r_peaks(self):
        row = {
            "r_peak_detection_status": "success",
            "r_peak_count": 3,
            "r_peak_sample_indices": "200;700;1200",
            "rr_intervals_ms": "1000.000;1000.000",
            "heart_rate_bpm_from_median_rr": 60.0,
            "qrs_detection_status": "success",
            "qrs_valid_beat_count": 2,
            "qrs_durations_ms": "80.000;100.000",
            "median_qrs_duration_ms": 90.0,
        }
        self.assertEqual(validate_waveform_features(row, 500.0, 5000), [])

    def test_rr_mismatch_is_reported(self):
        row = {
            "r_peak_detection_status": "success",
            "r_peak_count": 3,
            "r_peak_sample_indices": "200;700;1200",
            "rr_intervals_ms": "900.000;1000.000",
            "heart_rate_bpm_from_median_rr": 63.1578947368,
            "qrs_detection_status": "failed",
            "qrs_valid_beat_count": 1,
            "qrs_durations_ms": "",
            "median_qrs_duration_ms": None,
        }
        self.assertIn(
            "rr_intervals_do_not_match_accepted_r_peak_pairs",
            validate_waveform_features(row, 500.0, 5000),
        )

    def test_hr_tolerates_rr_serialization_precision_at_noninteger_sampling_period(self):
        row = {
            "r_peak_detection_status": "success",
            "r_peak_count": 3,
            "r_peak_sample_indices": "100;600;1100",
            "rr_intervals_ms": "511.771;511.771",
            "heart_rate_bpm_from_median_rr": 117.24,
            "qrs_detection_status": "success",
            "qrs_valid_beat_count": 2,
            "qrs_durations_ms": "90.000;100.000",
            "median_qrs_duration_ms": 95.0,
        }
        self.assertNotIn("heart_rate_does_not_match_median_rr", validate_waveform_features(row, 977.0, 9770))

    def test_failed_detection_measurements_are_blank(self):
        failed = {
            "r_peak_detection_status": "failed",
            "r_peak_count": 0,
            "r_peak_sample_indices": "",
            "heart_rate_bpm_from_median_rr": None,
            "rr_intervals_ms": "",
            "mean_rr_ms": None,
            "rr_sdnn_ms": None,
            "rr_rmssd_ms": None,
            "qrs_detection_status": "failed",
            "qrs_valid_beat_count": 0,
            "qrs_durations_ms": "",
            "median_qrs_duration_ms": None,
        }
        sanitized = _sanitize_waveform_features(failed)
        self.assertIsNone(sanitized["r_peak_count"])
        self.assertEqual(sanitized["r_peak_sample_indices"], "")
        self.assertEqual(validate_waveform_features(sanitized, 500.0, 5000), [])


if __name__ == "__main__":
    unittest.main()

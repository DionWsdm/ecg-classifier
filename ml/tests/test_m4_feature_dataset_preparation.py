import unittest

from scripts.prepare_m4_feature_datasets import SPLIT_OUTPUT, _feature_value, _load_split_rows, _parse_number, _read_jsonl


class M4FeatureDatasetPreparationTests(unittest.TestCase):
    def test_missing_and_nonfinite_values_stay_missing(self):
        self.assertIsNone(_parse_number(""))
        self.assertIsNone(_parse_number("NaN"))
        self.assertEqual(_parse_number("1.25"), 1.25)

    def test_statistical_features_require_valid_lead(self):
        self.assertIsNone(_feature_value({"lead_valid": "False", "mean_amplitude_mv": "0"}, "mean_amplitude_mv", ""))
        self.assertEqual(_feature_value({"lead_valid": "True", "mean_amplitude_mv": "0"}, "mean_amplitude_mv", ""), 0.0)

    def test_waveform_features_require_successful_detection(self):
        row = {"heart_rate_bpm_from_median_rr": "80", "median_qrs_duration_ms": "100"}
        self.assertIsNone(_feature_value(row, "heart_rate_bpm_from_median_rr", "failed"))
        self.assertIsNone(_feature_value(row, "median_qrs_duration_ms", "not_run"))
        self.assertEqual(_feature_value(row, "heart_rate_bpm_from_median_rr", "success"), 80.0)
        self.assertEqual(_feature_value(row, "median_qrs_duration_ms", "success"), 100.0)

    def test_existing_split_has_no_patient_cross_subset_leakage(self):
        rows, _ = _load_split_rows()
        self.assertEqual(len(rows), 65276)
        seen = {}
        for row in rows:
            key = (row["dataset"].upper(), str(row["patient_id"]))
            prior = seen.setdefault(key, row["split"])
            self.assertEqual(prior, row["split"], key)
        prepared = _read_jsonl(SPLIT_OUTPUT)
        source_assignments = {(row["dataset"].upper(), row["record_id"]): row["split"] for row in rows}
        prepared_assignments = {(row["dataset"].upper(), row["record_id"]): row["split"] for row in prepared}
        self.assertEqual(prepared_assignments, source_assignments)
        self.assertTrue(all(row["split_seed"] == 42 for row in prepared))
        self.assertTrue(all(row["split_ratios"] == {"train": 0.7, "validation": 0.15, "test": 0.15} for row in prepared))


if __name__ == "__main__":
    unittest.main()

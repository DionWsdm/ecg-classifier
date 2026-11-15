import unittest

import numpy as np

from ecg_classifier.m4.feature_dataset import load_feature_dataset


class M4FeatureDatasetLoaderTests(unittest.TestCase):
    def test_filtered_matrix_has_numeric_features_separate_from_status_sidecar(self):
        data = load_feature_dataset("F0")
        self.assertEqual(data.X.shape, (3, 168))
        self.assertEqual(len(data.feature_columns), 168)
        self.assertTrue(np.issubdtype(data.X.dtype, np.number))
        self.assertTrue(all("status" not in name and "reason" not in name for name in data.feature_columns))
        self.assertEqual({item["filter_variant"] for item in data.metadata}, {"F0"})

    def test_unknown_targets_remain_minus_one_and_known_filter_is_explicit(self):
        data = load_feature_dataset("RAW", split=None)
        self.assertIn(-1, data.y["pvc"])
        x, y, metadata = data.for_head("pvc", known_only=True)
        self.assertEqual(x.shape[0], int(data.known_mask("pvc").sum()))
        self.assertEqual(len(metadata), len(y))
        self.assertTrue(np.all(y >= 0))

    def test_filter_conditions_cannot_be_mixed(self):
        with self.assertRaises(ValueError):
            load_feature_dataset("butterworth")


if __name__ == "__main__":
    unittest.main()

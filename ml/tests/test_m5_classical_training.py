import unittest

import numpy as np

from ecg_classifier.m5.classical_training import (
    _new_xgb,
    _class_indices,
    _grouped_forward_sfs,
    _train_only_impute,
    evaluate_task,
)


class M5ClassicalTrainingTests(unittest.TestCase):
    def test_label_encoding_preserves_sparse_m4_codes(self):
        classes, encoded = _class_indices(np.asarray([0, 1, 6, 0, 6]))
        self.assertEqual(classes.tolist(), [0, 1, 6])
        self.assertEqual(encoded.tolist(), [0, 1, 2, 0, 2])

    def test_imputer_uses_train_medians_and_drops_train_all_missing_feature(self):
        train = np.asarray([[1.0, np.nan, np.nan], [3.0, 5.0, np.nan], [5.0, 7.0, np.nan]])
        other = np.asarray([[np.nan, 9.0, 4.0]])
        x_train, x_other, _, observed = _train_only_impute(train, other)
        self.assertEqual(observed.tolist(), [True, True, False])
        self.assertEqual(x_train[:, 0].tolist(), [1.0, 3.0, 5.0])
        self.assertEqual(x_other.tolist(), [[3.0, 9.0]])

    def test_grouped_sfs_returns_only_requested_training_features(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(48, 6))
        y = np.asarray([0, 1] * 24)
        x[:, 2] += y * 1.8
        groups = np.asarray([f"p{i}" for i in range(48)])
        selected, trace = _grouped_forward_sfs(
            x, y, groups, np.arange(6), 2,
            {"n_estimators": 4, "max_depth": 2, "learning_rate": 0.2,
             "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0,
             "tree_method": "hist", "n_jobs": 1}, 11,
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(trace), 2)
        self.assertTrue(set(selected).issubset(set(range(6))))

    def test_metrics_keep_full_matrix_for_unsupported_classes(self):
        result, matrix = evaluate_task(
            np.asarray([0, 1]), np.asarray([0, 0]), np.asarray([[0.8, 0.2], [0.7, 0.3]]),
            np.asarray([0, 1]), 3,
        )
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(result["per_class"][2]["support"], 0)
        self.assertIsNone(result["per_class"][2]["precision"])
        self.assertIsNone(result["per_class"][2]["recall_sensitivity"])
        self.assertIsNone(result["aggregate"]["sensitivity"])

    def test_binary_specificity_uses_absent_true_negatives_for_present_positive(self):
        y_true = np.asarray([0] * 90 + [1] * 10)
        y_pred = np.asarray([0] * 90 + [0] * 5 + [1] * 5)
        probabilities = np.column_stack([1 - (y_pred == 1).astype(float) * 0.8, (y_pred == 1).astype(float) * 0.8 + 0.1])
        result, _ = evaluate_task(y_true, y_pred, probabilities, np.asarray([0, 1]), 2)
        self.assertAlmostEqual(result["aggregate"]["sensitivity"], 0.5)
        self.assertAlmostEqual(result["aggregate"]["specificity"], 1.0)

    def test_xgboost_fit_probability_and_seed_reproducibility(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(40, 5))
        y = np.asarray([0, 1] * 20)
        params = {"n_estimators": 8, "max_depth": 2, "learning_rate": 0.1,
                  "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0,
                  "tree_method": "hist", "n_jobs": 1}
        first = _new_xgb(2, params, 42).fit(x, y)
        second = _new_xgb(2, params, 42).fit(x, y)
        probabilities = first.predict_proba(x)
        self.assertEqual(probabilities.shape, (40, 2))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))
        self.assertTrue(np.array_equal(first.predict(x), second.predict(x)))


if __name__ == "__main__":
    unittest.main()

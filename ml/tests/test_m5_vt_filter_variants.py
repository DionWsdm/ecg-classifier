import json
import unittest
from pathlib import Path

from scripts.prepare_m5_f0_vt_features import DEFAULT_OUTPUTS, build


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class M5VtFilterVariantTests(unittest.TestCase):
    def test_training_configs_point_to_condition_specific_vt_matrices(self):
        for condition in ("F1", "F2"):
            expected = (
                f"datasets/processed/m5_full_filtered_v1/supplemental/"
                f"m5_{condition.lower()}_leipzig_vt_features.csv.gz"
            )
            for algorithm in ("xgboost", "lightgbm", "randomforest"):
                path = PROJECT_ROOT / "configs" / f"m5_{condition.lower()}_{algorithm}.json"
                config = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(config["condition"], condition)
                self.assertEqual(config["supplemental_feature_matrices"], [expected])
                self.assertEqual(config["window_manifest"], "datasets/splits/m5_raw_training_windows.jsonl.gz")

    def test_output_paths_are_separate_per_filter(self):
        self.assertEqual(set(DEFAULT_OUTPUTS), {"F0", "F1", "F2"})
        self.assertEqual(len({path.resolve() for path in DEFAULT_OUTPUTS.values()}), 3)

    def test_builder_refuses_to_overwrite_existing_matrix(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.csv.gz"
            output.write_bytes(b"keep-this-file")
            with self.assertRaises(FileExistsError):
                build(output_path=output, filter_variant="F1")
            self.assertEqual(output.read_bytes(), b"keep-this-file")


if __name__ == "__main__":
    unittest.main()

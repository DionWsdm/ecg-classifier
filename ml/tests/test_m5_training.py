import json
import tempfile
import unittest
from pathlib import Path

from ecg_classifier.m5.training import training_class_weights, validate_manifest


class M5TrainingPreflightTests(unittest.TestCase):
    def test_manifest_requires_exact_m4_record_assignment(self):
        row = {
            "dataset": "SHAOXING", "record_id": "r1", "segment_id": "r1__w0", "patient_id": "r1",
            "split": "train", "shape": [12, 5000], "sampling_rate_hz": 500,
            "labels": {"rhythm": 0, "pvc": 0, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            m5 = root / "m5.jsonl"
            m4 = root / "m4.jsonl"
            m5.write_text(json.dumps(row) + "\n", encoding="utf-8")
            m4.write_text(json.dumps({"dataset": "SHAOXING", "record_id": "r1", "patient_id": "r1", "split": "validation"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not preserve M4 assignment"):
                validate_manifest(m5, m4)

    def test_manifest_accepts_matching_split_and_reports_zero_leakage(self):
        row = {
            "dataset": "PTB_XL", "record_id": "r1", "segment_id": "r1__w0", "patient_id": "p1",
            "split": "train", "shape": [12, 5000], "sampling_rate_hz": 500,
            "labels": {"rhythm": 0, "pvc": -1, "pac": -1, "bbb": 0, "av_block": 0, "st_elevation": 0},
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            m5 = root / "m5.jsonl"
            m4 = root / "m4.jsonl"
            rows = [row, {**row, "record_id": "r2", "segment_id": "r2__w0", "split": "validation", "patient_id": "p2"},
                    {**row, "record_id": "r3", "segment_id": "r3__w0", "split": "test", "patient_id": "p3"}]
            m5.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
            m4.write_text("".join(json.dumps({"dataset": item["dataset"], "record_id": item["record_id"],
                                                "patient_id": item["patient_id"], "split": item["split"]}) + "\n" for item in rows), encoding="utf-8")
            result = validate_manifest(m5, m4)
        self.assertEqual(result["patient_leakage"], 0)
        self.assertEqual(result["windows_by_split"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(result["m4_assignment_check"], "passed")

    def test_class_weights_count_only_known_train_labels_and_skip_disabled(self):
        class MiniDataset:
            rows = [
                {"labels": {"rhythm": 0, "pvc": 0, "pac": -1, "bbb": -1, "av_block": 3, "st_elevation": 1}},
                {"labels": {"rhythm": 1, "pvc": 1, "pac": -1, "bbb": 1, "av_block": 0, "st_elevation": -1}},
            ]
        weights, counts = training_class_weights(MiniDataset(), {"rhythm": [5]})
        self.assertEqual(counts["pvc"], {0: 1, 1: 1})
        self.assertEqual(counts["pac"], {})
        self.assertEqual(weights["rhythm"][5], 0.0)
        self.assertEqual(weights["pac"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

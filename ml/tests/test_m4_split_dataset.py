import json
import unittest
from pathlib import Path

import numpy as np

from ecg_classifier.m4.dataset import RawECGDataset
from scripts.prepare_m4_baseline import _patient_leakage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class M4SplitAndDatasetTests(unittest.TestCase):
    def test_patient_cannot_appear_in_multiple_splits(self):
        rows = [
            {"dataset": "PTB_XL", "patient_id": "p1", "split": "train"},
            {"dataset": "PTB_XL", "patient_id": "p1", "split": "test"},
            {"dataset": "SHAOXING", "patient_id": "p1", "split": "train"},
        ]
        self.assertEqual(_patient_leakage(rows), ["PTB_XL/p1"])

    def test_loader_returns_raw_12_lead_shape_for_each_local_dataset(self):
        examples = [
            ("SHAOXING", "JS00001", "JS00001", "datasets/raw/shaoxing/WFDBRecords/01/010/JS00001.hea"),
            ("LEIPZIG", "x001", "001", "datasets/raw/leipzig/x001.hea"),
            ("PTB_XL", "00001_hr", "15709.0", "datasets/raw/ptb_xl/records500/00000/00001_hr.hea"),
        ]
        if not all((PROJECT_ROOT / item[3]).exists() for item in examples):
            self.skipTest("One or more local source records are unavailable")
        rows = [
            {
                "dataset": dataset,
                "record_id": record_id,
                "patient_id": patient_id,
                "split": "train",
                "source_header_path": header,
                "lead_order": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                "labels": {"rhythm": -1, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
            }
            for dataset, record_id, patient_id, header in examples
        ]
        manifest = PROJECT_ROOT / "tests/.m4_dataset_shape_fixture.jsonl"
        try:
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            dataset = RawECGDataset(manifest, project_root=PROJECT_ROOT)
            self.assertEqual(len(dataset), 3)
            for index in range(len(dataset)):
                item = dataset[index]
                self.assertEqual(item["signal"].shape, (12, 5000))
                self.assertEqual(item["labels"].shape, (6,))
                self.assertTrue(np.isfinite(item["signal"]).all())
                self.assertEqual(item["metadata"]["signal_representation"], "raw_unfiltered")
                self.assertEqual(item["metadata"]["normalization"], "fixed_per_lead_training_statistics")
        finally:
            manifest.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

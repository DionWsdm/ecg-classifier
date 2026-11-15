import unittest
from pathlib import Path

from ecg_classifier.m5.labels import labels_for_m5
from scripts.prepare_m5_windows import LEIPZIG_WINDOW_SAMPLES, leipzig_vt_windows, read_m4_rows


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class M5LabelRulesTests(unittest.TestCase):
    def test_shaoxing_diagnosis_codes_define_pvc_pac_presence_and_absence(self):
        absent, conflicts = labels_for_m5({
            "dataset": "SHAOXING",
            "source_label_codes": ["426783006"],
            "labels": {"rhythm": 0, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        })
        self.assertEqual((absent["pvc"], absent["pac"]), (0, 0))
        self.assertFalse(conflicts)
        present, _ = labels_for_m5({
            "dataset": "SHAOXING",
            "source_label_codes": ["17338001", "284470004"],
            "labels": {"rhythm": -1, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        })
        self.assertEqual((present["pvc"], present["pac"]), (1, 1))

    def test_shaoxing_2avb2_maps_to_mobitz_ii_m4_index(self):
        labels, conflicts = labels_for_m5({
            "dataset": "SHAOXING", "source_label_codes": ["2AVB2"],
            "labels": {"rhythm": -1, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        })
        self.assertEqual(labels["av_block"], 3)
        self.assertFalse(conflicts)

    def test_shaoxing_snomed_2avb2_maps_to_mobitz_ii_m4_index(self):
        labels, conflicts = labels_for_m5({
            "dataset": "SHAOXING", "source_label_codes": ["28189009"],
            "labels": {"rhythm": -1, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        })
        self.assertEqual(labels["av_block"], 3)
        self.assertFalse(conflicts)

    def test_ptb_normal_label_creates_only_approved_negative_heads(self):
        labels, conflicts = labels_for_m5({
            "dataset": "PTB_XL",
            "source_label_codes": ["NORM"],
            "labels": {"rhythm": -1, "pvc": -1, "pac": -1, "bbb": -1, "av_block": -1, "st_elevation": -1},
        })
        self.assertEqual(labels["bbb"], 0)
        self.assertEqual(labels["av_block"], 0)
        self.assertEqual(labels["st_elevation"], 0)
        self.assertEqual(labels["pvc"], -1)
        self.assertEqual(labels["pac"], -1)
        self.assertFalse(conflicts)

    def test_ptb_normal_conflicting_target_stays_unknown(self):
        labels, conflicts = labels_for_m5({
            "dataset": "PTB_XL",
            "source_label_codes": ["NORM", "1AVB"],
            "labels": {"rhythm": 0, "pvc": -1, "pac": -1, "bbb": -1, "av_block": 1, "st_elevation": -1},
        })
        self.assertEqual(labels["av_block"], -1)
        self.assertEqual(conflicts, ["av_block"])


class M5LeipzigWindowTests(unittest.TestCase):
    def test_vt_windows_are_complete_and_keep_m4_split(self):
        m4_rows = [row for row in read_m4_rows() if row["dataset"] == "LEIPZIG" and row["record_id"] in {"x105", "x106"}]
        windows = leipzig_vt_windows(m4_rows)
        self.assertTrue(windows)
        self.assertEqual({row["split"] for row in windows}, {"train"})
        self.assertTrue(all(row["labels"]["rhythm"] == 4 for row in windows))
        self.assertTrue(all(row["window_start_seconds"] > 0 for row in windows))
        self.assertTrue(all(row["duration_seconds"] == 10.0 for row in windows))
        for row in windows:
            self.assertAlmostEqual(row["window_start_seconds"] * 977, row["source_window_start_sample"], places=6)
            self.assertEqual(LEIPZIG_WINDOW_SAMPLES, 9770)


if __name__ == "__main__":
    unittest.main()

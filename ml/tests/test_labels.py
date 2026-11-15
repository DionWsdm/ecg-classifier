import unittest

from src.ecg_classifier.labels import (
    AVBlock,
    BBB,
    UNKNOWN,
    Rhythm,
    LabelTargets,
    harmonize_shaoxing,
)


class ShaoxingMappingTests(unittest.TestCase):
    def test_supported_source_codes_map_to_expected_heads(self):
        labels = harmonize_shaoxing(["SR", "VPB", "APB", "RBBB", "2AVB1", "STE"])
        self.assertEqual(labels.rhythm, Rhythm.NSR)
        self.assertEqual(labels.pvc, 1)
        self.assertEqual(labels.pac, 1)
        self.assertEqual(labels.bbb, BBB.RBBB)
        self.assertEqual(labels.av_block, AVBlock.MOBITZ_I)
        self.assertEqual(labels.st_elevation, 1)

    def test_native_snomed_codes_from_header_map_to_expected_heads(self):
        labels = harmonize_shaoxing(["426783006", "17338001", "284470004", "59118001", "270492004", "164930006"])
        self.assertEqual(labels.rhythm, Rhythm.NSR)
        self.assertEqual(labels.pvc, 1)
        self.assertEqual(labels.pac, 1)
        self.assertEqual(labels.bbb, BBB.RBBB)
        self.assertEqual(labels.av_block, AVBlock.FIRST_DEGREE)
        self.assertEqual(labels.st_elevation, 1)

    def test_missing_and_unmapped_labels_remain_unknown(self):
        labels = harmonize_shaoxing(["VT", "VFIB", "unknown-code"])
        self.assertEqual(labels, LabelTargets())

    def test_no_positive_diagnosis_does_not_become_negative(self):
        labels = harmonize_shaoxing(["SR"])
        self.assertEqual(labels.pvc, UNKNOWN)
        self.assertEqual(labels.pac, UNKNOWN)
        self.assertEqual(labels.bbb, UNKNOWN)
        self.assertEqual(labels.av_block, UNKNOWN)
        self.assertEqual(labels.st_elevation, UNKNOWN)

    def test_conflicting_categorical_codes_stay_unknown(self):
        labels = harmonize_shaoxing(["SR", "AFIB", "RBBB", "LBBB", "1AVB", "3AVB"])
        self.assertEqual(labels.rhythm, UNKNOWN)
        self.assertEqual(labels.bbb, UNKNOWN)
        self.assertEqual(labels.av_block, UNKNOWN)

    def test_invalid_internal_values_are_rejected(self):
        with self.assertRaises(ValueError):
            LabelTargets(pvc=2)
        with self.assertRaises(ValueError):
            LabelTargets(rhythm=7)


if __name__ == "__main__":
    unittest.main()

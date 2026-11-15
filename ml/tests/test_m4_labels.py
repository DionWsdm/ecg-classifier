import unittest

from ecg_classifier.labels import UNKNOWN, LabelTargets, map_source_labels


class M4LabelMappingTests(unittest.TestCase):
    def test_ptb_xl_supported_codes_map_directly(self):
        result = map_source_labels(
            "ptb_xl", ["SR", "PVC", "PAC", "CRBBB", "1AVB", "STE_"]
        )
        self.assertEqual(result.labels, LabelTargets(rhythm=0, pvc=1, pac=1, bbb=1, av_block=1, st_elevation=1))
        self.assertFalse(result.unsupported_codes)

    def test_no_missing_binary_code_becomes_negative(self):
        result = map_source_labels("ptb_xl", ["SR"])
        self.assertEqual(result.labels.pvc, UNKNOWN)
        self.assertEqual(result.labels.pac, UNKNOWN)
        self.assertEqual(result.labels.st_elevation, UNKNOWN)
        self.assertEqual(result.labels.bbb, UNKNOWN)
        self.assertEqual(result.labels.av_block, UNKNOWN)

    def test_unsupported_and_ambiguous_codes_remain_visible(self):
        result = map_source_labels("ptb_xl", ["SR", "AFIB", "2AVB", "IRBBB", "AFLT"])
        self.assertEqual(result.labels.rhythm, UNKNOWN)
        self.assertIn("rhythm", result.conflicting_heads)
        self.assertEqual(set(result.unsupported_codes), {"2AVB", "IRBBB", "AFLT"})

    def test_leipzig_event_labels_are_not_collapsed_to_record_targets(self):
        result = map_source_labels("leipzig", ["VT", "SVT"])
        self.assertEqual(result.labels, LabelTargets())
        self.assertEqual(set(result.unsupported_codes), {"SVT", "VT"})


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path

import numpy as np

from src.ecg_classifier.preprocessing import (
    LEAD_ORDER,
    PreprocessingConfig,
    decode_wfdb_24,
    parse_wfdb_header,
    process_record,
)


class Wfdb24DecoderTests(unittest.TestCase):
    def test_decodes_signed_little_endian_24_bit_samples(self):
        values = np.array([[0, 1, -1], [8388607, -8388608, 258]], dtype=np.int32)
        unsigned = values.copy()
        unsigned[unsigned < 0] += 1 << 24
        packed = np.stack(
            [unsigned & 0xFF, (unsigned >> 8) & 0xFF, (unsigned >> 16) & 0xFF], axis=-1
        ).astype(np.uint8)
        decoded = decode_wfdb_24(packed.tobytes(), sample_count=2, signal_count=3)
        np.testing.assert_array_equal(decoded, values)


class ShaoxingPreprocessingTests(unittest.TestCase):
    def test_local_shaoxing_header_units_and_standard_shape(self):
        root = Path(__file__).resolve().parents[1]
        header_path = root / "datasets/raw/shaoxing/WFDBRecords/01/010/JS00001.hea"
        if not header_path.exists():
            self.skipTest("local Shaoxing raw dataset is not installed")
        header = parse_wfdb_header(header_path)
        self.assertEqual(header.sampling_rate_hz, 500)
        self.assertEqual(header.signal_count, 12)
        self.assertEqual(tuple(signal.lead_name for signal in header.signals), LEAD_ORDER)
        self.assertTrue(all(signal.units == "mV" for signal in header.signals))
        result = process_record(header_path, "shaoxing", PreprocessingConfig())
        self.assertEqual(result.signal.shape, (12, 5000))
        self.assertTrue(result.quality.accepted)
        self.assertEqual(result.patient_id, header.record_id)

    def test_leipzig_and_ptb_xl_sample_records_standardize(self):
        root = Path(__file__).resolve().parents[1]
        examples = (
            ("leipzig", root / "datasets/raw/leipzig/x001.hea"),
            ("ptb_xl", root / "datasets/raw/ptb_xl/records500/00000/00001_hr.hea"),
        )
        for dataset, path in examples:
            with self.subTest(dataset=dataset):
                if not path.exists():
                    self.skipTest(f"local {dataset} raw dataset is not installed")
                result = process_record(path, dataset, PreprocessingConfig())
                self.assertEqual(result.signal.shape, (12, 5000))
                self.assertTrue(result.quality.accepted, result.quality.reasons)
                self.assertEqual(result.patient_id, None)


if __name__ == "__main__":
    unittest.main()

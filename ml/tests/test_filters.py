import unittest
from pathlib import Path

import numpy as np

from src.preprocessing.filters import (
    FilterError,
    apply_filter_variant,
    butterworth_zero_phase,
    chebyshev_type_ii_zero_phase,
    fir_blackman_zero_phase,
    load_filter_config,
)


class ECGFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_filter_config(Path(__file__).resolve().parents[1] / "configs/filter_config.yaml")
        time = np.arange(5000, dtype=np.float64) / 500.0
        cls.signal = np.stack(
            [
                0.2 * np.sin(2 * np.pi * 1.2 * time + lead / 10)
                + 0.03 * np.sin(2 * np.pi * 60.0 * time)
                + 0.1 * np.sin(2 * np.pi * 0.2 * time)
                for lead in range(12)
            ]
        )

    def test_each_configured_filter_preserves_shape_finiteness_and_input(self):
        for variant in ("F0", "F1", "F2"):
            with self.subTest(variant=variant):
                original = self.signal.copy()
                filtered = apply_filter_variant(self.signal, 500.0, variant, self.config)
                self.assertEqual(filtered.shape, (12, 5000))
                self.assertTrue(np.isfinite(filtered).all())
                np.testing.assert_array_equal(self.signal, original)
                self.assertFalse(np.shares_memory(filtered, self.signal))

    def test_public_filter_functions_preserve_shape(self):
        for filter_fn, kwargs in (
            (butterworth_zero_phase, {"order": 4}),
            (fir_blackman_zero_phase, {"numtaps": 501}),
            (chebyshev_type_ii_zero_phase, {"order": 4, "stopband_attenuation_db": 74}),
        ):
            with self.subTest(filter_fn=filter_fn.__name__):
                result = filter_fn(self.signal, 500.0, padlen=1500, **kwargs)
                self.assertEqual(result.shape, self.signal.shape)
                self.assertTrue(np.isfinite(result).all())

    def test_invalid_layout_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(FilterError):
            butterworth_zero_phase(np.zeros((5000, 12)), 500.0)
        invalid = self.signal.copy()
        invalid[0, 10] = np.nan
        with self.assertRaises(FilterError):
            fir_blackman_zero_phase(invalid, 500.0)

    def test_invalid_frequency_padding_and_variant_are_rejected(self):
        with self.assertRaises(FilterError):
            butterworth_zero_phase(self.signal, 80.0, high_cutoff_hz=40.0)
        with self.assertRaises(FilterError):
            chebyshev_type_ii_zero_phase(self.signal, 500.0, padlen=5000)
        with self.assertRaises(FilterError):
            apply_filter_variant(self.signal, 500.0, "F9", self.config)

    def test_family_specific_parameters_are_validated(self):
        with self.assertRaises(FilterError):
            fir_blackman_zero_phase(self.signal, 500.0, numtaps=500)
        with self.assertRaises(FilterError):
            chebyshev_type_ii_zero_phase(self.signal, 500.0, stopband_attenuation_db=0)


if __name__ == "__main__":
    unittest.main()

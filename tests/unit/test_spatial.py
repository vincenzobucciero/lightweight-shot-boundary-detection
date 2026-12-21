import unittest
from fractions import Fraction

import numpy as np

from shot_detection.data.spatial import (
    parse_ratio,
    resolve_display_ratio,
    calculate_letterbox,
    letterbox_rgb,
    normalize_rgb
)


class SpatialPreprocessingTests(unittest.TestCase):

    def test_valid_ratio(self):
        self.assertEqual(parse_ratio("16:9"), Fraction(16, 9))

    def test_unavailable_ratios(self):
        for value in (None, "UNSPECIFIED", "N/A", "0:1", "1:0"):
            with self.subTest(value=value):
                self.assertIsNone(parse_ratio(value))

    def test_encoded_aspect_ratio_fallback(self):
        result = resolve_display_ratio(128, 128)
        self.assertEqual(result.ratio, Fraction(1, 1))
        self.assertEqual(result.source, "ENCODED_RATIO_FALLBACK")

    def test_declared_sar(self):
        result = resolve_display_ratio(128, 128, "16:9")
        self.assertEqual(result.ratio, Fraction(16, 9))
        self.assertEqual(result.source, "DECLARED_SAR")

    def test_declared_dar_fallback(self):
        result = resolve_display_ratio(128, 128, None, "4:3")
        self.assertEqual(result.ratio, Fraction(4, 3))
        self.assertEqual(result.source, "DECLARED_DAR_FALLBACK")

    def test_sar_dar_disagreement(self):
        result = resolve_display_ratio(128, 128, "16:9", "1:1")
        self.assertEqual(result.ratio, Fraction(16, 9))
        self.assertTrue(result.sar_dar_disagreement)

    def test_square_letterbox(self):
        frame = np.full((128, 128, 3), 255, dtype=np.uint8)

        result, layout = letterbox_rgb(frame)

        self.assertEqual(result.shape, (36, 64, 3))
        self.assertEqual(layout.content_width, 36)
        self.assertEqual(layout.content_height, 36)
        self.assertEqual(layout.left, 14)
        self.assertEqual(layout.right, 14)

        self.assertTrue(np.all(result[:, :14] == 0))
        self.assertTrue(np.all(result[:, 14:50] == 255))
        self.assertTrue(np.all(result[:, 50:] == 0))

    def test_anamorphic_frame(self):
        frame = np.full((128, 128, 3), 255, dtype=np.uint8)

        result, layout = letterbox_rgb(
            frame, sample_aspect_ratio="16:9"
        )

        self.assertEqual(layout.content_width, 64)
        self.assertEqual(layout.content_height, 36)
        self.assertTrue(np.all(result == 255))

    def test_portrait_frame(self):
        frame = np.full((160, 90, 3), 255, dtype=np.uint8)

        result, layout = letterbox_rgb(frame)

        self.assertEqual(layout.content_width, 20)
        self.assertEqual(layout.content_height, 36)
        self.assertEqual(result.shape, (36, 64, 3))

    def test_odd_padding(self):
        ratio = resolve_display_ratio(100, 100)
        layout = calculate_letterbox(ratio, 7, 4)

        self.assertEqual(layout.left, 1)
        self.assertEqual(layout.right, 2)
        self.assertEqual(layout.content_width, 4)

    def test_rgb_channel_order(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:, :, 0] = 255

        result, _ = letterbox_rgb(
            frame, sample_aspect_ratio="16:9"
        )

        self.assertTrue(np.all(result[:, :, 0] == 255))
        self.assertTrue(np.all(result[:, :, 1:] == 0))

    def test_output_dtype(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        result, _ = letterbox_rgb(frame)
        self.assertEqual(result.dtype, np.uint8)

    def test_normalization(self):
        frame = np.array([[[0, 128, 255]]], dtype=np.uint8)
        result = normalize_rgb(frame)

        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(result[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(result[0, 0, 1]), 128 / 255)
        self.assertAlmostEqual(float(result[0, 0, 2]), 1.0)

    def test_invalid_frame_shape(self):
        frame = np.zeros((128, 128), dtype=np.uint8)

        with self.assertRaises(ValueError):
            letterbox_rgb(frame)

    def test_invalid_frame_dtype(self):
        frame = np.zeros((128, 128, 3), dtype=np.float32)

        with self.assertRaises(TypeError):
            letterbox_rgb(frame)

    def test_invalid_dimensions(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            letterbox_rgb(frame, target_width=0)


if __name__ == "__main__":
    unittest.main()

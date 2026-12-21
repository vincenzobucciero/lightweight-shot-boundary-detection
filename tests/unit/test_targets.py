import unittest

import numpy as np

from shot_detection.data.targets import (
    generate_targets,
    HARD_CUT,
    GRADUAL_TRANSITION
)


class TargetGenerationTests(unittest.TestCase):

    def test_hard_cut(self):
        result = generate_targets(10, [[2, 3]])

        self.assertEqual(
            np.flatnonzero(result.targets[:, HARD_CUT]).tolist(),
            [3]
        )

    def test_gradual_transition(self):
        result = generate_targets(10, [[5, 8]])

        self.assertEqual(
            np.flatnonzero(
                result.targets[:, GRADUAL_TRANSITION]
            ).tolist(),
            [6, 7, 8]
        )

    def test_touching_intervals(self):
        result = generate_targets(10, [[1, 2], [2, 5]])

        self.assertEqual(result.targets[2, HARD_CUT], 1)

        self.assertEqual(
            result.targets[3:6, GRADUAL_TRANSITION].tolist(),
            [1, 1, 1]
        )

    def test_first_frame_mask(self):
        result = generate_targets(5, [[0, 1]])
        self.assertFalse(result.mask[0].any())
        self.assertTrue(result.mask[1].all())

    def test_reference_based_negatives(self):
        result = generate_targets(5, [])

        self.assertFalse(result.targets.any())
        self.assertTrue(result.mask[1:].all())

    def test_positive_only_supervision(self):
        result = generate_targets(
            10,
            [[2, 3], [5, 8]],
            supervision="positive_only"
        )

        self.assertEqual(result.mask.sum(), 4)
        self.assertTrue(result.mask[3, HARD_CUT])
        self.assertFalse(result.mask[3, GRADUAL_TRANSITION])

    def test_empty_positive_only_supervision(self):
        result = generate_targets(
            10, [], supervision="positive_only"
        )

        self.assertFalse(result.mask.any())

    def test_zero_length_interval(self):
        result = generate_targets(10, [[4, 4]])

        self.assertEqual(result.invalid_intervals, ((4, 4),))
        self.assertFalse(result.targets.any())

        self.assertEqual(
            np.flatnonzero(result.ambiguous_frames).tolist(),
            [4, 5]
        )

    def test_reversed_interval(self):
        result = generate_targets(10, [[6, 4]])

        self.assertEqual(
            np.flatnonzero(result.ambiguous_frames).tolist(),
            [4, 5, 6, 7]
        )

    def test_outside_video(self):
        result = generate_targets(10, [[12, 15]])

        self.assertEqual(len(result.invalid_intervals), 1)
        self.assertFalse(result.ambiguous_frames.any())

    def test_partially_outside_video(self):
        result = generate_targets(10, [[-2, 1]])

        self.assertEqual(
            np.flatnonzero(result.ambiguous_frames).tolist(),
            [0, 1, 2]
        )

    def test_mask_overrides_valid_positive(self):
        result = generate_targets(
            10, [[2, 3], [3, 3]]
        )

        self.assertEqual(result.targets[3, HARD_CUT], 1)
        self.assertFalse(result.mask[3, HARD_CUT])

    def test_invalid_frame_count(self):
        with self.assertRaises(ValueError):
            generate_targets(0, [])

    def test_integral_float_frame_count(self):
        result = generate_targets(10.0, [[2, 3]])
        self.assertEqual(result.targets.shape, (10, 2))

    def test_fractional_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            generate_targets(10, [[1.5, 3]])

    def test_malformed_interval_rejected(self):
        with self.assertRaises(ValueError):
            generate_targets(10, [[1, 2, 3]])

    def test_overlapping_intervals_rejected(self):
        with self.assertRaises(ValueError):
            generate_targets(10, [[1, 4], [3, 6]])

    def test_evaluation_only_rejected(self):
        with self.assertRaises(ValueError):
            generate_targets(
                10, [], supervision="evaluation_only"
            )

    def test_output_shapes_and_dtypes(self):
        result = generate_targets(10, [[2, 3]])

        self.assertEqual(result.targets.shape, (10, 2))
        self.assertEqual(result.mask.shape, (10, 2))
        self.assertEqual(result.targets.dtype, np.uint8)
        self.assertEqual(result.mask.dtype, np.bool_)


if __name__ == "__main__":
    unittest.main()

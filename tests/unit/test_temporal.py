import unittest

import numpy as np

from shot_detection.data.targets import generate_targets

from shot_detection.data.temporal import (
    WindowSpec,
    make_window,
    iter_windows,
    extract_window_targets
)


class TemporalWindowTests(unittest.TestCase):

    def test_default_spec(self):
        spec = WindowSpec()

        self.assertEqual(spec.window_size, 256)
        self.assertEqual(spec.left_context, 63)
        self.assertEqual(spec.right_context, 62)
        self.assertEqual(spec.core_size, 131)

    def test_invalid_spec(self):
        with self.assertRaises(ValueError):
            WindowSpec(10, 5, 5)

    def test_negative_context(self):
        with self.assertRaises(ValueError):
            WindowSpec(10, -1, 2)

    def test_first_window(self):
        window = make_window(1000, 0)

        self.assertEqual(window.core_start, 0)
        self.assertEqual(window.core_end, 131)
        self.assertEqual(window.pad_left, 63)
        self.assertEqual(window.pad_right, 0)
        self.assertEqual(window.local_core_start, 63)

    def test_interior_window(self):
        window = make_window(1000, 131)

        self.assertEqual(window.read_start, 68)
        self.assertEqual(window.read_end, 324)
        self.assertEqual(window.pad_left, 0)
        self.assertEqual(window.pad_right, 0)

    def test_short_video(self):
        windows = list(iter_windows(10))

        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].actual_core_size, 10)
        self.assertEqual(windows[0].input_mask().sum(), 10)

    def test_exact_core_size(self):
        windows = list(iter_windows(131))
        self.assertEqual(len(windows), 1)

    def test_partial_final_core(self):
        windows = list(iter_windows(132))

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[-1].actual_core_size, 1)
        self.assertEqual(windows[-1].core_end, 132)

    def test_complete_unique_frame_coverage(self):
        for n in (1, 10, 130, 131, 132, 262, 263, 1000):
            with self.subTest(frame_count=n):

                covered = []

                for window in iter_windows(n):
                    indices = window.frame_indices()

                    covered.extend(
                        indices[window.core_mask()].tolist()
                    )

                self.assertEqual(covered, list(range(n)))

    def test_virtual_indices(self):
        window = make_window(10, 0)

        indices = window.frame_indices()

        self.assertEqual(len(indices), 256)
        self.assertEqual(np.count_nonzero(indices == -1), 246)

    def test_context_not_supervised(self):
        spec = WindowSpec(8, 2, 1)

        sequence = generate_targets(
            20,
            [[3, 4], [4, 5], [5, 6]]
        )

        window = make_window(20, 5, spec)

        result = extract_window_targets(
            sequence, window
        )

        # Global frame 4 is real context, not supervised.
        self.assertEqual(result.frame_indices[1], 4)
        self.assertEqual(result.targets[1, 0], 1)
        self.assertFalse(result.supervision_mask[1].any())

        # Global frame 5 belongs to the central core.
        self.assertEqual(result.frame_indices[2], 5)
        self.assertTrue(result.supervision_mask[2, 0])

    def test_padding_not_supervised(self):
        sequence = generate_targets(10, [[1, 2]])

        result = extract_window_targets(
            sequence,
            make_window(10, 0)
        )

        self.assertFalse(
            result.supervision_mask[
                ~result.input_mask
            ].any()
        )

    def test_first_frame_remains_masked(self):
        sequence = generate_targets(10, [])

        result = extract_window_targets(
            sequence,
            make_window(10, 0)
        )

        positions = result.frame_indices == 0

        self.assertFalse(
            result.supervision_mask[positions].any()
        )

    def test_positive_only_preserved(self):
        sequence = generate_targets(
            10,
            [[2, 3]],
            supervision="positive_only"
        )

        result = extract_window_targets(
            sequence,
            make_window(10, 0)
        )

        self.assertEqual(
            result.supervision_mask.sum(), 1
        )

    def test_global_mask_reconstruction(self):
        sequence = generate_targets(
            300,
            [[2, 3], [50, 60], [150, 150]]
        )

        reconstructed = np.zeros_like(sequence.mask)

        for window in iter_windows(300):
            result = extract_window_targets(
                sequence, window
            )

            reconstructed[
                result.frame_indices[result.core_mask]
            ] = result.supervision_mask[result.core_mask]

        self.assertTrue(
            np.array_equal(reconstructed, sequence.mask)
        )

    def test_invalid_frame_count(self):
        with self.assertRaises(ValueError):
            list(iter_windows(0))

    def test_mismatched_target_length(self):
        sequence = generate_targets(10, [])
        window = make_window(20, 0)

        with self.assertRaises(ValueError):
            extract_window_targets(sequence, window)


if __name__ == "__main__":
    unittest.main()

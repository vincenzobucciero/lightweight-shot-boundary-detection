import unittest

import numpy as np

from shot_detection.data.buffer import (
    BufferStatistics,
    iter_buffered_windows
)

from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows,
    make_window
)


SHAPE = (2, 3, 3)


def synthetic_frames(n):
    for index in range(n):
        yield np.full(
            SHAPE,
            index % 256,
            dtype=np.uint8
        )


class BufferTests(unittest.TestCase):

    def test_exhaustive_frame_alignment(self):
        for result in iter_buffered_windows(
            synthetic_frames(300),
            iter_windows(300),
            frame_shape=SHAPE
        ):
            indices = result.window.frame_indices()

            for local, global_index in enumerate(indices):
                expected = (
                    0 if global_index < 0
                    else global_index % 256
                )

                self.assertTrue(
                    np.all(result.frames[local] == expected)
                )

    def test_buffer_size_bound(self):
        stats = BufferStatistics()

        list(iter_buffered_windows(
            synthetic_frames(1000),
            iter_windows(1000),
            frame_shape=SHAPE,
            statistics=stats
        ))

        self.assertLessEqual(
            stats.max_buffered_frames, 256
        )

        self.assertEqual(stats.decoded_frames, 1000)
        self.assertTrue(stats.full_stream_validated)

    def test_frame_reuse(self):
        stats = BufferStatistics()

        windows = list(iter_windows(300))

        list(iter_buffered_windows(
            synthetic_frames(300),
            windows,
            frame_shape=SHAPE,
            statistics=stats
        ))

        expected_positions = sum(
            w.read_end - w.read_start
            for w in windows
        )

        self.assertGreater(
            stats.reused_frame_positions, 0
        )

        self.assertEqual(
            stats.buffered_unique_frames
            + stats.reused_frame_positions,
            expected_positions
        )

    def test_sparse_full_validation(self):
        stats = BufferStatistics()
        spec = WindowSpec(8, 2, 1)

        windows = [
            make_window(30, 0, spec),
            make_window(30, 20, spec)
        ]

        list(iter_buffered_windows(
            synthetic_frames(30),
            windows,
            frame_shape=SHAPE,
            statistics=stats
        ))

        self.assertEqual(stats.decoded_frames, 30)
        self.assertGreater(stats.skipped_frames, 0)
        self.assertGreater(stats.drained_frames, 0)
        self.assertTrue(stats.full_stream_validated)

    def test_sparse_prefix_decoding(self):
        stats = BufferStatistics()
        spec = WindowSpec(8, 2, 1)

        window = make_window(30, 0, spec)

        list(iter_buffered_windows(
            synthetic_frames(30),
            [window],
            frame_shape=SHAPE,
            validate_full_stream=False,
            statistics=stats
        ))

        self.assertEqual(
            stats.decoded_frames, window.read_end
        )

        self.assertFalse(stats.full_stream_validated)

    def test_padding_value(self):
        result = next(iter_buffered_windows(
            synthetic_frames(10),
            [make_window(10, 0)],
            frame_shape=SHAPE,
            padding_value=99
        ))

        invalid = result.window.frame_indices() < 0

        self.assertTrue(
            np.all(result.frames[invalid] == 99)
        )

    def test_reused_source_array(self):

        def source():
            frame = np.zeros(SHAPE, dtype=np.uint8)

            for i in range(10):
                frame.fill(i)
                yield frame

        result = next(iter_buffered_windows(
            source(),
            [make_window(10, 0)],
            frame_shape=SHAPE
        ))

        for local, index in enumerate(
            result.window.frame_indices()
        ):
            if index >= 0:
                self.assertTrue(
                    np.all(result.frames[local] == index)
                )

    def test_output_mutation_does_not_change_cache(self):

        iterator = iter_buffered_windows(
            synthetic_frames(300),
            iter_windows(300),
            frame_shape=SHAPE
        )

        first = next(iterator)
        first.frames.fill(0)

        second = next(iterator)

        local_index = (
            100 - second.window.logical_start
        )

        self.assertTrue(
            np.all(second.frames[local_index] == 100)
        )

        iterator.close()

    def test_truncated_stream(self):
        with self.assertRaises(RuntimeError):
            list(iter_buffered_windows(
                synthetic_frames(9),
                iter_windows(10),
                frame_shape=SHAPE
            ))

    def test_excess_frames(self):
        with self.assertRaises(RuntimeError):
            list(iter_buffered_windows(
                synthetic_frames(11),
                iter_windows(10),
                frame_shape=SHAPE
            ))

    def test_unordered_windows(self):
        windows = list(iter_windows(300))

        with self.assertRaises(ValueError):
            list(iter_buffered_windows(
                synthetic_frames(300),
                reversed(windows),
                frame_shape=SHAPE
            ))

    def test_invalid_frame_dtype(self):
        source = [
            np.zeros(SHAPE, dtype=np.float32)
        ]

        with self.assertRaises(TypeError):
            list(iter_buffered_windows(
                source,
                iter_windows(1),
                frame_shape=SHAPE
            ))

    def test_mixed_video_window_lengths(self):
        with self.assertRaises(ValueError):
            list(iter_buffered_windows(
                synthetic_frames(300),
                [
                    make_window(300, 0),
                    make_window(301, 131)
                ],
                frame_shape=SHAPE
            ))

    def test_empty_window_selection(self):
        stats = BufferStatistics()

        result = list(iter_buffered_windows(
            synthetic_frames(10),
            [],
            frame_shape=SHAPE,
            statistics=stats
        ))

        self.assertEqual(result, [])
        self.assertEqual(stats.decoded_frames, 0)


if __name__ == "__main__":
    unittest.main()

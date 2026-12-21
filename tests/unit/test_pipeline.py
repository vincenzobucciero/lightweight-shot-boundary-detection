import unittest
from unittest.mock import patch

import numpy as np

from shot_detection.data.buffer import BufferStatistics
from shot_detection.data.pipeline import iter_video_samples
from shot_detection.data.targets import generate_targets

from shot_detection.data.temporal import (
    WindowSpec,
    make_window
)

from shot_detection.data.video import VideoGeometry


GEOMETRY = VideoGeometry(
    width=3,
    height=2,
    stream_index=0,
    sample_aspect_ratio="1:1",
    display_aspect_ratio="3:2"
)

SPEC = WindowSpec(
    window_size=8,
    left_context=2,
    right_context=1
)


def fake_frames(n):

    for i in range(n):

        yield np.full(
            (2, 3, 3),
            i,
            dtype=np.uint8
        )


class PipelineTests(unittest.TestCase):

    def run_pipeline(
        self,
        n=20,
        intervals=None,
        supervision="reference_based",
        selected=None,
        full_validation=True,
        statistics=None
    ):

        if intervals is None:
            intervals = [[2, 3], [5, 8]]

        return list(iter_video_samples(
            path="synthetic.mp4",
            frame_count=n,
            intervals=intervals,
            supervision=supervision,
            window_spec=SPEC,
            selected_windows=selected,
            target_width=3,
            target_height=2,
            geometry=GEOMETRY,
            validate_full_stream=full_validation,
            statistics=statistics
        ))

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_sample_shapes_and_dtypes(self, decoder):

        decoder.return_value = fake_frames(20)

        samples = self.run_pipeline()

        for sample in samples:
            self.assertEqual(sample.frames.shape, (8, 2, 3, 3))
            self.assertEqual(sample.targets.shape, (8, 2))
            self.assertEqual(sample.supervision_mask.shape, (8, 2))

            self.assertEqual(sample.frames.dtype, np.uint8)
            self.assertEqual(sample.targets.dtype, np.uint8)
            self.assertEqual(sample.supervision_mask.dtype, np.bool_)

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_global_frame_and_target_alignment(self, decoder):

        decoder.return_value = fake_frames(20)

        sequence = generate_targets(
            20, [[2, 3], [5, 8]]
        )

        reconstructed = np.zeros_like(sequence.mask)
        coverage = []

        samples = self.run_pipeline()

        for sample in samples:

            indices = sample.frame_indices[sample.core_mask]

            coverage.extend(indices.tolist())

            reconstructed[indices] = (
                sample.supervision_mask[sample.core_mask]
            )

            for position in np.flatnonzero(sample.input_mask):
                global_index = sample.frame_indices[position]

                self.assertTrue(
                    np.all(sample.frames[position] == global_index)
                )

            self.assertTrue(np.array_equal(
                sample.targets[sample.core_mask],
                sequence.targets[indices]
            ))

        self.assertEqual(coverage, list(range(20)))

        self.assertTrue(np.array_equal(
            reconstructed, sequence.mask
        ))

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_positive_only_pipeline(self, decoder):

        decoder.return_value = fake_frames(20)

        samples = self.run_pipeline(
            supervision="positive_only"
        )

        known = sum(
            int(sample.supervision_mask.sum())
            for sample in samples
        )

        self.assertEqual(known, 4)

        for sample in samples:
            self.assertFalse(np.any(
                sample.supervision_mask
                & (sample.targets == 0)
            ))

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_sparse_prefix_pipeline(self, decoder):

        decoder.return_value = fake_frames(20)

        stats = BufferStatistics()

        window = make_window(20, 5, SPEC)

        samples = self.run_pipeline(
            selected=[window],
            full_validation=False,
            statistics=stats
        )

        self.assertEqual(len(samples), 1)
        self.assertEqual(stats.decoded_frames, window.read_end)
        self.assertFalse(stats.full_stream_validated)

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_full_stream_validation(self, decoder):

        decoder.return_value = fake_frames(20)

        stats = BufferStatistics()

        self.run_pipeline(statistics=stats)

        self.assertEqual(stats.decoded_frames, 20)
        self.assertTrue(stats.full_stream_validated)

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_incompatible_window_rejected(self, decoder):

        decoder.return_value = fake_frames(20)

        with self.assertRaises(ValueError):
            self.run_pipeline(
                selected=[make_window(21, 0, SPEC)]
            )

    @patch("shot_detection.data.pipeline.iter_preprocessed_frames")
    def test_empty_selection(self, decoder):

        decoder.return_value = fake_frames(20)

        stats = BufferStatistics()

        samples = self.run_pipeline(
            selected=[],
            statistics=stats
        )

        self.assertEqual(samples, [])
        self.assertEqual(stats.decoded_frames, 0)


if __name__ == "__main__":
    unittest.main()

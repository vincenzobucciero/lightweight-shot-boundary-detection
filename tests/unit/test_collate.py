import unittest

from dataclasses import replace

import numpy as np

from shot_detection.data.collate import (
    collate_samples,
    iter_batches
)
from shot_detection.data.dataset import DatasetSample
from shot_detection.data.pipeline import VideoWindowSample
from shot_detection.data.targets import generate_targets
from shot_detection.data.temporal import (
    make_window,
    extract_window_targets
)


class CollateTests(unittest.TestCase):

    @staticmethod
    def make_sample(
        filename="video.mp4",
        core_start=0,
        role="training"
    ):

        window = make_window(
            140,
            core_start
        )

        sequence = generate_targets(
            140,
            [[0, 1]],
            "reference_based"
        )

        labels = extract_window_targets(
            sequence,
            window
        )

        frames = np.zeros(
            (256, 36, 64, 3),
            dtype=np.uint8
        )

        frames[labels.input_mask] = [10, 20, 30]

        return DatasetSample(
            source_split="train",
            filename=filename,
            role=role,
            sample=VideoWindowSample(
                frames=frames,
                targets=labels.targets,
                supervision_mask=labels.supervision_mask,
                input_mask=labels.input_mask,
                core_mask=labels.core_mask,
                frame_indices=labels.frame_indices,
                window=window
            )
        )

    def test_batch_shapes(self):

        items = [
            self.make_sample("one.mp4"),
            self.make_sample("two.mp4")
        ]

        batch = collate_samples(items)

        self.assertEqual(
            batch.frames.shape,
            (2, 256, 3, 36, 64)
        )

        self.assertEqual(
            batch.targets.shape,
            (2, 256, 2)
        )

        self.assertEqual(
            batch.supervision_mask.shape,
            (2, 256, 2)
        )

        self.assertEqual(
            batch.input_mask.shape,
            (2, 256)
        )

        self.assertEqual(
            batch.core_mask.shape,
            (2, 256)
        )

        self.assertEqual(
            batch.frame_indices.shape,
            (2, 256)
        )

        self.assertEqual(batch.batch_size, 2)

    def test_batch_dtypes(self):

        batch = collate_samples(
            [self.make_sample()]
        )

        self.assertEqual(batch.frames.dtype, np.uint8)
        self.assertEqual(batch.targets.dtype, np.uint8)

        self.assertEqual(
            batch.supervision_mask.dtype,
            np.bool_
        )

        self.assertEqual(batch.input_mask.dtype, np.bool_)
        self.assertEqual(batch.core_mask.dtype, np.bool_)
        self.assertEqual(batch.frame_indices.dtype, np.int64)

    def test_contiguous_arrays(self):

        batch = collate_samples(
            [self.make_sample()]
        )

        for array in (
            batch.frames,
            batch.targets,
            batch.supervision_mask,
            batch.input_mask,
            batch.core_mask,
            batch.frame_indices
        ):
            self.assertTrue(array.flags.c_contiguous)

    def test_rgb_channel_order(self):

        item = self.make_sample()

        batch = collate_samples([item])

        index = np.flatnonzero(
            item.sample.input_mask
        )[0]

        np.testing.assert_array_equal(
            batch.frames[0, index, :, 0, 0],
            [10, 20, 30]
        )

    def test_target_alignment(self):

        items = [
            self.make_sample(core_start=0),
            self.make_sample(core_start=131)
        ]

        batch = collate_samples(items)

        for index, item in enumerate(items):

            for name in (
                "targets",
                "supervision_mask",
                "input_mask",
                "core_mask",
                "frame_indices"
            ):

                np.testing.assert_array_equal(
                    getattr(batch, name)[index],
                    getattr(item.sample, name)
                )

            np.testing.assert_array_equal(
                batch.frames[index].transpose(0, 2, 3, 1),
                item.sample.frames
            )

    def test_identity_preservation(self):

        items = [
            self.make_sample("one.mp4"),
            self.make_sample("two.mp4")
        ]

        batch = collate_samples(items)

        self.assertEqual(
            batch.identities,
            tuple(item.identity for item in items)
        )

        self.assertEqual(batch.role, "training")

    def test_batch_memory_independence(self):

        item = self.make_sample()

        batch = collate_samples([item])

        original = item.sample.frames.copy()

        batch.frames[:] = 255

        np.testing.assert_array_equal(
            item.sample.frames,
            original
        )

    def test_empty_batch_rejected(self):

        with self.assertRaises(ValueError):
            collate_samples([])

    def test_duplicate_identity_rejected(self):

        item = self.make_sample()

        with self.assertRaises(ValueError):
            collate_samples([item, item])

    def test_mixed_roles_rejected(self):

        items = [
            self.make_sample("one.mp4"),
            self.make_sample(
                "two.mp4",
                role="validation"
            )
        ]

        with self.assertRaises(ValueError):
            collate_samples(items)

    def test_invalid_frame_dtype(self):

        item = self.make_sample()

        invalid = replace(
            item,
            sample=replace(
                item.sample,
                frames=item.sample.frames.astype(np.float32)
            )
        )

        with self.assertRaises(ValueError):
            collate_samples([invalid])

    def test_supervision_outside_core(self):

        item = self.make_sample()

        mask = item.sample.supervision_mask.copy()
        mask[0, 0] = True

        invalid = replace(
            item,
            sample=replace(
                item.sample,
                supervision_mask=mask
            )
        )

        with self.assertRaises(ValueError):
            collate_samples([invalid])

    def test_partial_final_batch(self):

        items = [
            self.make_sample("{}.mp4".format(i))
            for i in range(5)
        ]

        batches = list(
            iter_batches(items, batch_size=2)
        )

        self.assertEqual(
            [batch.batch_size for batch in batches],
            [2, 2, 1]
        )

        identities = [
            identity
            for batch in batches
            for identity in batch.identities
        ]

        self.assertEqual(
            identities,
            [item.identity for item in items]
        )

    def test_invalid_batch_size(self):

        for value in (0, -1, True, 1.5):

            with self.assertRaises(ValueError):
                list(iter_batches([], value))

    def test_empty_iterator(self):

        self.assertEqual(
            list(iter_batches([], batch_size=2)),
            []
        )


if __name__ == "__main__":
    unittest.main()

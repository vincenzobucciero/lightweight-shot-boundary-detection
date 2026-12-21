import hashlib
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np

from shot_detection.data.dataset import (
    ClipShotsWindowDataset
)
from shot_detection.data.pipeline import VideoWindowSample
from shot_detection.data.targets import generate_targets
from shot_detection.data.temporal import (
    iter_windows,
    extract_window_targets
)


class DatasetTests(unittest.TestCase):

    def setUp(self):

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.root = Path(self.directory.name)

        self.pins = {}
        self.split_rows = []
        self.index_rows = []

        self.annotations = {
            "train": {},
            "only_gradual": {}
        }

        self.add_video(
            "train",
            "train_a.mp4",
            "training",
            "reference_based"
        )

        self.add_video(
            "train",
            "train_b.mp4",
            "training",
            "reference_based"
        )

        self.add_video(
            "train",
            "validation.mp4",
            "validation",
            "reference_based"
        )

        self.add_video(
            "only_gradual",
            "supplemental.mp4",
            "supplemental",
            "positive_only"
        )

        self.write_fixture()

        patcher = patch(
            "shot_detection.data.dataset.PINS",
            self.pins
        )

        patcher.start()
        self.addCleanup(patcher.stop)

    def save(self, relative_path, data):

        path = self.root / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_bytes(data)

        self.pins[relative_path] = (
            hashlib.sha256(data).hexdigest()
        )

    def add_video(
        self,
        source_split,
        filename,
        role,
        supervision
    ):

        n = 140
        intervals = [[0, 1]]

        relative_path = (
            "videos/{}/{}".format(
                source_split,
                filename
            )
        )

        path = self.root / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_bytes(b"synthetic-video")

        self.split_rows.append({
            "source_split": source_split,
            "filename": filename,
            "role": role,
            "supervision": supervision,
            "relative_path": relative_path,
            "decoded_frames": n
        })

        self.annotations[source_split][filename] = {
            "frame_num": n,
            "transitions": intervals
        }

        sequence = generate_targets(
            n,
            intervals,
            supervision
        )

        for window in iter_windows(n):

            labels = extract_window_targets(
                sequence,
                window
            )

            pos = np.sum(
                (labels.targets == 1)
                & labels.supervision_mask,
                axis=0
            ).tolist()

            neg = np.sum(
                (labels.targets == 0)
                & labels.supervision_mask,
                axis=0
            ).tolist()

            if pos[0]:
                category = "hard_only"

            elif sum(neg):
                category = "reference_negative_only"

            else:
                category = "no_supervision"

            self.index_rows.append({
                "source_split": source_split,
                "filename": filename,
                "role": role,
                "frame_count": n,
                "core_start": window.core_start,
                "core_end": window.core_end,
                "read_start": window.read_start,
                "read_end": window.read_end,
                "pad_left": window.pad_left,
                "pad_right": window.pad_right,
                "category": category,
                "supervised_positives": pos,
                "supervised_negatives": neg
            })

    def write_fixture(self):

        self.save(
            "manifests/development_split_v1.jsonl",
            "".join(
                json.dumps(r) + "\n"
                for r in self.split_rows
            ).encode()
        )

        self.save(
            "manifests/development_window_index_v1.jsonl",
            "".join(
                json.dumps(r) + "\n"
                for r in self.index_rows
            ).encode()
        )

        for source, annotations in self.annotations.items():

            self.save(
                "annotations/{}.json".format(source),
                json.dumps(annotations).encode()
            )

    @staticmethod
    def fake_pipeline(**kwargs):

        sequence = generate_targets(
            kwargs["frame_count"],
            kwargs["intervals"],
            kwargs["supervision"]
        )

        for window in kwargs["selected_windows"]:

            labels = extract_window_targets(
                sequence,
                window
            )

            yield VideoWindowSample(
                frames=np.zeros(
                    (256, 36, 64, 3),
                    dtype=np.uint8
                ),
                targets=labels.targets,
                supervision_mask=labels.supervision_mask,
                input_mask=labels.input_mask,
                core_mask=labels.core_mask,
                frame_indices=labels.frame_indices,
                window=window
            )

    def test_training_membership(self):

        dataset = ClipShotsWindowDataset(self.root)

        self.assertEqual(len(dataset), 4)
        self.assertEqual(len(dataset.video_keys), 2)

    def test_validation_membership(self):

        dataset = ClipShotsWindowDataset(
            self.root,
            role="validation"
        )

        self.assertEqual(len(dataset), 2)
        self.assertEqual(len(dataset.video_keys), 1)

    def test_supplemental_membership(self):

        dataset = ClipShotsWindowDataset(
            self.root,
            role="supplemental"
        )

        self.assertEqual(len(dataset), 1)
        self.assertEqual(
            dataset.supervision,
            "positive_only"
        )

    def test_test_role_rejected(self):

        with self.assertRaises(ValueError):

            ClipShotsWindowDataset(
                self.root,
                role="test"
            )

    def test_validation_prefix_rejected(self):

        with self.assertRaises(ValueError):

            ClipShotsWindowDataset(
                self.root,
                role="validation",
                validate_full_stream=False
            )

    def test_checksum_mismatch(self):

        path = (
            self.root
            / "manifests/development_window_index_v1.jsonl"
        )

        data = path.read_bytes()
        path.write_bytes(data.replace(b"\n", b" \n", 1))

        with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):

            ClipShotsWindowDataset(self.root)

    def test_geometry_mismatch(self):

        self.index_rows[0]["pad_left"] += 1
        self.write_fixture()

        with self.assertRaises(ValueError):

            ClipShotsWindowDataset(self.root)

    def test_invalid_video_path(self):

        self.split_rows[0]["relative_path"] = "../video.mp4"
        self.write_fixture()

        with self.assertRaises(ValueError):

            ClipShotsWindowDataset(self.root)

    def test_multi_video_iteration(self):

        dataset = ClipShotsWindowDataset(self.root)

        with patch(
            "shot_detection.data.dataset.iter_video_samples",
            side_effect=self.fake_pipeline
        ) as pipeline:

            samples = list(dataset)

        self.assertEqual(len(samples), 4)
        self.assertEqual(pipeline.call_count, 2)

        self.assertEqual(
            [sample.identity for sample in samples],
            [
                ("train", "train_a.mp4", 0),
                ("train", "train_a.mp4", 131),
                ("train", "train_b.mp4", 0),
                ("train", "train_b.mp4", 131)
            ]
        )

    def test_supplemental_positive_only(self):

        dataset = ClipShotsWindowDataset(
            self.root,
            role="supplemental"
        )

        with patch(
            "shot_detection.data.dataset.iter_video_samples",
            side_effect=self.fake_pipeline
        ):

            samples = list(dataset)

        for item in samples:

            sample = item.sample

            negatives = (
                (sample.targets == 0)
                & sample.supervision_mask
            )

            self.assertFalse(negatives.any())

    def test_incomplete_video_iteration(self):

        dataset = ClipShotsWindowDataset(self.root)

        with patch(
            "shot_detection.data.dataset.iter_video_samples",
            return_value=(item for item in ())
        ):

            with self.assertRaises(RuntimeError):
                list(dataset)

    def test_supervision_mismatch(self):

        self.index_rows[0]["supervised_positives"][0] += 1

        self.write_fixture()

        dataset = ClipShotsWindowDataset(self.root)

        with patch(
            "shot_detection.data.dataset.iter_video_samples",
            side_effect=self.fake_pipeline
        ):

            with self.assertRaises(RuntimeError):
                list(dataset)


if __name__ == "__main__":
    unittest.main()

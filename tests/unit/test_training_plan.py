import copy
import json
import tempfile
import unittest
from pathlib import Path

from shot_detection.training.experiment import (
    build_epoch_plan,
    load_training_configuration
)


class FakeDataset:
    def __init__(self):
        self.video_keys = [("train", "a.mp4"), ("train", "b.mp4")]
        self.groups = {
            k: [
                ({"source_split": k[0], "filename": k[1], "core_start": i}, None)
                for i in range(n)
            ]
            for k, n in zip(self.video_keys, (3, 2))
        }
        self.visited = []

    def iter_video(self, key):
        self.visited.append(key)
        for row, _ in self.groups[key]:
            yield (row["filename"], row["core_start"])


def config():
    return {
        "schema_version": 1,
        "experiment_type": "smoke",
        "seed": 42,
        "deterministic": True,
        "epochs": 2,
        "batch_size": 2,
        "precision": "float32",
        "optimizer": {"name": "AdamW", "learning_rate": 0.0003,
                      "weight_decay": 0.0001},
        "scheduler": {"name": "constant"},
        "gradient_clip_norm": 1.0,
        "dataset": {"training_mode": "exhaustive",
                    "training_window_budget": None,
                    "training_video_keys": [["train", "a.mp4"]],
                    "validation_video_keys": [["train", "b.mp4"]],
                    "shuffle_training_videos": True,
                    "supplemental_enabled": False},
        "checkpoint": {"every_batches": 1, "save_every_epoch": True},
        "logging": {"every_batches": 1}
    }


class TrainingPlanTests(unittest.TestCase):
    def load(self, obj):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "configuration.json"
            p.write_text(json.dumps(obj))
            return load_training_configuration(p)

    def test_strict_configuration(self):
        actual, digest = self.load(config())
        self.assertEqual(actual, config())
        self.assertEqual(len(digest), 64)

    def test_positive_weight_override(self):
        c = config()
        c["loss"] = {"positive_weights": [14.0, 56.0]}
        actual, _ = self.load(c)
        self.assertEqual(actual["loss"], c["loss"])

    def test_reject_invalid_positive_weights(self):
        c = config()
        c["loss"] = {"positive_weights": [14.0, 0.0]}
        with self.assertRaises(ValueError):
            self.load(c)

    def test_reject_unsupported_fields(self):
        c = config()
        c["optimizer"]["lr"] = 1.0
        with self.assertRaises(ValueError):
            self.load(c)

    def test_reject_full_subset(self):
        c = config()
        c["experiment_type"] = "full"
        with self.assertRaises(ValueError):
            self.load(c)

    def test_reject_supplemental(self):
        c = config()
        c["dataset"]["supplemental_enabled"] = True
        with self.assertRaises(ValueError):
            self.load(c)

    def test_reject_overlap(self):
        c = config()
        c["dataset"]["validation_video_keys"] = copy.deepcopy(
            c["dataset"]["training_video_keys"]
        )
        with self.assertRaises(ValueError):
            self.load(c)

    def test_deterministic_membership(self):
        ds = FakeDataset()
        a = build_epoch_plan(ds, None, 42, 1, True)
        b = build_epoch_plan(ds, None, 42, 1, True)
        self.assertEqual(a.sha256, b.sha256)
        self.assertEqual(list(a.samples()), list(b.samples()))
        self.assertEqual(a.window_count, 5)

    def test_cursor_skips_previous_video(self):
        ds = FakeDataset()
        plan = build_epoch_plan(ds, None, 42, 0, False)
        all_samples = list(plan.samples())
        ds.visited.clear()
        self.assertEqual(list(plan.samples(4)), all_samples[4:])
        self.assertEqual(ds.visited, [("train", "b.mp4")])

    def test_cursor_at_end(self):
        ds = FakeDataset()
        plan = build_epoch_plan(ds, None, 42, 0, False)
        self.assertEqual(list(plan.samples(5)), [])
        self.assertEqual(ds.visited, [])

    def test_video_validated_before_final_sample(self):
        ds = FakeDataset()
        completed = []
        original = ds.iter_video

        def recording(key):
            yield from original(key)
            completed.append(key)

        ds.iter_video = recording
        plan = build_epoch_plan(ds, None, 42, 0, False)
        samples = plan.samples()
        next(samples)
        next(samples)
        self.assertEqual(completed, [])
        next(samples)
        self.assertEqual(completed, [("train", "a.mp4")])
        samples.close()

    def test_invalid_cursor_and_role_membership(self):
        ds = FakeDataset()
        plan = build_epoch_plan(ds, None, 42, 0, False)
        with self.assertRaises(ValueError):
            list(plan.samples(6))
        with self.assertRaises(ValueError):
            build_epoch_plan(ds, [["train", "absent.mp4"]], 42, 0, False)


if __name__ == "__main__":
    unittest.main()

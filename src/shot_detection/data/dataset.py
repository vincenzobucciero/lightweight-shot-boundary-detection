"""Checksum-pinned, multi-video ClipShots window dataset."""

import hashlib
import json

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np

from shot_detection.data.pipeline import (
    VideoWindowSample,
    iter_video_samples
)
from shot_detection.data.sampling import (
    select_windows,
    window_key
)
from shot_detection.data.temporal import (
    WindowSpec,
    make_window
)


PINS = {
    "manifests/development_split_v1.jsonl":
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "manifests/development_window_index_v1.jsonl":
        "e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316",
    "annotations/train.json":
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0",
    "annotations/only_gradual.json":
        "e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53"
}


ROLE_SOURCES = {
    "training": "train",
    "validation": "train",
    "supplemental": "only_gradual"
}


ROLE_SUPERVISION = {
    "training": "reference_based",
    "validation": "reference_based",
    "supplemental": "positive_only"
}


@dataclass(frozen=True)
class DatasetSample:

    source_split: str
    filename: str
    role: str
    sample: VideoWindowSample

    @property
    def identity(self):
        return (
            self.source_split,
            self.filename,
            self.sample.window.core_start
        )


def verified_jsonl(root, relative_path, role=None):
    """Verify the complete file while retaining the requested role."""

    digest = hashlib.sha256()
    rows = []

    with (root / relative_path).open("rb") as handle:

        for line in handle:

            digest.update(line)

            row = json.loads(line)

            if role is None or row["role"] == role:
                rows.append(row)

    if digest.hexdigest() != PINS[relative_path]:
        raise RuntimeError(
            "Checksum mismatch: " + relative_path
        )

    return rows


def verified_json(root, relative_path):

    data = (root / relative_path).read_bytes()

    if hashlib.sha256(data).hexdigest() != PINS[relative_path]:
        raise RuntimeError(
            "Checksum mismatch: " + relative_path
        )

    return json.loads(data)


class ClipShotsWindowDataset:
    """Iterate selected development windows grouped by source video.

    Training, validation and supplemental supervision remain separate.

    Test annotations are deliberately unsupported.
    """

    def __init__(
        self,
        dataset_root,
        role="training",
        mode="exhaustive",
        seed=42,
        epoch=0,
        budget=None,
        weights=None,
        validate_full_stream=True,
        ffmpeg="ffmpeg",
        ffprobe="ffprobe"
    ):

        if role not in ROLE_SOURCES:
            raise ValueError("Unsupported dataset role")

        if type(validate_full_stream) is not bool:
            raise ValueError("Invalid stream validation flag")

        if not validate_full_stream and (
            role != "training" or mode != "stratified_subset"
        ):
            raise ValueError(
                "Prefix decoding is restricted to training subsets"
            )

        self.root = Path(dataset_root).resolve()
        self.role = role
        self.source_split = ROLE_SOURCES[role]
        self.supervision = ROLE_SUPERVISION[role]

        self.spec = WindowSpec()

        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe

        self.validate_full_stream = validate_full_stream

        split_rows = verified_jsonl(
            self.root,
            "manifests/development_split_v1.jsonl",
            role=role
        )

        index_rows = verified_jsonl(
            self.root,
            "manifests/development_window_index_v1.jsonl",
            role=role
        )

        self.annotations = verified_json(
            self.root,
            "annotations/{}.json".format(self.source_split)
        )

        self.records = {}

        for record in split_rows:

            key = (
                record["source_split"],
                record["filename"]
            )

            if key in self.records:
                raise ValueError("Duplicate video identity")

            if record["source_split"] != self.source_split:
                raise ValueError("Unexpected source split")

            if record["supervision"] != self.supervision:
                raise ValueError("Unexpected supervision policy")

            filename = record["filename"]

            if (
                not filename
                or Path(filename).name != filename
                or filename in (".", "..")
            ):
                raise ValueError("Invalid video filename")

            expected_path = (
                Path("videos")
                / self.source_split
                / filename
            )

            if Path(record["relative_path"]) != expected_path:
                raise ValueError("Unexpected video path")

            n = record["decoded_frames"]

            if type(n) is not int or n <= 0:
                raise ValueError("Invalid video frame count")

            if filename not in self.annotations:
                raise ValueError("Missing video annotation")

            if self.annotations[filename]["frame_num"] != n:
                raise ValueError("Annotation frame count mismatch")

            self.records[key] = record

        selected = select_windows(
            index_rows,
            role=role,
            mode=mode,
            seed=seed,
            epoch=epoch,
            budget=budget,
            weights=weights
        )

        self.groups = defaultdict(list)

        for row in selected:

            key = (
                row["source_split"],
                row["filename"]
            )

            if key not in self.records:
                raise ValueError("Window has no eligible video")

            record = self.records[key]
            n = record["decoded_frames"]

            if row["frame_count"] != n:
                raise ValueError("Window frame count mismatch")

            if row["core_start"] % self.spec.core_size != 0:
                raise ValueError("Unaligned window core")

            window = make_window(
                n,
                row["core_start"],
                self.spec
            )

            for field in (
                "core_start",
                "core_end",
                "read_start",
                "read_end",
                "pad_left",
                "pad_right"
            ):
                if row[field] != getattr(window, field):
                    raise ValueError(
                        "Window geometry mismatch: " + field
                    )

            self.groups[key].append((row, window))

        self.video_keys = tuple(sorted(self.groups))

        self.window_count = sum(
            len(group) for group in self.groups.values()
        )

    def __len__(self):
        return self.window_count

    def summary(self):

        categories = {}

        for group in self.groups.values():
            for row, _ in group:

                category = row["category"]

                categories[category] = (
                    categories.get(category, 0) + 1
                )

        return {
            "role": self.role,
            "source_split": self.source_split,
            "supervision": self.supervision,
            "eligible_video_records": len(self.records),
            "selected_videos": len(self.video_keys),
            "selected_windows": len(self),
            "categories": categories,
            "validate_full_stream": self.validate_full_stream
        }

    def iter_video(self, key):
        """Iterate all selected windows for one video."""

        if key not in self.groups:
            raise KeyError("Video has no selected windows")

        record = self.records[key]
        group = self.groups[key]

        path = (
            self.root / record["relative_path"]
        ).resolve()

        if self.root not in path.parents:
            raise ValueError("Video path escapes dataset root")

        if not path.is_file():
            raise FileNotFoundError(str(path))

        annotation = self.annotations[record["filename"]]

        samples = iter_video_samples(
            path=path,
            frame_count=record["decoded_frames"],
            intervals=annotation["transitions"],
            supervision=self.supervision,
            window_spec=self.spec,
            selected_windows=[
                window for _, window in group
            ],
            validate_full_stream=self.validate_full_stream,
            ffmpeg=self.ffmpeg,
            ffprobe=self.ffprobe
        )

        sentinel = object()

        with closing(samples):

            for expected, sample in zip_longest(
                group,
                samples,
                fillvalue=sentinel
            ):

                if expected is sentinel or sample is sentinel:
                    raise RuntimeError(
                        "Incorrect number of emitted windows"
                    )

                row, window = expected

                if sample.window != window:
                    raise RuntimeError("Unexpected emitted window")

                positives = np.sum(
                    (sample.targets == 1)
                    & sample.supervision_mask,
                    axis=0
                ).tolist()

                negatives = np.sum(
                    (sample.targets == 0)
                    & sample.supervision_mask,
                    axis=0
                ).tolist()

                if positives != row["supervised_positives"]:
                    raise RuntimeError(
                        "Supervised positive count mismatch"
                    )

                if negatives != row["supervised_negatives"]:
                    raise RuntimeError(
                        "Supervised negative count mismatch"
                    )

                output = DatasetSample(
                    source_split=record["source_split"],
                    filename=record["filename"],
                    role=self.role,
                    sample=sample
                )

                if output.identity != window_key(row):
                    raise RuntimeError("Window identity mismatch")

                yield output

    def __iter__(self):

        for key in self.video_keys:
            yield from self.iter_video(key)

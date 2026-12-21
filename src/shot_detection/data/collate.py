"""NumPy batch collation for temporal video window samples."""

from dataclasses import dataclass

import numpy as np

from shot_detection.data.dataset import DatasetSample


@dataclass(frozen=True)
class WindowBatch:

    frames: np.ndarray
    targets: np.ndarray
    supervision_mask: np.ndarray
    input_mask: np.ndarray
    core_mask: np.ndarray
    frame_indices: np.ndarray

    identities: tuple
    role: str

    @property
    def batch_size(self):
        return self.frames.shape[0]


def validate_sample(item):

    if not isinstance(item, DatasetSample):
        raise TypeError("Expected DatasetSample")

    sample = item.sample

    frames = sample.frames

    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or any(size <= 0 for size in frames.shape)
    ):
        raise ValueError("Invalid RGB frame shape")

    if frames.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames")

    t = frames.shape[0]

    if sample.targets.shape != (t, 2):
        raise ValueError("Invalid target shape")

    if sample.targets.dtype != np.uint8:
        raise ValueError("Invalid target dtype")

    if np.any(sample.targets > 1):
        raise ValueError("Targets must be binary")

    if sample.supervision_mask.shape != (t, 2):
        raise ValueError("Invalid supervision mask shape")

    if sample.supervision_mask.dtype != np.bool_:
        raise ValueError("Invalid supervision mask dtype")

    for name in ("input_mask", "core_mask"):

        array = getattr(sample, name)

        if array.shape != (t,):
            raise ValueError("Invalid shape: " + name)

        if array.dtype != np.bool_:
            raise ValueError("Invalid dtype: " + name)

    if sample.frame_indices.shape != (t,):
        raise ValueError("Invalid frame index shape")

    if sample.frame_indices.dtype != np.int64:
        raise ValueError("Invalid frame index dtype")

    if np.any(sample.core_mask & ~sample.input_mask):
        raise ValueError("Core includes virtual input positions")

    if np.any(
        sample.supervision_mask
        & ~sample.core_mask[:, None]
    ):
        raise ValueError("Supervision outside the core")

    if not np.array_equal(
        sample.input_mask,
        sample.frame_indices >= 0
    ):
        raise ValueError("Inconsistent input mask")

    if np.any(
        sample.frame_indices[~sample.input_mask] != -1
    ):
        raise ValueError("Invalid virtual frame index")


def collate_samples(items):
    """Build a contiguous batch with RGB layout B,T,C,H,W."""

    items = list(items)

    if not items:
        raise ValueError("Cannot collate an empty batch")

    for item in items:
        validate_sample(item)

    role = items[0].role

    if any(item.role != role for item in items):
        raise ValueError("Mixed dataset roles in batch")

    identities = tuple(
        item.identity for item in items
    )

    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate window identity in batch")

    shape = items[0].sample.frames.shape

    if any(
        item.sample.frames.shape != shape
        for item in items
    ):
        raise ValueError("Inconsistent frame shapes")

    frames = np.ascontiguousarray(
        np.stack(
            [
                item.sample.frames.transpose(0, 3, 1, 2)
                for item in items
            ],
            axis=0
        )
    )

    def stack(name):

        return np.ascontiguousarray(
            np.stack(
                [
                    getattr(item.sample, name)
                    for item in items
                ],
                axis=0
            )
        )

    return WindowBatch(
        frames=frames,
        targets=stack("targets"),
        supervision_mask=stack("supervision_mask"),
        input_mask=stack("input_mask"),
        core_mask=stack("core_mask"),
        frame_indices=stack("frame_indices"),
        identities=identities,
        role=role
    )


def iter_batches(samples, batch_size):
    """Yield fixed-size batches and preserve the final partial batch."""

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer")

    iterator = iter(samples)
    pending = []

    try:

        for sample in iterator:

            pending.append(sample)

            if len(pending) == batch_size:

                yield collate_samples(pending)
                pending = []

        if pending:
            yield collate_samples(pending)

    finally:

        close = getattr(iterator, "close", None)

        if close is not None:
            close()

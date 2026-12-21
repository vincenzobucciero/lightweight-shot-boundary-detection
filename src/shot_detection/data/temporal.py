"""Deterministic temporal windows with context and disjoint cores."""

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from shot_detection.data.targets import TargetSequence


@dataclass(frozen=True)
class WindowSpec:
    window_size: int = 256
    left_context: int = 63
    right_context: int = 62

    def __post_init__(self):
        values = (
            self.window_size,
            self.left_context,
            self.right_context
        )

        if any(type(value) is not int for value in values):
            raise ValueError("Window parameters must be integers")

        if self.left_context < 0 or self.right_context < 0:
            raise ValueError("Context sizes must be nonnegative")

        if self.core_size <= 0:
            raise ValueError("Window must contain a positive core")

    @property
    def core_size(self):
        return (
            self.window_size
            - self.left_context
            - self.right_context
        )


@dataclass(frozen=True)
class TemporalWindow:
    frame_count: int
    spec: WindowSpec
    core_start: int
    core_end: int
    logical_start: int
    logical_end: int
    read_start: int
    read_end: int
    pad_left: int
    pad_right: int

    @property
    def local_core_start(self):
        return self.core_start - self.logical_start

    @property
    def local_core_end(self):
        return self.core_end - self.logical_start

    @property
    def actual_core_size(self):
        return self.core_end - self.core_start

    def frame_indices(self):
        indices = np.arange(
            self.logical_start,
            self.logical_end,
            dtype=np.int64
        )

        invalid = (
            (indices < 0)
            | (indices >= self.frame_count)
        )

        indices[invalid] = -1

        return indices

    def input_mask(self):
        return self.frame_indices() >= 0

    def core_mask(self):
        mask = np.zeros(
            self.spec.window_size,
            dtype=bool
        )

        mask[
            self.local_core_start:self.local_core_end
        ] = True

        return mask


@dataclass(frozen=True)
class WindowedTargets:
    targets: np.ndarray
    supervision_mask: np.ndarray
    input_mask: np.ndarray
    core_mask: np.ndarray
    frame_indices: np.ndarray


def make_window(
    frame_count: int,
    core_start: int,
    spec: WindowSpec = WindowSpec()
) -> TemporalWindow:

    if type(frame_count) is not int or frame_count <= 0:
        raise ValueError("Frame count must be a positive integer")

    if (
        type(core_start) is not int
        or not 0 <= core_start < frame_count
    ):
        raise ValueError("Core start must lie inside the video")

    core_end = min(
        frame_count,
        core_start + spec.core_size
    )

    logical_start = core_start - spec.left_context
    logical_end = logical_start + spec.window_size

    read_start = max(0, logical_start)
    read_end = min(frame_count, logical_end)

    pad_left = read_start - logical_start
    pad_right = logical_end - read_end

    return TemporalWindow(
        frame_count=frame_count,
        spec=spec,
        core_start=core_start,
        core_end=core_end,
        logical_start=logical_start,
        logical_end=logical_end,
        read_start=read_start,
        read_end=read_end,
        pad_left=pad_left,
        pad_right=pad_right
    )


def iter_windows(
    frame_count: int,
    spec: WindowSpec = WindowSpec()
) -> Iterator[TemporalWindow]:

    if type(frame_count) is not int or frame_count <= 0:
        raise ValueError("Frame count must be a positive integer")

    for core_start in range(
        0, frame_count, spec.core_size
    ):
        yield make_window(
            frame_count,
            core_start,
            spec
        )


def extract_window_targets(
    sequence: TargetSequence,
    window: TemporalWindow
) -> WindowedTargets:

    if sequence.targets.shape != (window.frame_count, 2):
        raise ValueError("Target length does not match the video")

    if sequence.mask.shape != sequence.targets.shape:
        raise ValueError("Target and mask shapes do not match")

    size = window.spec.window_size

    targets = np.zeros((size, 2), dtype=np.uint8)
    supervision = np.zeros((size, 2), dtype=bool)

    indices = window.frame_indices()
    input_mask = window.input_mask()
    core_mask = window.core_mask()

    targets[input_mask] = sequence.targets[
        indices[input_mask]
    ]

    supervision[core_mask] = sequence.mask[
        indices[core_mask]
    ]

    return WindowedTargets(
        targets=targets,
        supervision_mask=supervision,
        input_mask=input_mask,
        core_mask=core_mask,
        frame_indices=indices
    )

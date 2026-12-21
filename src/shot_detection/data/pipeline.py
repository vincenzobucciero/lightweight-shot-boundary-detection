"""Unified sequential video preprocessing pipeline."""

from dataclasses import dataclass

import numpy as np

from shot_detection.data.video import (
    probe_video,
    iter_preprocessed_frames
)

from shot_detection.data.targets import generate_targets

from shot_detection.data.temporal import (
    WindowSpec,
    TemporalWindow,
    iter_windows,
    extract_window_targets
)

from shot_detection.data.buffer import iter_buffered_windows


@dataclass(frozen=True)
class VideoWindowSample:
    frames: np.ndarray
    targets: np.ndarray
    supervision_mask: np.ndarray
    input_mask: np.ndarray
    core_mask: np.ndarray
    frame_indices: np.ndarray
    window: TemporalWindow


def iter_video_samples(
    path,
    frame_count,
    intervals,
    supervision="reference_based",
    window_spec=WindowSpec(),
    selected_windows=None,
    target_width=64,
    target_height=36,
    padding_value=0,
    geometry=None,
    validate_full_stream=True,
    statistics=None,
    ffmpeg="ffmpeg",
    ffprobe="ffprobe"
):
    """Yield spatially processed windows and aligned supervision.

    All selected windows must refer to the supplied video.
    Grouping window identities by video is the caller's responsibility.
    """

    sequence = generate_targets(
        frame_count,
        intervals,
        supervision
    )

    n = sequence.targets.shape[0]

    if geometry is None:
        geometry = probe_video(
            path,
            ffprobe=ffprobe
        )

    if selected_windows is None:
        selected_windows = iter_windows(
            n,
            window_spec
        )

    def validated_windows():

        for window in selected_windows:

            if (
                window.frame_count != n
                or window.spec != window_spec
            ):
                raise ValueError(
                    "Selected window does not match the video configuration"
                )

            yield window

    frames = iter_preprocessed_frames(
        path=path,
        geometry=geometry,
        expected_frames=n,
        target_width=target_width,
        target_height=target_height,
        padding_value=padding_value,
        ffmpeg=ffmpeg
    )

    buffered = iter_buffered_windows(
        frames=frames,
        windows=validated_windows(),
        frame_shape=(target_height, target_width, 3),
        padding_value=padding_value,
        validate_full_stream=validate_full_stream,
        statistics=statistics
    )

    try:
        for item in buffered:

            labels = extract_window_targets(
                sequence,
                item.window
            )

            yield VideoWindowSample(
                frames=item.frames,
                targets=labels.targets,
                supervision_mask=labels.supervision_mask,
                input_mask=labels.input_mask,
                core_mask=labels.core_mask,
                frame_indices=labels.frame_indices,
                window=item.window
            )

    finally:
        buffered.close()

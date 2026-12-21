"""Bounded sequential frame buffer for temporal windows."""

from dataclasses import dataclass

import numpy as np

from shot_detection.data.temporal import TemporalWindow


@dataclass
class BufferStatistics:
    decoded_frames: int = 0
    buffered_unique_frames: int = 0
    reused_frame_positions: int = 0
    skipped_frames: int = 0
    drained_frames: int = 0
    emitted_windows: int = 0
    max_buffered_frames: int = 0
    full_stream_validated: bool = False


@dataclass(frozen=True)
class BufferedWindow:
    window: TemporalWindow
    frames: np.ndarray


def iter_buffered_windows(
    frames,
    windows,
    frame_shape=(36, 64, 3),
    padding_value=0,
    validate_full_stream=True,
    statistics=None
):
    """Emit ordered windows using a bounded sequential frame cache.

    The input iterator starts at global frame zero.

    With full validation enabled, the remaining frames are
    consumed and the source iterator is exhausted, even when
    selected windows do not reach the end of the video.
    """

    if (
        len(frame_shape) != 3
        or frame_shape[2] != 3
        or any(type(v) is not int or v <= 0 for v in frame_shape)
    ):
        raise ValueError("Invalid RGB frame shape")

    if type(padding_value) is not int or not 0 <= padding_value <= 255:
        raise ValueError("Invalid padding value")

    if statistics is None:
        statistics = BufferStatistics()

    if statistics != BufferStatistics():
        raise ValueError("A fresh statistics object is required")

    source = iter(frames)

    cache = {}

    expected_count = None
    expected_spec = None
    previous_core_end = -1
    previous_read_end = -1

    def consume_frame():

        try:
            frame = next(source)

        except StopIteration:
            raise RuntimeError(
                "Frame stream ended before the expected position"
            )

        if not isinstance(frame, np.ndarray):
            raise TypeError("Expected NumPy frame")

        if frame.shape != frame_shape:
            raise ValueError("Unexpected preprocessed frame shape")

        if frame.dtype != np.uint8:
            raise TypeError("Expected uint8 RGB frame")

        index = statistics.decoded_frames

        statistics.decoded_frames += 1

        return index, frame

    try:
        for window in windows:

            if expected_count is None:
                expected_count = window.frame_count
                expected_spec = window.spec

            if (
                window.frame_count != expected_count
                or window.spec != expected_spec
            ):
                raise ValueError(
                    "Windows must belong to one consistent video"
                )

            if window.core_start < previous_core_end:
                raise ValueError(
                    "Windows must have ordered, disjoint cores"
                )

            if window.read_end < previous_read_end:
                raise ValueError(
                    "Window read ranges must be ordered"
                )

            previous_core_end = window.core_end
            previous_read_end = window.read_end

            # Remove frames no longer required.
            for index in list(cache):
                if index < window.read_start:
                    del cache[index]

            # Count frames inherited from previous windows.
            statistics.reused_frame_positions += len(cache)

            # Consume frames before the required interval.
            while statistics.decoded_frames < window.read_start:

                consume_frame()

                statistics.skipped_frames += 1

            # Fill the required interval.
            while statistics.decoded_frames < window.read_end:

                index, frame = consume_frame()

                # Preserve the frame even if the source iterator
                # reuses its underlying NumPy array.
                cache[index] = frame.copy()

                statistics.buffered_unique_frames += 1

                statistics.max_buffered_frames = max(
                    statistics.max_buffered_frames,
                    len(cache)
                )

            if len(cache) > window.spec.window_size:
                raise RuntimeError("Frame buffer exceeded window size")

            expected_read_count = (
                window.read_end - window.read_start
            )

            if len(cache) != expected_read_count:
                raise RuntimeError("Incomplete frame buffer")

            output = np.full(
                (window.spec.window_size, *frame_shape),
                padding_value,
                dtype=np.uint8
            )

            for index in range(
                window.read_start,
                window.read_end
            ):
                local_index = index - window.logical_start

                output[local_index] = cache[index]

            statistics.emitted_windows += 1

            yield BufferedWindow(
                window=window,
                frames=output
            )

        # No requested windows: no video decoding is necessary.
        if expected_count is None:
            return

        if validate_full_stream:

            while statistics.decoded_frames < expected_count:

                consume_frame()

                statistics.drained_frames += 1

            try:
                next(source)

            except StopIteration:
                statistics.full_stream_validated = True

            else:
                raise RuntimeError(
                    "Source produced more frames than expected"
                )

    finally:
        close = getattr(source, "close", None)

        if callable(close):
            close()

"""Frame-level targets and supervision masks for shot boundary detection."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Tuple

import numpy as np


HARD_CUT = 0
GRADUAL_TRANSITION = 1

CHANNEL_NAMES = ("hard_cut", "gradual_transition")


@dataclass(frozen=True)
class TargetSequence:
    targets: np.ndarray
    mask: np.ndarray
    valid_intervals: Tuple[Tuple[int, int], ...]
    invalid_intervals: Tuple[Tuple[int, int], ...]
    ambiguous_frames: np.ndarray


def integer_value(value, name):
    """Accept integer values and exactly integral real values."""

    if isinstance(value, bool):
        raise ValueError("{} must be an integer".format(name))

    if isinstance(value, Integral):
        return int(value)

    if (
        isinstance(value, Real)
        and isfinite(value)
        and int(value) == value
    ):
        return int(value)

    raise ValueError(
        "{} must be a finite integral number".format(name)
    )


def parse_interval(interval):
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError("An interval must contain exactly two endpoints")

    return (
        integer_value(interval[0], "begin"),
        integer_value(interval[1], "end")
    )


def valid_geometry(begin, end, frame_count):
    return 0 <= begin < end < frame_count


def generate_targets(
    frame_count,
    intervals,
    supervision="reference_based"
):
    """Build two-channel targets and separate supervision masks.

    Reference-based supervision treats unmarked positions as
    reference negatives, subject to ambiguity masks.

    Positive-only supervision does not infer negative labels
    from missing annotations.
    """

    n = integer_value(frame_count, "frame_count")

    if n <= 0:
        raise ValueError("frame_count must be positive")

    if supervision not in (
        "reference_based",
        "positive_only"
    ):
        raise ValueError(
            "Unsupported supervision mode: {}".format(supervision)
        )

    targets = np.zeros((n, 2), dtype=np.uint8)
    ambiguous = np.zeros(n, dtype=bool)

    valid = []
    invalid = []

    previous_end = -1

    for interval in intervals:

        begin, end = parse_interval(interval)

        if valid_geometry(begin, end, n):

            if begin < previous_end:
                raise ValueError(
                    "Valid intervals overlap or are not ordered"
                )

            previous_end = end

            valid.append((begin, end))

            duration = end - begin

            if duration == 1:
                targets[end, HARD_CUT] = 1
            else:
                targets[
                    begin + 1:end + 1,
                    GRADUAL_TRANSITION
                ] = 1

        else:
            invalid.append((begin, end))

            # Conservative ambiguity region, inclusive:
            # min(begin, end) through max(begin, end) + 1.
            start = max(0, min(begin, end))
            stop = min(n, max(begin, end) + 2)

            if start < stop:
                ambiguous[start:stop] = True

    if supervision == "reference_based":
        mask = np.ones((n, 2), dtype=bool)
    else:
        mask = targets.astype(bool)

    # Ambiguity masks override even valid positive targets.
    mask[ambiguous, :] = False

    # No predecessor exists for the first frame.
    mask[0, :] = False

    return TargetSequence(
        targets=targets,
        mask=mask,
        valid_intervals=tuple(valid),
        invalid_intervals=tuple(invalid),
        ambiguous_frames=ambiguous
    )

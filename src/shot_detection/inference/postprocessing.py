"""Decode independent frame probabilities into closed transition intervals."""

from bisect import bisect_left
import math

import numpy as np


HARD = "hard_cut"
GRADUAL = "gradual_transition"


def validate_probabilities(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
        raise ValueError("Expected nonempty [frames, 2] probabilities")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and in [0,1]")
    return p


def check_threshold(threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")


def consecutive_runs(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def hard_events(scores, threshold):
    check_threshold(threshold)
    active = scores >= threshold
    active[0] = False
    result = []
    for start, end in consecutive_runs(active):
        peak = start + int(np.argmax(scores[start:end + 1]))
        result.append({"begin": peak - 1, "end": peak, "type": HARD,
                       "confidence": float(scores[peak])})
    return result


def gradual_runs(scores, threshold, max_gap=0):
    check_threshold(threshold)
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("Invalid merge gap")
    active = scores >= threshold
    active[0] = False
    merged = []
    for start, end in consecutive_runs(active):
        if merged and start - merged[-1][1] - 1 <= max_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def gradual_events(runs, hard_peaks, prefix):
    """Split merged arrival runs at hard peaks, then enforce length >= 2."""
    result = []

    def emit(start, end):
        if end - start + 1 >= 2:
            result.append({
                "begin": start - 1, "end": end, "type": GRADUAL,
                "confidence": float((prefix[end + 1] - prefix[start])
                                    / (end - start + 1)),
            })

    for start, end in runs:
        left = start
        i = bisect_left(hard_peaks, start)
        while i < len(hard_peaks) and hard_peaks[i] <= end:
            peak = hard_peaks[i]
            emit(left, peak - 1)
            left = peak + 1
            i += 1
        emit(left, end)
    return result


def decode_events(probabilities, hard_threshold=0.5, gradual_threshold=0.5,
                  max_gap=0):
    p = validate_probabilities(probabilities)
    hard = hard_events(p[:, 0], hard_threshold)
    runs = gradual_runs(p[:, 1], gradual_threshold, max_gap)
    prefix = np.r_[0.0, np.cumsum(p[:, 1], dtype=np.float64)]
    gradual = gradual_events(runs, [e["end"] for e in hard], prefix)
    return sorted(hard + gradual, key=lambda e: (e["begin"], e["end"]))

"""Map baseline outputs to the Phase 12 closed-interval event convention."""
import numpy as np

from shot_detection.evaluation.event_metrics import HARD, GRADUAL


def cuts_to_events(cuts, frame_count):
    indices = sorted(int(i) for i in cuts)
    if len(set(indices)) != len(indices) or any(not 0 < i < frame_count for i in indices):
        raise ValueError("Invalid cut indices")
    return [{"begin": i - 1, "end": i, "type": HARD} for i in indices]


def scenes_to_events(scenes, frame_count):
    """TransNetV2 upstream inclusive scenes; event is the intervening interval."""
    array = np.asarray(scenes)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) == 0:
        raise ValueError("Expected nonempty [scenes, 2] inclusive intervals")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError("Expected integer scene endpoints")
    intervals = [(int(a), int(b)) for a, b in array]
    if any(not 0 <= a <= b < frame_count for a, b in intervals):
        raise ValueError("Invalid scene endpoints")
    events = []
    for previous, following in zip(intervals, intervals[1:]):
        begin, end = previous[1], following[0]
        if begin >= end:
            raise ValueError("Invalid consecutive scenes")
        events.append({"begin": begin, "end": end,
                       "type": HARD if end - begin == 1 else GRADUAL})
    return events

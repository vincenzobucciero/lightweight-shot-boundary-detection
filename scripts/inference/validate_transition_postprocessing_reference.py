"""Synthetic reference validation for transition event decoding."""

import json
from pathlib import Path

import numpy as np


def consecutive_runs(active):

    indices = np.flatnonzero(active)

    if not len(indices):
        return []

    runs = []

    start = int(indices[0])
    previous = start

    for raw_index in indices[1:]:

        index = int(raw_index)

        if index != previous + 1:

            runs.append((start, previous))
            start = index

        previous = index

    runs.append((start, previous))

    return runs


def merge_runs(runs, max_gap):

    merged = []

    for start, end in runs:

        if merged:

            previous_start, previous_end = merged[-1]

            gap = start - previous_end - 1

            if gap <= max_gap:

                merged[-1] = (
                    previous_start,
                    end
                )

                continue

        merged.append((start, end))

    return merged


def decode_reference(probabilities, config):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 2
        or probabilities.shape[0] == 0
    ):
        raise ValueError("Invalid probability shape")

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite probabilities")

    if np.any(
        (probabilities < 0.0)
        | (probabilities > 1.0)
    ):
        raise ValueError("Probabilities outside [0,1]")

    n = len(probabilities)

    hard = config["hard_cut"]

    gradual = config["gradual_transition"]

    hard_active = (
        probabilities[:, 0] >= hard["threshold"]
    )

    gradual_active = (
        probabilities[:, 1] >= gradual["threshold"]
    )

    hard_active[0] = False
    gradual_active[0] = False

    events = []
    hard_peaks = []

    for start, end in consecutive_runs(hard_active):

        peak = start + int(
            np.argmax(
                probabilities[start:end + 1, 0]
            )
        )

        hard_peaks.append(peak)

        events.append({
            "begin": peak - 1,
            "end": peak,
            "type": "hard_cut",
            "confidence": float(probabilities[peak, 0])
        })

    merged_gradual = np.zeros(
        n,
        dtype=bool
    )

    for start, end in merge_runs(
        consecutive_runs(gradual_active),
        gradual["maximum_merge_gap"]
    ):

        merged_gradual[start:end + 1] = True

    for peak in hard_peaks:
        merged_gradual[peak] = False

    for start, end in consecutive_runs(merged_gradual):

        length = end - start + 1

        if length < gradual["minimum_arrival_frames"]:
            continue

        events.append({
            "begin": start - 1,
            "end": end,
            "type": "gradual_transition",
            "confidence": float(
                np.mean(
                    probabilities[start:end + 1, 1]
                )
            )
        })

    events.sort(
        key=lambda event: (
            event["begin"],
            event["end"]
        )
    )

    for event in events:

        begin = event["begin"]
        end = event["end"]

        assert 0 <= begin < end < n

        if event["type"] == "hard_cut":
            assert end - begin == 1

        else:
            assert end - begin >= 2

    for previous, current in zip(
        events,
        events[1:]
    ):

        assert previous["end"] <= current["begin"]

    return events


def event_coordinates(events):

    return [
        (
            event["type"],
            event["begin"],
            event["end"]
        )
        for event in events
    ]


def main():

    config = json.loads(
        Path(
            "configs/model/transition_postprocessing_v1.json"
        ).read_text()
    )

    def fresh(n=12):

        return np.zeros(
            (n, 2),
            dtype=np.float64
        )

    print("========== EVENT DECODING REFERENCE ==========")

    # 1. Hard-cut arrival mapping.

    p = fresh()

    p[5, 0] = 0.9

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("hard_cut", 4, 5)
    ]

    print("PASS: hard-cut arrival-frame mapping.")


    # 2. Peak selection and deterministic ties.

    p = fresh()

    p[3:6, 0] = [0.7, 0.9, 0.9]

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("hard_cut", 3, 4)
    ]

    print("PASS: hard-run peak selection and earliest tie.")


    # 3. Gradual interval mapping.

    p = fresh()

    p[4:7, 1] = 0.8

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("gradual_transition", 3, 6)
    ]

    print("PASS: gradual arrival-frame mapping.")


    # 4. Singleton gradual prediction.

    p = fresh()

    p[4, 1] = 0.9

    assert decode_reference(p, config) == []

    print("PASS: insufficient gradual duration rejected.")


    # 5. Ignore the first frame; allow the last frame.

    p = fresh()

    p[0, :] = 1.0
    p[-1, 0] = 0.9

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("hard_cut", 10, 11)
    ]

    print("PASS: temporal boundary positions handled.")


    # 6. Hard/gradual overlap: split gradual interval.

    p = fresh()

    p[2:8, 1] = 0.8
    p[4, 0] = 0.9

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("gradual_transition", 1, 3),
        ("hard_cut", 3, 4),
        ("gradual_transition", 4, 7)
    ]

    print("PASS: deterministic hard/gradual conflict resolution.")


    # 7. Optional gradual gap merging.

    p = fresh()

    p[2:4, 1] = 0.8
    p[5:7, 1] = 0.8

    assert event_coordinates(
        decode_reference(p, config)
    ) == [
        ("gradual_transition", 1, 3),
        ("gradual_transition", 4, 6)
    ]

    merged_config = json.loads(
        json.dumps(config)
    )

    merged_config[
        "gradual_transition"
    ]["maximum_merge_gap"] = 1

    assert event_coordinates(
        decode_reference(p, merged_config)
    ) == [
        ("gradual_transition", 1, 6)
    ]

    print("PASS: configurable gap merging.")


    # 8. Short and transition-free videos.

    assert decode_reference(
        fresh(1),
        config
    ) == []

    assert decode_reference(
        fresh(),
        config
    ) == []

    print("PASS: short and transition-free videos.")


    # 9. Invalid probabilities.

    p = fresh()
    p[3, 0] = np.nan

    try:

        decode_reference(p, config)

    except ValueError:
        pass

    else:
        raise AssertionError("NaN should be rejected")

    print("PASS: nonfinite probabilities rejected.")


    print("\n========== FINAL SUMMARY ==========")
    print("Reference checks passed: 9")
    print("PASS: decoded intervals have valid geometry.")
    print("PASS: interior event overlap prevented.")
    print("PASS: transition postprocessing design validated.")


if __name__ == "__main__":
    main()

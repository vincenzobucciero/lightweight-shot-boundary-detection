#!/usr/bin/env python3
"""Analyze valid transition types, durations and nominal frame coverage."""

import argparse
import hashlib
import json
import math

from collections import Counter
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def integer(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value == int(value)
    )


def duration_statistics(values):

    if not values:
        return None

    ordered = sorted(values)

    def percentile(p):
        index = max(0, math.ceil(p * len(ordered)) - 1)
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "mean": sum(ordered) / len(ordered),
        "p25": percentile(0.25),
        "p50": percentile(0.50),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1]
    }


def save_verified(path, payload):

    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("Existing output differs: " + str(path))
    else:
        with path.open("xb") as handle:
            handle.write(payload)

    print("SAVED:", path)
    print("SHA256:", sha256(payload))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)

    args = parser.parse_args()
    root = args.dataset_root

    raw = (root / "manifests/dataset_manifest.jsonl").read_bytes()

    if sha256(raw) != args.manifest_sha256:
        raise RuntimeError("Dataset manifest checksum mismatch")

    manifest = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    provenance = json.loads(
        (root / "manifests/dataset_manifest_provenance.json").read_text()
    )

    audit_raw = (
        root / "audit/annotation_interval_summary.json"
    ).read_bytes()

    assert sha256(audit_raw) == (
        "2e8a742a5192aa946f9c4c7eef90d3f8619"
        "c0afc82f9582f1ad88fec5e91c075"
    )

    previous_audit = json.loads(audit_raw)

    summaries = {}
    profiles = []

    for split in ("train", "only_gradual", "test"):

        raw_labels = (
            root / "annotations" / (split + ".json")
        ).read_bytes()

        assert sha256(raw_labels) == \
            provenance["annotation_sha256"][split]

        labels = json.loads(raw_labels)

        rows = {
            row["filename"]: row
            for row in manifest
            if row["split"] == split
        }

        assert set(labels) == set(rows)

        categories = Counter()
        event_counts = Counter()
        coverage = Counter()

        gradual_spans = []
        events_per_video = []

        for name, info in sorted(labels.items()):

            row = rows[name]
            n = int(info["frame_num"])

            if not row["available"]:

                categories["unavailable"] += 1

                profiles.append({
                    "split": split,
                    "filename": name,
                    "available": False,
                    "category": "unavailable"
                })

                continue

            assert row["decoded_frames"] == n

            hard = 0
            gradual = 0
            invalid = 0
            gradual_frames = 0

            valid_intervals = []

            for interval in info["transitions"]:

                if (
                    not isinstance(interval, list)
                    or len(interval) != 2
                    or not all(integer(v) for v in interval)
                ):
                    invalid += 1
                    continue

                begin, end = map(int, interval)

                if not (0 <= begin < end < n):
                    invalid += 1
                    continue

                valid_intervals.append((begin, end))

                span = end - begin

                if span == 1:
                    hard += 1
                else:
                    gradual += 1
                    gradual_frames += span
                    gradual_spans.append(span)

            ordered = sorted(valid_intervals)

            for previous, current in zip(ordered, ordered[1:]):
                assert current[0] >= previous[1], \
                    "Overlapping valid intervals"

            if hard and gradual:
                category = "both"

            elif hard:
                category = "hard_only"

            elif gradual:
                category = "gradual_only"

            else:
                category = "no_valid_annotations"

            categories[category] += 1

            event_counts["hard"] += hard
            event_counts["gradual"] += gradual
            event_counts["invalid"] += invalid

            events_per_video.append(hard + gradual)

            # Illustrative temporal coverage:
            # hard: right endpoint
            # gradual: positions begin+1 through end.
            # Not a frozen training target policy.

            marked = hard + gradual_frames

            assert marked <= n

            coverage["decoded_frames"] += n
            coverage["hard_marked_frames"] += hard
            coverage["gradual_marked_frames"] += gradual_frames
            coverage["unmarked_frames"] += n - marked

            profiles.append({
                "split": split,
                "filename": name,
                "available": True,
                "category": category,
                "decoded_frames": n,
                "raw_intervals": len(info["transitions"]),
                "valid_hard_cuts": hard,
                "valid_gradual_transitions": gradual,
                "invalid_intervals": invalid,
                "nominal_hard_marked_frames": hard,
                "nominal_gradual_marked_frames": gradual_frames
            })

        expected = previous_audit[split]["counts"]

        assert event_counts["hard"] == expected["valid_hard_cuts"]
        assert event_counts["gradual"] == expected["valid_gradual_transitions"]
        assert event_counts["invalid"] == expected["invalid_geometry"]

        total_frames = coverage["decoded_frames"]

        coverage_percent = {
            key: 100.0 * coverage[key] / total_frames
            for key in (
                "hard_marked_frames",
                "gradual_marked_frames",
                "unmarked_frames"
            )
        }

        summary = {
            "video_categories": dict(categories),
            "event_counts": dict(event_counts),
            "gradual_duration_end_minus_begin_frames":
                duration_statistics(gradual_spans),
            "valid_events_per_available_video":
                duration_statistics(events_per_video),
            "nominal_frame_coverage": dict(coverage),
            "nominal_frame_coverage_percent": coverage_percent
        }

        summaries[split] = summary

        print("\n========== {} ==========".format(split))
        print(json.dumps(summary, indent=2, sort_keys=True))

    assert len(profiles) == 5917

    profile_data = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in profiles
    ).encode()

    summary_data = (
        json.dumps(summaries, indent=2, sort_keys=True) + "\n"
    ).encode()

    print("\n========== OUTPUT FILES ==========")

    save_verified(
        root / "audit/video_transition_profile.jsonl",
        profile_data
    )

    save_verified(
        root / "audit/transition_distribution_summary.json",
        summary_data
    )

    print("PASS: transition distribution analysis completed.")


if __name__ == "__main__":
    main()

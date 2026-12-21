#!/usr/bin/env python3
"""Audit original ClipShots transition intervals without modifying labels."""

import argparse
import hashlib
import json
import math

from collections import Counter
from pathlib import Path


def is_integer(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value == int(value)
    )


def save_verified(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("Existing report differs: " + str(path))
    else:
        with path.open("xb") as handle:
            handle.write(payload)

    print("SAVED:", path)
    print("SHA256:", hashlib.sha256(payload).hexdigest())


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)

    args = parser.parse_args()
    root = args.dataset_root

    raw = (root / "manifests/dataset_manifest.jsonl").read_bytes()

    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256:
        raise RuntimeError("Manifest checksum mismatch")

    manifest = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    provenance = json.loads(
        (root / "manifests/dataset_manifest_provenance.json").read_text()
    )

    anomalies = []
    summaries = {}

    for split in ("train", "only_gradual", "test"):

        raw_labels = (
            root / "annotations" / (split + ".json")
        ).read_bytes()

        digest = hashlib.sha256(raw_labels).hexdigest()

        if digest != provenance["annotation_sha256"][split]:
            raise RuntimeError("Annotation checksum mismatch")

        labels = json.loads(raw_labels)

        rows = {
            row["filename"]: row
            for row in manifest
            if row["split"] == split
        }

        if set(labels) != set(rows):
            raise RuntimeError("Annotation coverage mismatch")

        counts = Counter()
        reasons = Counter()

        for name, info in sorted(labels.items()):

            counts["videos"] += 1

            n = int(info["frame_num"])
            available = rows[name]["available"]

            if available and rows[name]["decoded_frames"] != n:
                raise RuntimeError("Frame-count mismatch")

            seen = set()
            valid_intervals = []
            video_has_invalid = False
            video_has_duplicate = False

            for index, interval in enumerate(info["transitions"]):

                counts["total_intervals"] += 1

                issues = []
                begin = None
                end = None

                if not available:
                    issues.append("UNAVAILABLE_VIDEO")

                if (
                    not isinstance(interval, list)
                    or len(interval) != 2
                    or not all(is_integer(v) for v in interval)
                ):
                    issues.append("MALFORMED_INTERVAL")

                else:
                    begin, end = map(int, interval)

                    if end <= begin:
                        issues.append("NONPOSITIVE_LENGTH")

                    if not (0 <= begin < n and 0 <= end < n):
                        issues.append("OUT_OF_BOUNDS")

                geometry_valid = not issues

                if geometry_valid:

                    counts["valid_geometry"] += 1

                    if end - begin == 1:
                        counts["valid_hard_cuts"] += 1
                    else:
                        counts["valid_gradual_transitions"] += 1

                    pair = (begin, end)

                    if pair in seen:
                        counts["duplicate_intervals"] += 1
                        video_has_duplicate = True
                        issues.append("DUPLICATE_INTERVAL")
                    else:
                        seen.add(pair)
                        valid_intervals.append(pair)

                else:
                    counts["invalid_geometry"] += 1
                    video_has_invalid = True

                if issues:

                    reasons.update(issues)

                    anomalies.append({
                        "split": split,
                        "filename": name,
                        "interval_index": index,
                        "raw_interval": interval,
                        "frame_count": n,
                        "geometry_valid": geometry_valid,
                        "issues": issues
                    })

            if video_has_invalid:
                counts["videos_with_invalid_intervals"] += 1

            if video_has_duplicate:
                counts["videos_with_duplicate_intervals"] += 1

            if not valid_intervals:
                counts["videos_without_valid_intervals"] += 1

            if valid_intervals != sorted(valid_intervals):
                counts["videos_with_unsorted_intervals"] += 1

            # Analyze unique valid intervals.
            # Strict overlap and touching endpoints are distinct cases.

            active = []
            has_overlap = False
            has_touch = False

            for begin, end in sorted(valid_intervals):

                active = [
                    pair for pair in active
                    if pair[1] >= begin
                ]

                for prev_begin, prev_end in active:

                    if prev_end == begin:
                        counts["touching_interval_pairs"] += 1
                        has_touch = True

                    elif min(prev_end, end) > max(prev_begin, begin):
                        counts["overlapping_interval_pairs"] += 1
                        has_overlap = True

                active.append((begin, end))

            if has_overlap:
                counts["videos_with_overlapping_intervals"] += 1

            if has_touch:
                counts["videos_with_touching_intervals"] += 1

        assert (
            counts["valid_geometry"] + counts["invalid_geometry"]
            == counts["total_intervals"]
        )

        summaries[split] = {
            "counts": dict(counts),
            "anomaly_reasons": dict(reasons)
        }

        print("\n========== {} ==========".format(split))

        fields = [
            "videos",
            "total_intervals",
            "valid_geometry",
            "invalid_geometry",
            "valid_hard_cuts",
            "valid_gradual_transitions",
            "duplicate_intervals",
            "videos_with_invalid_intervals",
            "videos_with_duplicate_intervals",
            "videos_without_valid_intervals",
            "videos_with_unsorted_intervals",
            "overlapping_interval_pairs",
            "videos_with_overlapping_intervals",
            "touching_interval_pairs",
            "videos_with_touching_intervals"
        ]

        for field in fields:
            print(field, counts[field])

        print("\nAnomaly reasons:")

        for reason, count in sorted(reasons.items()):
            print(reason, count)

    anomalies.sort(
        key=lambda row: (
            row["split"],
            row["filename"],
            row["interval_index"]
        )
    )

    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in anomalies
    ).encode()

    save_verified(
        root / "audit/annotation_interval_anomalies.jsonl",
        payload
    )

    save_verified(
        root / "audit/annotation_interval_summary.json",
        (json.dumps(summaries, indent=2, sort_keys=True) + "\n").encode()
    )

    print("\nTotal flagged annotation entries:", len(anomalies))
    print("PASS: interval anomaly analysis completed.")


if __name__ == "__main__":
    main()

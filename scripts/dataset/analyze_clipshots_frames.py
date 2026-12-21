#!/usr/bin/env python3
"""Compare annotation, container and decoded frame counts."""

import argparse
import hashlib
import json
import math

from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)

    args = parser.parse_args()
    root = args.dataset_root

    raw = (root / "manifests/dataset_manifest.jsonl").read_bytes()

    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256:
        raise RuntimeError("Manifest checksum mismatch")

    records = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    provenance = json.loads(
        (root / "manifests/dataset_manifest_provenance.json").read_text()
    )

    reports = []

    for split in ("train", "only_gradual", "test"):

        raw_labels = (
            root / "annotations" / (split + ".json")
        ).read_bytes()

        digest = hashlib.sha256(raw_labels).hexdigest()

        if digest != provenance["annotation_sha256"][split]:
            raise RuntimeError("Annotation checksum mismatch")

        labels = json.loads(raw_labels)

        rows = [
            row for row in records
            if row["split"] == split
        ]

        if set(labels) != {row["filename"] for row in rows}:
            raise RuntimeError("Annotation coverage mismatch")

        statuses = Counter()
        metadata_statuses = Counter()
        differences = Counter()

        annotation_total = 0
        decoded_total = 0

        print("\n========== {} ==========".format(split))

        for row in rows:

            name = row["filename"]
            declared = labels[name]["frame_num"]
            decoded = row["decoded_frames"]

            valid = (
                type(declared) in (int, float)
                and math.isfinite(declared)
                and declared >= 0
                and declared == int(declared)
            )

            result = {
                "split": split,
                "filename": name,
                "annotation_frame_num": declared,
                "decoded_frames": decoded,
                "difference": None,
                "container_declared_frames": None,
                "container_status": "NOT_APPLICABLE"
            }

            if not valid:
                result["status"] = "INVALID_ANNOTATION_COUNT"

            else:
                declared = int(declared)
                annotation_total += declared

                if not row["available"]:
                    result["status"] = "UNAVAILABLE"

                    print(
                        "Unavailable video:",
                        name,
                        "| Annotated frames:",
                        declared
                    )

                else:
                    if type(decoded) is not int or decoded <= 0:
                        raise RuntimeError(
                            "Unexpected decoded frame count: " + name
                        )

                    decoded_total += decoded
                    difference = decoded - declared

                    result["difference"] = difference

                    differences[difference] += 1

                    if difference == 0:
                        result["status"] = "MATCH"
                    else:
                        result["status"] = "MISMATCH"

                    container_count = row["metadata"].get(
                        "declared_frame_count"
                    )

                    try:
                        container_count = int(container_count)

                        if container_count <= 0:
                            raise ValueError("Invalid container count")

                    except (TypeError, ValueError):
                        result["container_status"] = \
                            "CONTAINER_COUNT_UNAVAILABLE"

                    else:
                        result["container_declared_frames"] = \
                            container_count

                        if container_count == decoded:
                            result["container_status"] = "MATCH"
                        else:
                            result["container_status"] = "MISMATCH"

            statuses[result["status"]] += 1

            metadata_statuses[
                result["container_status"]
            ] += 1

            reports.append(result)

        print("Annotation records:", len(rows))
        print("Annotation frames:", annotation_total)
        print("Decoded frames:", decoded_total)

        print("\nAnnotation vs decoded:")
        for status, count in sorted(statuses.items()):
            print(status, count)

        print("\nContainer vs decoded:")
        for status, count in sorted(metadata_statuses.items()):
            print(status, count)

        print("\nFrame-count differences (decoded - annotated):")
        for difference, count in differences.most_common(20):
            print(difference, count)

    if len(reports) != len(records):
        raise RuntimeError("Incomplete frame-count analysis")

    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in sorted(
            reports,
            key=lambda row: (row["split"], row["filename"])
        )
    ).encode()

    output = root / "audit/frame_count_analysis.jsonl"

    if output.exists():
        if output.read_bytes() != payload:
            raise RuntimeError("Existing report differs")
    else:
        with output.open("xb") as handle:
            handle.write(payload)

    print("\n========== FINAL SUMMARY ==========")

    for status, count in sorted(
        Counter(row["status"] for row in reports).items()
    ):
        print(status, count)

    print("Output:", output)
    print("SHA256:", hashlib.sha256(payload).hexdigest())

    print("PASS: frame-count analysis completed.")


if __name__ == "__main__":
    main()

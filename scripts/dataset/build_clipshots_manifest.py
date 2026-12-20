#!/usr/bin/env python3
"""Build a consolidated manifest for the verified ClipShots release."""

import argparse
import hashlib
import json
import os
import tempfile

from collections import Counter
from pathlib import Path


INPUTS = {
    "mapping": (
        "audit/annotation_archive_mapping_36088.jsonl",
        "6c89ffd500b6fe2d7ded523f20b59c98e4e1c5a1d0d424c84f78847a6ed415b0"
    ),
    "sources": (
        "audit/annotation_sources_36088.json",
        "e0fdbb09d33c4d6808f17c846278b2dc565817028e66b447608e68d5f1ffe6e7"
    ),
    "extracted": (
        "manifests/extracted_videos.jsonl",
        "7a8e6fe1e4e20f93b5ab7cf72c5fc45b737da320031cd121ad7745a9838acfe8"
    ),
    "metadata": (
        "audit/video_metadata_36265.jsonl",
        "27b2c61cfa7711318b273c2ee12db988a4a95c54bb74172bf9f7f56f509653a6"
    ),
    "decoded": (
        "audit/video_decode_36271.jsonl",
        "7fc1373b8ae3fbde9a60e0c7d0e261922e7d3563e4994d08558045f6bfe96de3"
    )
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_checked(root, name):
    relative, expected = INPUTS[name]

    data = (root / relative).read_bytes()

    if sha256(data) != expected:
        raise RuntimeError("Checksum mismatch: " + relative)

    print("PASS:", relative)

    return data


def index_jsonl(raw):
    records = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    index = {
        row["relative_path"]: row
        for row in records
    }

    if len(index) != len(records):
        raise RuntimeError("Duplicate manifest paths")

    return index


def save_verified(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("Existing manifest differs: " + str(path))
    else:
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(path.parent),
                prefix=".manifest.partial-",
                delete=False
            ) as temp:

                temp_path = Path(temp.name)
                temp.write(payload)
                temp.flush()
                os.fsync(temp.fileno())

            os.link(str(temp_path), str(path))

        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    print("SAVED:", path)
    print("SHA256:", sha256(payload))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)

    args = parser.parse_args()
    root = args.dataset_root

    mapping = index_jsonl(read_checked(root, "mapping"))
    extracted = index_jsonl(read_checked(root, "extracted"))
    metadata = index_jsonl(read_checked(root, "metadata"))
    decoded = index_jsonl(read_checked(root, "decoded"))

    sources = json.loads(read_checked(root, "sources"))

    if len(mapping) != 5917:
        raise RuntimeError("Unexpected mapping size")

    eligible = {
        key for key, row in mapping.items()
        if row["extraction_eligible"]
    }

    if len(eligible) != 5916:
        raise RuntimeError("Unexpected eligible video count")

    if not (
        set(extracted)
        == set(metadata)
        == set(decoded)
        == eligible
    ):
        raise RuntimeError("Manifest coverage mismatch")

    # Verify original annotations and exact video names.
    annotation_hashes = {}

    for split in ("train", "only_gradual", "test"):
        path = root / "annotations" / (split + ".json")
        raw = path.read_bytes()

        digest = sha256(raw)

        if digest != sources[split]["sha256"]:
            raise RuntimeError("Annotation checksum mismatch")

        labels = json.loads(raw)

        names = {
            row["filename"]
            for row in mapping.values()
            if row["split"] == split
        }

        if set(labels) != names:
            raise RuntimeError("Annotation coverage mismatch")

        annotation_hashes[split] = digest

    print("PASS: preserved annotations and manifest coverage")

    consolidated = []
    statuses = Counter()
    split_counts = Counter()
    split_frames = Counter()

    for relative, row in sorted(mapping.items()):
        entry = {
            "schema_version": 1,
            "split": row["split"],
            "filename": row["filename"],
            "relative_path": relative,
            "archive_path": row["archive_path"],
            "size_bytes": row["size_bytes"],
            "annotation_available": True
        }

        if not row["extraction_eligible"]:
            if row["size_bytes"] != 0:
                raise RuntimeError("Unexpected excluded video")

            entry.update({
                "available": False,
                "status": "UNAVAILABLE_ZERO_BYTE",
                "sha256": None,
                "decoded_frames": None,
                "metadata": None
            })

        else:
            ext = extracted[relative]
            meta = metadata[relative]
            dec = decoded[relative]

            for other in (ext, meta, dec):
                for key in ("split", "filename", "size_bytes"):
                    if other[key] != row[key]:
                        raise RuntimeError("Video identity mismatch")

            if not (
                ext["sha256"]
                == meta["source_sha256"]
                == dec["source_sha256"]
            ):
                raise RuntimeError("Video SHA256 mismatch")

            if meta["status"] != "METADATA_OK":
                raise RuntimeError("Unexpected metadata status")

            if dec["status"] != "DECODE_OK":
                raise RuntimeError("Unexpected decoding status")

            frames = dec["decoded_frames"]

            if type(frames) is not int or frames <= 0:
                raise RuntimeError("Invalid decoded frame count")

            stream = meta["stream"]
            container = meta["format"]

            entry.update({
                "available": True,
                "status": "DECODE_VERIFIED",
                "sha256": ext["sha256"],
                "decoded_frames": frames,
                "metadata": {
                    "stream_index": stream["index"],
                    "codec": stream.get("codec_name"),
                    "width": stream.get("width"),
                    "height": stream.get("height"),
                    "pixel_format": stream.get("pix_fmt"),
                    "avg_frame_rate": stream.get("avg_frame_rate"),
                    "r_frame_rate": stream.get("r_frame_rate"),
                    "time_base": stream.get("time_base"),
                    "declared_frame_count": stream.get("nb_frames"),
                    "stream_duration": stream.get("duration"),
                    "container_duration": container.get("duration")
                }
            })

            split_counts[row["split"]] += 1
            split_frames[row["split"]] += frames

        consolidated.append(entry)
        statuses[entry["status"]] += 1

    if statuses != {
        "DECODE_VERIFIED": 5916,
        "UNAVAILABLE_ZERO_BYTE": 1
    }:
        raise RuntimeError("Unexpected final dataset coverage")

    if split_counts != {
        "train": 3656,
        "only_gradual": 1760,
        "test": 500
    }:
        raise RuntimeError("Unexpected split coverage")

    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in consolidated
    ).encode()

    provenance = {
        "schema_version": 1,
        "dataset": "ClipShots",
        "input_manifests": {
            name: {
                "relative_path": value[0],
                "sha256": value[1]
            }
            for name, value in INPUTS.items()
        },
        "annotation_sha256": annotation_hashes,
        "consolidated_manifest_sha256": sha256(payload),
        "status_counts": dict(statuses),
        "available_videos_by_split": dict(split_counts),
        "decoded_frames_by_split": dict(split_frames)
    }

    save_verified(
        root / "manifests/dataset_manifest_provenance.json",
        (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()
    )

    save_verified(
        root / "manifests/dataset_manifest.jsonl",
        payload
    )

    print("\n========== FINAL DATASET SUMMARY ==========")

    for split in ("train", "only_gradual", "test"):
        print(
            split,
            "| Videos:", split_counts[split],
            "| Frames:", split_frames[split]
        )

    print("Manifest records:", len(consolidated))
    print("Verified videos:", statuses["DECODE_VERIFIED"])
    print("Unavailable videos:", statuses["UNAVAILABLE_ZERO_BYTE"])
    print("Decoded frames:", sum(split_frames.values()))

    print("PASS: consolidated dataset manifest created.")


if __name__ == "__main__":
    main()

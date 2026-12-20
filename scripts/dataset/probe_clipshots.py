#!/usr/bin/env python3
"""Collect multimedia metadata for the extracted ClipShots videos."""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import tempfile

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)

    args = parser.parse_args()

    manifest = args.dataset_root / "manifests/extracted_videos.jsonl"

    raw = manifest.read_bytes()

    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256:
        raise RuntimeError("Extracted manifest checksum mismatch")

    records = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    counts = Counter(row["split"] for row in records)

    if counts != {
        "train": 3656,
        "only_gradual": 1760,
        "test": 500
    }:
        raise RuntimeError("Unexpected dataset split counts")

    if len({r["relative_path"] for r in records}) != len(records):
        raise RuntimeError("Duplicate manifest paths")

    for row in records:
        name = row["filename"]

        if Path(name).name != name or name in (".", ".."):
            raise RuntimeError("Invalid filename")

        expected = "videos/{}/{}".format(row["split"], name)

        if row["relative_path"] != expected:
            raise RuntimeError("Unexpected relative path")

    if args.workers < 1:
        raise ValueError("Worker count must be positive")

    if args.output.exists():
        raise FileExistsError(str(args.output))

    print("Manifest integrity: PASS", flush=True)
    print("Input videos:", len(records), flush=True)
    print("Workers:", args.workers, flush=True)

    def probe(row):
        path = args.dataset_root / row["relative_path"]

        result = {
            "split": row["split"],
            "filename": row["filename"],
            "relative_path": row["relative_path"],
            "size_bytes": row["size_bytes"],
            "source_sha256": row["sha256"]
        }

        try:
            info = path.lstat()

            if not stat.S_ISREG(info.st_mode):
                result["status"] = "INVALID_FILE"
                return result

            if info.st_size != row["size_bytes"]:
                result["status"] = "SIZE_MISMATCH"
                return result

        except OSError as exc:
            result["status"] = "FILE_ACCESS_ERROR"
            result["error"] = str(exc)
            return result

        command = [
            args.ffprobe,
            "-v", "error",
            "-threads", "1",
            "-select_streams", "V:0",
            "-show_streams",
            "-show_format",
            "-of", "json",
            str(path)
        ]

        try:
            proc = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=args.timeout
            )

        except subprocess.TimeoutExpired:
            result["status"] = "TIMEOUT"
            return result

        result["returncode"] = proc.returncode

        if proc.stderr.strip():
            result["stderr"] = proc.stderr.strip()[:4000]

        if proc.returncode != 0:
            result["status"] = "PROBE_FAILED"
            return result

        try:
            metadata = json.loads(proc.stdout)
        except json.JSONDecodeError:
            result["status"] = "INVALID_JSON"
            return result

        streams = metadata.get("streams", [])

        if not streams:
            result["status"] = "NO_VIDEO_STREAM"
            return result

        stream = streams[0]
        container = metadata.get("format", {})

        result["stream"] = stream
        result["format"] = container

        if (
            stream.get("width", 0) <= 0
            or stream.get("height", 0) <= 0
            or not stream.get("codec_name")
        ):
            result["status"] = "INVALID_STREAM_METADATA"
            return result

        if proc.stderr.strip():
            result["status"] = "PROBE_ERROR"
        else:
            result["status"] = "METADATA_OK"

        return result

    statuses = Counter()
    split_statuses = Counter()
    codecs = Counter()
    resolutions = Counter()
    results = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(
            executor.map(probe, records), start=1
        ):
            results.append(result)

            statuses[result["status"]] += 1
            split_statuses[
                (result["split"], result["status"])
            ] += 1

            if result["status"] == "METADATA_OK":
                stream = result["stream"]

                codecs[stream["codec_name"]] += 1
                resolutions[
                    "{}x{}".format(
                        stream["width"],
                        stream["height"]
                    )
                ] += 1

            if index % 500 == 0:
                print("Processed videos:", index, flush=True)

    if len(results) != len(records):
        raise RuntimeError("Incomplete metadata results")

    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in results
    ).encode()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(args.output.parent),
            prefix=".metadata.partial-",
            delete=False
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())

        os.link(str(temp_path), str(args.output))

    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    print("\n========== METADATA RESULTS ==========")

    for status, count in sorted(statuses.items()):
        print(status, count)

    print("\n========== RESULTS BY SPLIT ==========")

    for (split, status), count in sorted(split_statuses.items()):
        print(split, status, count)

    print("\n========== VIDEO CODECS ==========")

    for codec, count in codecs.most_common():
        print(codec, count)

    print("\n========== TOP 15 RESOLUTIONS ==========")

    for resolution, count in resolutions.most_common(15):
        print(resolution, count)

    print("\n========== FINAL SUMMARY ==========")
    print("Total processed:", len(results))
    print("Metadata OK:", statuses["METADATA_OK"])
    print("Metadata anomalies:", len(results) - statuses["METADATA_OK"])
    print("Manifest:", args.output)
    print("SHA256:", hashlib.sha256(payload).hexdigest())

    if statuses["METADATA_OK"] == len(records):
        print("PASS: metadata validation completed successfully.")
    else:
        print("COMPLETED WITH RESERVATIONS: metadata anomalies recorded.")


if __name__ == "__main__":
    main()

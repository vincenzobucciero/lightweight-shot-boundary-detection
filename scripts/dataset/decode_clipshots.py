#!/usr/bin/env python3
"""Validate full video decoding without saving decoded frames."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900)

    args = parser.parse_args()

    raw = args.metadata.read_bytes()

    if hashlib.sha256(raw).hexdigest() != args.metadata_sha256:
        raise RuntimeError("Metadata manifest checksum mismatch")

    records = [
        json.loads(line)
        for line in raw.splitlines()
    ]

    expected = {
        "train": 3656,
        "only_gradual": 1760,
        "test": 500
    }

    if Counter(row["split"] for row in records) != expected:
        raise RuntimeError("Unexpected split counts")

    if len({r["relative_path"] for r in records}) != len(records):
        raise RuntimeError("Duplicate video paths")

    for row in records:
        if row["status"] != "METADATA_OK":
            raise RuntimeError("Unexpected metadata status")

        name = row["filename"]

        if Path(name).name != name or name in (".", ".."):
            raise RuntimeError("Unsafe filename")

        if row["relative_path"] != "videos/{}/{}".format(
            row["split"], name
        ):
            raise RuntimeError("Invalid video path")

        if type(row["stream"]["index"]) is not int:
            raise RuntimeError("Invalid video stream index")

    if args.workers < 1:
        raise ValueError("Invalid worker count")

    progress_path = args.output.with_suffix(".progress.jsonl")

    if args.output.exists() or progress_path.exists():
        raise FileExistsError("Output already exists")

    print("Metadata integrity: PASS", flush=True)
    print("Input videos:", len(records), flush=True)
    print("Workers:", args.workers, flush=True)

    def decode(row):
        start = time.monotonic()

        path = args.dataset_root / row["relative_path"]

        result = {
            "split": row["split"],
            "filename": row["filename"],
            "relative_path": row["relative_path"],
            "source_sha256": row["source_sha256"],
            "size_bytes": row["size_bytes"],
            "metadata_nb_frames": row["stream"].get("nb_frames"),
            "decoded_frames": 0
        }

        if not path.is_file() or path.is_symlink():
            result["status"] = "INVALID_FILE"
            return result

        if path.stat().st_size != row["size_bytes"]:
            result["status"] = "SIZE_MISMATCH"
            return result

        command = [
            args.ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-v", "error",
            "-xerror",
            "-err_detect", "explode",
            "-threads", "1",
            "-filter_threads", "1",
            "-i", str(path),
            "-map", "0:{}".format(row["stream"]["index"]),
            "-an",
            "-sn",
            "-dn",
            "-threads", "1",
            "-fps_mode", "passthrough",
            "-progress", "pipe:1",
            "-stats_period", "5",
            "-nostats",
            "-f", "null",
            "-"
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
            result["elapsed_seconds"] = round(
                time.monotonic() - start, 3
            )
            return result

        progress = {}

        for line in proc.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                progress[key.strip()] = value.strip()

        try:
            result["decoded_frames"] = int(
                progress.get("frame", "0")
            )
        except ValueError:
            result["decoded_frames"] = 0

        result["returncode"] = proc.returncode
        result["progress_end"] = progress.get("progress") == "end"
        result["elapsed_seconds"] = round(
            time.monotonic() - start, 3
        )

        if proc.stderr.strip():
            result["stderr"] = proc.stderr.strip()[:4000]

        if proc.returncode != 0:
            result["status"] = "STRICT_DECODE_FAILED"

        elif proc.stderr.strip():
            result["status"] = "DECODE_ERROR"

        elif not result["progress_end"]:
            result["status"] = "INCOMPLETE_DECODE"

        elif result["decoded_frames"] <= 0:
            result["status"] = "NO_DECODED_FRAMES"

        elif (
            int(progress.get("dup_frames", "0")) != 0
            or int(progress.get("drop_frames", "0")) != 0
        ):
            result["status"] = "FRAME_OUTPUT_ANOMALY"

        else:
            result["status"] = "DECODE_OK"

        return result

    results = []
    statuses = Counter()
    split_statuses = Counter()

    with progress_path.open("x") as checkpoint:
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = [
                executor.submit(decode, row)
                for row in records
            ]

            for index, future in enumerate(
                as_completed(futures), start=1
            ):
                result = future.result()
                results.append(result)

                checkpoint.write(
                    json.dumps(result, sort_keys=True) + "\n"
                )

                statuses[result["status"]] += 1
                split_statuses[
                    (result["split"], result["status"])
                ] += 1

                if index % 100 == 0:
                    checkpoint.flush()

                    print(
                        "Decoded:", index,
                        "| OK:", statuses["DECODE_OK"],
                        "| Anomalies:", index - statuses["DECODE_OK"],
                        flush=True
                    )

            checkpoint.flush()
            os.fsync(checkpoint.fileno())

    if len(results) != len(records):
        raise RuntimeError("Incomplete decoding campaign")

    results.sort(key=lambda row: row["relative_path"])

    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in results
    ).encode()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(args.output.parent),
            prefix=".decode.partial-",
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

    print("\n========== DECODING RESULTS ==========")

    for status, count in sorted(statuses.items()):
        print(status, count)

    print("\n========== RESULTS BY SPLIT ==========")

    for (split, status), count in sorted(split_statuses.items()):
        print(split, status, count)

    total_frames = sum(
        row["decoded_frames"]
        for row in results
        if row["status"] == "DECODE_OK"
    )

    print("\n========== FINAL SUMMARY ==========")
    print("Total processed:", len(results))
    print("Successfully decoded:", statuses["DECODE_OK"])
    print("Decoding anomalies:", len(results) - statuses["DECODE_OK"])
    print("Frames from successful decodes:", total_frames)
    print("Manifest:", args.output)
    print("SHA256:", hashlib.sha256(payload).hexdigest())

    if statuses["DECODE_OK"] == len(records):
        print("PASS: full video decoding validation completed.")
    else:
        print("COMPLETED WITH RESERVATIONS: anomalies recorded.")


if __name__ == "__main__":
    main()

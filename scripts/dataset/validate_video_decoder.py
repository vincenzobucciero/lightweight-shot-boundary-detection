import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from shot_detection.data.video import (
    probe_video,
    iter_decoded_frames,
    iter_preprocessed_frames,
    read_exact
)

from shot_detection.data.spatial import letterbox_rgb


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--ffmpeg", default="ffmpeg")
parser.add_argument("--ffprobe", default="ffprobe")
args = parser.parse_args()

root = args.dataset_root
config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)["spatial"]


def verified_bytes(relative_path, expected):
    data = (root / relative_path).read_bytes()

    assert hashlib.sha256(data).hexdigest() == expected

    print("PASS:", relative_path)

    return data


source = [
    json.loads(line)
    for line in verified_bytes(
        "manifests/dataset_manifest.jsonl",
        "f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00"
    ).splitlines()
]

splits = [
    json.loads(line)
    for line in verified_bytes(
        "manifests/development_split_v1.jsonl",
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
    ).splitlines()
]

smoke = json.loads(
    verified_bytes(
        "audit/spatial_smoke_v1.json",
        "94ee93c6012428a571e4cb384058858e05f57c3badc9a8b6b168963fd98f44c2"
    )
)

source_map = {
    (r["split"], r["filename"]): r
    for r in source
}

training_map = {
    r["filename"]: r
    for r in splits
    if r["role"] == "training"
}


# ====================================================
# SYNTHETIC VARIABLE FRAME RATE TEST
# ====================================================

print("\n========== SYNTHETIC VFR VIDEO ==========")

with tempfile.TemporaryDirectory(
    prefix="sbd_decoder_test_"
) as directory:

    path = Path(directory) / "synthetic_vfr.mkv"

    rng = np.random.default_rng(42)

    original = rng.integers(
        0, 256,
        size=(8, 24, 32, 3),
        dtype=np.uint8
    )

    process = subprocess.run(
        [
            args.ffmpeg,
            "-v", "error",
            "-y",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", "32x24",
            "-framerate", "10",
            "-i", "pipe:0",
            "-vf", "setpts=N*N",
            "-fps_mode", "passthrough",
            "-c:v", "ffv1",
            "-pix_fmt", "bgr0",
            "-threads", "1",
            str(path)
        ],
        input=original.tobytes(),
        capture_output=True,
        timeout=60
    )

    if process.returncode != 0:
        raise RuntimeError(
            process.stderr.decode(
                "utf-8", errors="replace"
            )
        )

    timestamps_result = subprocess.run(
        [
            args.ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of", "json",
            str(path)
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    assert timestamps_result.returncode == 0

    timestamps = [
        Fraction(row["best_effort_timestamp_time"])
        for row in json.loads(
            timestamps_result.stdout
        )["frames"]
    ]

    assert len(timestamps) == 8

    differences = [
        b - a for a, b in zip(timestamps, timestamps[1:])
    ]

    assert all(value > 0 for value in differences)
    assert len(set(differences)) > 1

    print("Frame timestamps:", [float(t) for t in timestamps])

    geometry = probe_video(path, args.ffprobe)

    decoded = list(
        iter_decoded_frames(
            path,
            geometry,
            8,
            args.ffmpeg
        )
    )

    assert len(decoded) == 8

    assert np.array_equal(
        np.stack(decoded), original
    )

    print("PASS: synthetic VFR frame count and RGB order preserved")

    processed = list(
        iter_preprocessed_frames(
            path,
            geometry,
            8,
            target_width=config["width"],
            target_height=config["height"],
            padding_value=config["padding_value"],
            ffmpeg=args.ffmpeg
        )
    )

    assert len(processed) == 8

    for frame, actual in zip(original, processed):

        expected, _ = letterbox_rgb(
            frame,
            target_width=config["width"],
            target_height=config["height"],
            sample_aspect_ratio=geometry.sample_aspect_ratio,
            display_aspect_ratio=geometry.display_aspect_ratio,
            padding_value=config["padding_value"]
        )

        assert np.array_equal(actual, expected)

    print("PASS: synthetic spatial integration")

    for wrong_count in (7, 9):

        try:
            list(iter_decoded_frames(
                path,
                geometry,
                wrong_count,
                args.ffmpeg
            ))

        except RuntimeError as error:
            print("PASS: incorrect frame count rejected:", error)

        else:
            raise AssertionError(
                "Incorrect expected frame count accepted"
            )

    iterator = iter_decoded_frames(
        path, geometry, 8, args.ffmpeg
    )

    next(iterator)
    iterator.close()

    print("PASS: early decoder closure")


# ====================================================
# RAWVIDEO REFERENCE DECODER
# ====================================================

def reference_raw_digest(path, geometry, expected_frames):

    command = [
        args.ffmpeg,
        "-v", "error",
        "-xerror",
        "-nostdin",
        "-threads", "1",
        "-noautorotate",
        "-i", str(path),
        "-map", "0:{}".format(geometry.stream_index),
        "-an",
        "-sn",
        "-dn",
        "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24",
        "-c:v", "rawvideo",
        "-threads", "1",
        "-f", "rawvideo",
        "pipe:1"
    ]

    digest = hashlib.sha256()

    frame_bytes = geometry.width * geometry.height * 3

    with tempfile.TemporaryFile() as error_file:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=error_file
        )

        try:
            for _ in range(expected_frames):
                digest.update(
                    read_exact(process.stdout, frame_bytes)
                )

            assert process.stdout.read(1) == b""

            return_code = process.wait()

            if return_code != 0:
                error_file.seek(0)
                raise RuntimeError(
                    error_file.read().decode(
                        "utf-8", errors="replace"
                    )
                )

        finally:
            process.stdout.close()

            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    return digest.hexdigest()


# ====================================================
# REAL TRAINING VIDEOS
# ====================================================

results = []

for item in smoke["results"]:

    filename = item["filename"]

    record = training_map[filename]

    original = source_map[("train", filename)]

    path = root / record["relative_path"]
    n = record["decoded_frames"]

    print("\n========== REAL VIDEO ==========")
    print("Filename:", filename)
    print("Expected frames:", n)

    geometry = probe_video(
        path, args.ffprobe
    )

    assert geometry.width == original["metadata"]["width"]
    assert geometry.height == original["metadata"]["height"]
    assert geometry.stream_index == original["metadata"]["stream_index"]

    raw_digest = hashlib.sha256()
    processed_digest = hashlib.sha256()

    count = 0

    start = time.perf_counter()

    for frame in iter_decoded_frames(
        path, geometry, n, args.ffmpeg
    ):

        raw_digest.update(frame.tobytes())

        processed, _ = letterbox_rgb(
            frame,
            target_width=config["width"],
            target_height=config["height"],
            sample_aspect_ratio=geometry.sample_aspect_ratio,
            display_aspect_ratio=geometry.display_aspect_ratio,
            padding_value=config["padding_value"]
        )

        assert processed.shape == (
            config["height"],
            config["width"],
            3
        )

        assert processed.dtype == np.uint8

        processed_digest.update(
            processed.tobytes()
        )

        count += 1

    elapsed = time.perf_counter() - start

    assert count == n

    reference = reference_raw_digest(
        path, geometry, n
    )

    assert reference == raw_digest.hexdigest()

    result = {
        "filename": filename,
        "decoded_frames": count,
        "native_rgb_sha256": raw_digest.hexdigest(),
        "reference_rgb_sha256": reference,
        "preprocessed_rgb_sha256": processed_digest.hexdigest(),
        "decode_and_preprocess_seconds": elapsed,
        "decode_and_preprocess_fps": count / elapsed,
        "status": "PASS"
    }

    print(json.dumps(result, indent=2))

    results.append(result)

assert len(results) == 5

job_id = os.environ.get(
    "SLURM_JOB_ID", "manual"
)

output = root / "audit" / (
    "decoder_validation_{}.json".format(job_id)
)

summary = {
    "scope": "synthetic_and_training_only",
    "spatial_config_sha256":
        hashlib.sha256(config_bytes).hexdigest(),
    "synthetic_vfr_frames": 8,
    "synthetic_vfr_test": "PASS",
    "real_videos": len(results),
    "real_frames": sum(
        item["decoded_frames"] for item in results
    ),
    "results": results
}

output.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)

print("\n========== FINAL SUMMARY ==========")
print("Synthetic VFR test: PASS")
print("Real videos verified:", len(results))
print("Real frames verified:", summary["real_frames"])
print("SAVED:", output)
print("SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())
print("PASS: decoder integration validation completed.")

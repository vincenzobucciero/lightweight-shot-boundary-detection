import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shot_detection.data.buffer import BufferStatistics
from shot_detection.data.pipeline import iter_video_samples

from shot_detection.data.temporal import (
    WindowSpec,
    make_window
)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--spatial-config", required=True, type=Path)
parser.add_argument("--window-config", required=True, type=Path)
parser.add_argument("--ffmpeg", default="ffmpeg")
parser.add_argument("--ffprobe", default="ffprobe")
args = parser.parse_args()

root = args.dataset_root

spatial_bytes = args.spatial_config.read_bytes()
window_bytes = args.window_config.read_bytes()

spatial = json.loads(spatial_bytes)["spatial"]
config = json.loads(window_bytes)

spec = WindowSpec(
    config["window_size"],
    config["left_context"],
    config["right_context"]
)


def verified_bytes(relative_path, expected):
    data = (root / relative_path).read_bytes()

    assert hashlib.sha256(data).hexdigest() == expected

    print("PASS:", relative_path)

    return data


splits = [
    json.loads(line)
    for line in verified_bytes(
        "manifests/development_split_v1.jsonl",
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
    ).splitlines()
]

annotations = json.loads(
    verified_bytes(
        "annotations/train.json",
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0"
    )
)

target_audit = [
    json.loads(line)
    for line in verified_bytes(
        "audit/target_coverage_v1.jsonl",
        "739e0bd694fb105b78ac15aca86dc5d19c93ed8fa5eca78c587558b89b6f75e3"
    ).splitlines()
]

decoder_reference = json.loads(
    verified_bytes(
        "audit/decoder_validation_36514.json",
        "0c5bcf41fae6c836bc2cff57780a4c54bc068af899535d68859fe656f9d39c60"
    )
)

training = {
    r["filename"]: r
    for r in splits
    if r["role"] == "training"
}

target_map = {
    r["filename"]: r
    for r in target_audit
    if r["role"] == "training"
}

selected_names = {
    r["filename"]
    for r in decoder_reference["results"]
}

windows_by_video = {
    filename: []
    for filename in selected_names
}

window_digest = hashlib.sha256()

with (
    root / "manifests/development_window_index_v1.jsonl"
).open("rb") as handle:

    for line in handle:
        window_digest.update(line)

        row = json.loads(line)

        if (
            row["role"] == "training"
            and row["filename"] in selected_names
        ):
            windows_by_video[row["filename"]].append(row)

assert window_digest.hexdigest() == (
    "e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316"
)

print("PASS: temporal window index integrity")


def sample_digest(sample):

    digest = hashlib.sha256()

    for array in (
        sample.frames,
        sample.targets,
        sample.supervision_mask,
        sample.input_mask,
        sample.core_mask,
        sample.frame_indices
    ):
        digest.update(array.tobytes())

    return digest.hexdigest()


def samples_for(record, statistics, selected=None, full=True):

    filename = record["filename"]

    return iter_video_samples(
        path=root / record["relative_path"],
        frame_count=record["decoded_frames"],
        intervals=annotations[filename]["transitions"],
        supervision=record["supervision"],
        window_spec=spec,
        selected_windows=selected,
        target_width=spatial["width"],
        target_height=spatial["height"],
        padding_value=spatial["padding_value"],
        validate_full_stream=full,
        statistics=statistics,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe
    )


results = []
sparse_reference = None

for video_index, reference in enumerate(
    decoder_reference["results"]
):

    filename = reference["filename"]
    record = training[filename]
    n = record["decoded_frames"]

    expected_windows = sorted(
        windows_by_video[filename],
        key=lambda r: r["core_start"]
    )

    assert expected_windows

    selected_starts = {
        expected_windows[0]["core_start"],
        expected_windows[len(expected_windows) // 2]["core_start"]
    }

    print("\n========== FULL PIPELINE ==========")
    print("Video:", filename)
    print("Expected frames:", n)

    digest = hashlib.sha256()
    stats = BufferStatistics()

    positives = np.zeros(2, dtype=np.int64)
    negatives = np.zeros(2, dtype=np.int64)
    masked = np.zeros(2, dtype=np.int64)

    selected_hashes = {}

    covered = 0
    count = 0

    start = time.perf_counter()

    for sample in samples_for(record, stats):

        assert count < len(expected_windows)

        expected = expected_windows[count]
        window = sample.window

        assert window.core_start == covered
        assert window.core_start == expected["core_start"]
        assert window.core_end == expected["core_end"]
        assert window.read_start == expected["read_start"]
        assert window.read_end == expected["read_end"]
        assert window.pad_left == expected["pad_left"]
        assert window.pad_right == expected["pad_right"]

        core = sample.core_mask
        indices = sample.frame_indices[core]

        assert np.array_equal(
            indices,
            np.arange(window.core_start, window.core_end)
        )

        digest.update(sample.frames[core].tobytes())

        targets = sample.targets[core].astype(bool)
        mask = sample.supervision_mask[core]

        p = np.count_nonzero(targets & mask, axis=0)
        q = np.count_nonzero(~targets & mask, axis=0)
        m = np.count_nonzero(~mask, axis=0)

        assert p.tolist() == expected["supervised_positives"]
        assert q.tolist() == expected["supervised_negatives"]

        positives += p
        negatives += q
        masked += m

        assert not sample.supervision_mask[~core].any()

        if window.core_start in selected_starts:
            selected_hashes[window.core_start] = sample_digest(sample)

        covered = window.core_end
        count += 1

    elapsed = time.perf_counter() - start

    assert covered == n
    assert count == len(expected_windows)

    assert stats.decoded_frames == n
    assert stats.full_stream_validated
    assert stats.max_buffered_frames <= spec.window_size

    assert digest.hexdigest() == reference["preprocessed_rgb_sha256"]

    expected_positions = sum(
        row["read_end"] - row["read_start"]
        for row in expected_windows
    )

    assert (
        stats.buffered_unique_frames
        + stats.reused_frame_positions
        == expected_positions
    )

    target_reference = target_map[filename]

    for j, channel in enumerate(
        ("hard_cut", "gradual_transition")
    ):
        prior = target_reference["channels"][channel]

        assert positives[j] == prior["supervised_positives"]
        assert negatives[j] == prior["supervised_negatives"]
        assert masked[j] == prior["masked_positions"]

    result = {
        "filename": filename,
        "decoded_frames": n,
        "windows": count,
        "reconstructed_rgb_sha256": digest.hexdigest(),
        "reference_rgb_sha256": reference["preprocessed_rgb_sha256"],
        "supervised_positives": positives.tolist(),
        "supervised_negatives": negatives.tolist(),
        "buffer": asdict(stats),
        "elapsed_seconds": elapsed,
        "validated_core_frames_per_second": n / elapsed,
        "status": "PASS"
    }

    print(json.dumps(result, indent=2))

    results.append(result)

    if video_index == 0:
        sparse_reference = {
            "record": record,
            "starts": sorted(selected_starts),
            "hashes": selected_hashes
        }


# ====================================================
# SPARSE WINDOW REPLAY
# ====================================================

print("\n========== SPARSE PIPELINE REPLAY ==========")

record = sparse_reference["record"]

selected = [
    make_window(record["decoded_frames"], start, spec)
    for start in sparse_reference["starts"]
]

sparse_stats = BufferStatistics()
replayed = 0

for sample in samples_for(
    record,
    sparse_stats,
    selected=selected,
    full=False
):

    start = sample.window.core_start

    assert (
        sample_digest(sample)
        == sparse_reference["hashes"][start]
    )

    replayed += 1

assert replayed == len(selected)

assert sparse_stats.decoded_frames == max(
    window.read_end for window in selected
)

assert not sparse_stats.full_stream_validated

print("PASS: sparse windows match exhaustive windows byte for byte")
print(json.dumps(asdict(sparse_stats), indent=2))


# ====================================================
# FINAL REPORT
# ====================================================

summary = {
    "scope": "training_only",
    "spatial_config_sha256":
        hashlib.sha256(spatial_bytes).hexdigest(),
    "window_config_sha256":
        hashlib.sha256(window_bytes).hexdigest(),
    "full_videos": len(results),
    "full_frames": sum(
        r["decoded_frames"] for r in results
    ),
    "full_windows": sum(
        r["windows"] for r in results
    ),
    "results": results,
    "sparse_replay": {
        "windows": replayed,
        "status": "PASS",
        "buffer": asdict(sparse_stats)
    }
}

output = root / "audit" / (
    "pipeline_validation_{}.json".format(
        os.environ.get("SLURM_JOB_ID", "manual")
    )
)

output.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)

print("\n========== FINAL SUMMARY ==========")
print("Videos verified:", summary["full_videos"])
print("Frames verified:", summary["full_frames"])
print("Windows verified:", summary["full_windows"])
print("Sparse replay windows:", replayed)
print("SAVED:", output)
print("SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())

print("PASS: complete frame coverage and RGB reconstruction.")
print("PASS: window index and supervision counts preserved.")
print("PASS: bounded frame buffering.")
print("PASS: real-video pipeline integration completed.")

"""Controlled preprocessing and per-video caching benchmark."""

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from shot_detection.data.buffer import BufferStatistics
from shot_detection.data.pipeline import (
    VideoWindowSample,
    iter_video_samples
)
from shot_detection.data.targets import generate_targets
from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows,
    extract_window_targets
)
from shot_detection.data.video import (
    probe_video,
    iter_preprocessed_frames
)


WIDTH = 64
HEIGHT = 36
CHANNELS = 3
FRAME_BYTES = WIDTH * HEIGHT * CHANNELS
SEED = 42
MAX_FRAMES = 12000

SPEC = WindowSpec()

PINS = {
    "manifests/dataset_manifest.jsonl":
        "f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00",
    "manifests/development_split_v1.jsonl":
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "annotations/train.json":
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0"
}


def verified_bytes(root, relative_path):
    data = (root / relative_path).read_bytes()

    if hashlib.sha256(data).hexdigest() != PINS[relative_path]:
        raise RuntimeError(
            "Checksum mismatch: " + relative_path
        )

    return data


def verified_jsonl(root, relative_path):
    return [
        json.loads(line)
        for line in verified_bytes(root, relative_path).splitlines()
    ]


def resolution_category(width, height):
    pixels = width * height

    if pixels <= 128 * 128:
        return "small"

    if pixels <= 640 * 360:
        return "medium"

    return "large"


def duration_category(frame_count):

    if frame_count <= 1024:
        return "short"

    if frame_count <= 4096:
        return "medium"

    return "long"


def build_plan(root):

    source = verified_jsonl(
        root,
        "manifests/dataset_manifest.jsonl"
    )

    splits = verified_jsonl(
        root,
        "manifests/development_split_v1.jsonl"
    )

    source_map = {
        (r["split"], r["filename"]): r
        for r in source
    }

    groups = {}

    for record in splits:

        if record["role"] != "training":
            continue

        n = record["decoded_frames"]

        if not 0 < n <= MAX_FRAMES:
            continue

        original = source_map[
            (record["source_split"], record["filename"])
        ]

        metadata = original["metadata"]

        resolution = resolution_category(
            metadata["width"],
            metadata["height"]
        )

        duration = duration_category(n)

        group = resolution + "_" + duration

        candidate = {
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "decoded_frames": n,
            "width": metadata["width"],
            "height": metadata["height"],
            "group": group,
            "content_sha256": record["sha256"]
        }

        groups.setdefault(group, []).append(candidate)

    selected = []

    for group in sorted(groups):

        candidates = groups[group]

        ranked = sorted(
            candidates,
            key=lambda r: (
                hashlib.sha256(
                    "{}:{}".format(
                        SEED,
                        r["filename"]
                    ).encode("utf-8")
                ).hexdigest(),
                r["filename"]
            )
        )

        selected.append(ranked[0])

    if not selected:
        raise RuntimeError("Empty benchmark plan")

    return selected, {
        group: len(records)
        for group, records in sorted(groups.items())
    }


def cached_video_samples(
    path,
    frame_count,
    intervals,
    ffmpeg,
    ffprobe
):
    """Decode once, then construct windows from a full RAM cache."""

    sequence = generate_targets(
        frame_count,
        intervals,
        "reference_based"
    )

    geometry = probe_video(
        path,
        ffprobe=ffprobe
    )

    cache = np.empty(
        (frame_count, HEIGHT, WIDTH, CHANNELS),
        dtype=np.uint8
    )

    decoded = 0

    with closing(iter_preprocessed_frames(
        path=path,
        geometry=geometry,
        expected_frames=frame_count,
        target_width=WIDTH,
        target_height=HEIGHT,
        padding_value=0,
        ffmpeg=ffmpeg
    )) as frames:

        for frame in frames:

            if decoded >= frame_count:
                raise RuntimeError("Excess decoded frames")

            cache[decoded] = frame
            decoded += 1

    if decoded != frame_count:
        raise RuntimeError("Incomplete RAM cache")

    for window in iter_windows(frame_count, SPEC):

        labels = extract_window_targets(
            sequence,
            window
        )

        frames = np.zeros(
            (
                len(labels.frame_indices),
                HEIGHT,
                WIDTH,
                CHANNELS
            ),
            dtype=np.uint8
        )

        read_count = window.read_end - window.read_start

        frames[
            window.pad_left:window.pad_left + read_count
        ] = cache[
            window.read_start:window.read_end
        ]

        yield VideoWindowSample(
            frames=frames,
            targets=labels.targets,
            supervision_mask=labels.supervision_mask,
            input_mask=labels.input_mask,
            core_mask=labels.core_mask,
            frame_indices=labels.frame_indices,
            window=window
        )


def update_digest(digest, sample):

    for array in (
        sample.frames,
        sample.targets,
        sample.supervision_mask,
        sample.input_mask,
        sample.core_mask,
        sample.frame_indices
    ):
        digest.update(array.tobytes(order="C"))


def execute_worker(args):

    cv2.setNumThreads(1)

    plan = json.loads(args.plan.read_text())

    annotations = json.loads(
        verified_bytes(
            args.dataset_root,
            "annotations/train.json"
        )
    )

    results = []

    for record in plan:

        filename = record["filename"]
        path = args.dataset_root / record["relative_path"]
        n = record["decoded_frames"]

        annotation = annotations[filename]

        if annotation["frame_num"] != n:
            raise RuntimeError("Annotation frame count mismatch")

        intervals = annotation["transitions"]

        stats = BufferStatistics()
        digest = hashlib.sha256()

        windows = 0
        core_frames = 0

        start = time.perf_counter()

        if args.strategy == "streaming":

            samples = iter_video_samples(
                path=path,
                frame_count=n,
                intervals=intervals,
                supervision="reference_based",
                window_spec=SPEC,
                target_width=WIDTH,
                target_height=HEIGHT,
                padding_value=0,
                validate_full_stream=True,
                statistics=stats,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe
            )

        else:

            samples = cached_video_samples(
                path=path,
                frame_count=n,
                intervals=intervals,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe
            )

        with closing(samples):

            for sample in samples:

                update_digest(digest, sample)

                windows += 1
                core_frames += int(sample.core_mask.sum())

        elapsed = time.perf_counter() - start

        if core_frames != n:
            raise RuntimeError("Incomplete core frame coverage")

        if windows != (n + 130) // 131:
            raise RuntimeError("Unexpected window count")

        if args.strategy == "streaming":

            if not stats.full_stream_validated:
                raise RuntimeError("Incomplete stream validation")

            if stats.decoded_frames != n:
                raise RuntimeError("Decoder frame count mismatch")

            if stats.max_buffered_frames > 256:
                raise RuntimeError("Frame buffer exceeded")

            frame_storage_bytes = (
                stats.max_buffered_frames * FRAME_BYTES
            )

        else:
            frame_storage_bytes = n * FRAME_BYTES

        results.append({
            "filename": filename,
            "core_frames": core_frames,
            "windows": windows,
            "elapsed_seconds": elapsed,
            "core_frames_per_second": core_frames / elapsed,
            "frame_storage_bytes": frame_storage_bytes,
            "output_sha256": digest.hexdigest()
        })

    total_seconds = sum(
        r["elapsed_seconds"] for r in results
    )

    total_frames = sum(
        r["core_frames"] for r in results
    )

    output = {
        "strategy": args.strategy,
        "videos": len(results),
        "core_frames": total_frames,
        "windows": sum(r["windows"] for r in results),
        "elapsed_seconds": total_seconds,
        "core_frames_per_second": total_frames / total_seconds,
        "python_peak_rss_mib":
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "child_peak_rss_mib":
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        "max_frame_storage_bytes": max(
            r["frame_storage_bytes"] for r in results
        ),
        "video_results": results
    }

    print(json.dumps(output))


def parent_benchmark(args):

    plan, groups = build_plan(args.dataset_root)

    total_frames = sum(
        r["decoded_frames"] for r in plan
    )

    print("PASS: dataset manifests verified")

    print("\n========== BENCHMARK PLAN ==========")

    print(json.dumps({
        "seed": SEED,
        "candidate_groups": groups,
        "selected_videos": plan,
        "total_videos": len(plan),
        "total_frames": total_frames
    }, indent=2))

    runs = []

    environment = os.environ.copy()

    environment.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1"
    })

    orders = (
        ("streaming", "ram_cache"),
        ("ram_cache", "streaming")
    )

    with tempfile.TemporaryDirectory(
        prefix="clipshots_bench_"
    ) as directory:

        plan_path = Path(directory) / "plan.json"

        plan_path.write_text(
            json.dumps(plan, sort_keys=True)
        )

        reference = None

        for repetition, order in enumerate(orders, 1):

            for strategy in order:

                print(
                    "\n========== REPETITION {} | {} ==========".format(
                        repetition,
                        strategy
                    ),
                    flush=True
                )

                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--dataset-root", str(args.dataset_root),
                        "--strategy", strategy,
                        "--plan", str(plan_path),
                        "--ffmpeg", args.ffmpeg,
                        "--ffprobe", args.ffprobe
                    ],
                    env=environment,
                    capture_output=True,
                    text=True
                )

                if result.returncode != 0:
                    raise RuntimeError(
                        result.stdout + "\n" + result.stderr
                    )

                run = json.loads(result.stdout)
                run["repetition"] = repetition

                signatures = [
                    (
                        r["filename"],
                        r["core_frames"],
                        r["windows"],
                        r["output_sha256"]
                    )
                    for r in run["video_results"]
                ]

                if reference is None:
                    reference = signatures

                elif signatures != reference:
                    raise RuntimeError(
                        "Benchmark output mismatch"
                    )

                runs.append(run)

                print(json.dumps({
                    key: value
                    for key, value in run.items()
                    if key != "video_results"
                }, indent=2))

                print("PASS: output equivalence")

    summary = {}

    for strategy in ("streaming", "ram_cache"):

        subset = [
            run for run in runs
            if run["strategy"] == strategy
        ]

        summary[strategy] = {
            "median_elapsed_seconds":
                statistics.median(
                    r["elapsed_seconds"] for r in subset
                ),
            "median_core_frames_per_second":
                statistics.median(
                    r["core_frames_per_second"] for r in subset
                ),
            "max_python_peak_rss_mib":
                max(r["python_peak_rss_mib"] for r in subset),
            "max_child_peak_rss_mib":
                max(r["child_peak_rss_mib"] for r in subset),
            "max_frame_storage_bytes":
                max(r["max_frame_storage_bytes"] for r in subset)
        }

    report = {
        "schema_version": 1,
        "seed": SEED,
        "configuration": {
            "width": WIDTH,
            "height": HEIGHT,
            "window_frames": 256,
            "core_frames": 131,
            "max_video_frames": MAX_FRAMES,
            "repetitions": 2
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "opencv": cv2.__version__
        },
        "source_sha256": PINS,
        "candidate_groups": groups,
        "plan": plan,
        "runs": runs,
        "summary": summary,
        "output_equivalence": True
    }

    job_id = os.environ.get("SLURM_JOB_ID", "manual")

    output = (
        args.dataset_root
        / "audit"
        / ("preprocessing_benchmark_" + job_id + ".json")
    )

    data = (
        json.dumps(
            report,
            sort_keys=True,
            indent=2
        ) + "\n"
    ).encode("utf-8")

    with output.open("xb") as handle:
        handle.write(data)

    print("\n========== BENCHMARK SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("\nSAVED:", output)
    print("SHA256:", hashlib.sha256(data).hexdigest())

    print("PASS: all benchmark outputs identical.")
    print("PASS: training-only preprocessing benchmark completed.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path
    )

    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")

    parser.add_argument(
        "--strategy",
        choices=("streaming", "ram_cache")
    )

    parser.add_argument("--plan", type=Path)

    args = parser.parse_args()

    if args.strategy:

        if args.plan is None:
            parser.error("--strategy requires --plan")

        execute_worker(args)

    else:
        parent_benchmark(args)


if __name__ == "__main__":
    main()

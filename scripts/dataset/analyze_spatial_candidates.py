import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median


def read_verified_jsonl(path, expected):
    data = path.read_bytes()

    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("FAIL: checksum mismatch: " + str(path))

    print("PASS:", path.name)

    return [
        json.loads(line)
        for line in data.splitlines()
    ]


def fitted_size(width, height, target_width, target_height):
    # Aspect-preserving resize with integer rounding.
    if width * target_height >= height * target_width:
        new_width = target_width
        new_height = max(
            1, (height * target_width + width // 2) // width
        )
    else:
        new_height = target_height
        new_width = max(
            1, (width * target_height + height // 2) // height
        )

    return new_width, new_height


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
args = parser.parse_args()

root = args.dataset_root

source = read_verified_jsonl(
    root / "manifests/dataset_manifest.jsonl",
    "f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00"
)

splits = read_verified_jsonl(
    root / "manifests/development_split_v1.jsonl",
    "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
)

source_map = {
    (r["split"], r["filename"]): r
    for r in source
}

training = [
    r for r in splits
    if r["role"] == "training"
]

assert len(training) == 3273

orientations = Counter()
orientation_frames = Counter()
resolutions = Counter()
geometry = []

for record in training:
    key = (record["source_split"], record["filename"])

    metadata = source_map[key]["metadata"]

    width = int(metadata["width"])
    height = int(metadata["height"])
    frames = record["decoded_frames"]

    assert width > 0 and height > 0 and frames > 0

    if width == height:
        orientation = "square"
    elif width > height:
        orientation = "landscape"
    else:
        orientation = "portrait"

    orientations[orientation] += 1
    orientation_frames[orientation] += frames
    resolutions["{}x{}".format(width, height)] += 1

    geometry.append((width, height, frames))

total_frames = sum(item[2] for item in geometry)

assert total_frames == 21108285

active_frames = sum(
    r["decoded_frames"]
    for r in splits
    if r["role"] in (
        "training", "validation", "supplemental", "test"
    )
)

assert active_frames == 32563036

print("\n========== TRAINING VIDEO GEOMETRY ==========")
print("Videos:", len(training))
print("Frames:", total_frames)

for orientation in sorted(orientations):
    print(
        orientation,
        "| Videos:", orientations[orientation],
        "| Frames:", orientation_frames[orientation]
    )

print("\n========== TOP 15 NATIVE RESOLUTIONS ==========")

for resolution, count in resolutions.most_common(15):
    print(resolution, count)

results = []

for target_width, target_height in (
    (48, 27),
    (64, 36),
    (48, 48),
    (96, 54)
):
    canvas_pixels = target_width * target_height

    video_utilization = []
    occupied_pixel_frames = 0

    for width, height, frames in geometry:
        w, h = fitted_size(
            width, height,
            target_width, target_height
        )

        occupied = w * h
        utilization = occupied / canvas_pixels

        assert 0 < utilization <= 1

        video_utilization.append(utilization)
        occupied_pixel_frames += occupied * frames

    frame_utilization = (
        occupied_pixel_frames / (canvas_pixels * total_frames)
    )

    result = {
        "width": target_width,
        "height": target_height,
        "pixels_per_frame": canvas_pixels,
        "mean_video_utilization_percent":
            100 * sum(video_utilization) / len(video_utilization),
        "median_video_utilization_percent":
            100 * median(video_utilization),
        "frame_weighted_utilization_percent":
            100 * frame_utilization,
        "training_rgb_uint8_storage_gb":
            total_frames * canvas_pixels * 3 / 1e9,
        "all_active_rgb_uint8_storage_gb":
            active_frames * canvas_pixels * 3 / 1e9
    }

    results.append(result)

    print("\n========== {}x{} ==========".format(
        target_width, target_height
    ))

    print(json.dumps(result, indent=2))

summary = {
    "geometry_source": "training_only",
    "geometry_basis": "encoded_width_and_height",
    "training_videos": len(training),
    "training_frames": total_frames,
    "orientation_counts": dict(orientations),
    "orientation_frame_counts": dict(orientation_frames),
    "native_resolution_counts": dict(resolutions),
    "candidates": results
}

output = root / "audit/spatial_candidate_analysis.json"

data = (
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
).encode("utf-8")

if output.exists():
    if output.read_bytes() != data:
        raise SystemExit("FAIL: existing analysis differs")
    print("\nUNCHANGED:", output)
else:
    with output.open("xb") as handle:
        handle.write(data)
    print("\nSAVED:", output)

print("SHA256:", hashlib.sha256(data).hexdigest())
print("PASS: training-only spatial candidate analysis completed.")

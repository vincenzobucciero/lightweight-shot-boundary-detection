import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
args = parser.parse_args()

root = args.dataset_root
source = root / "audit/training_display_geometry.jsonl"

expected = "216685e51a7623c64a85cec06fdcd89af7003420b0e7f5afcdca6276affd9df1"

raw = source.read_bytes()

assert hashlib.sha256(raw).hexdigest() == expected

print("PASS: training display geometry audit integrity")

rows = [json.loads(line) for line in raw.splitlines()]

assert len(rows) == 3273
assert sum(r["decoded_frames"] for r in rows) == 21108285


def parse_ratio(value):
    try:
        ratio = Fraction(str(value).replace(":", "/"))

        if ratio > 0:
            return ratio

    except (ValueError, ZeroDivisionError, TypeError):
        pass

    return None


geometry = []
orientation_counts = Counter()
orientation_frames = Counter()
ratio_sources = Counter()
ratio_source_frames = Counter()
dar_mismatches = 0

for row in rows:
    width = row["width"]
    height = row["height"]
    frames = row["decoded_frames"]

    assert row["rotation_tag"] is None
    assert row["side_data_rotations"] == []

    encoded_ratio = Fraction(width, height)
    sar = parse_ratio(row["sample_aspect_ratio"])
    dar = parse_ratio(row["display_aspect_ratio"])

    if sar is not None:
        display_ratio = encoded_ratio * sar
        source_type = "DECLARED_SAR"

        if dar is not None:
            relative_difference = abs(
                float(display_ratio / dar) - 1
            )

            if relative_difference > 0.01:
                dar_mismatches += 1

    elif dar is not None:
        display_ratio = dar
        source_type = "DECLARED_DAR_FALLBACK"

    else:
        display_ratio = encoded_ratio
        source_type = "ENCODED_RATIO_FALLBACK"

    if display_ratio == 1:
        orientation = "square"
    elif display_ratio > 1:
        orientation = "landscape"
    else:
        orientation = "portrait"

    orientation_counts[orientation] += 1
    orientation_frames[orientation] += frames

    ratio_sources[source_type] += 1
    ratio_source_frames[source_type] += frames

    geometry.append(
        (display_ratio, frames, source_type)
    )


def fitted_size(ratio, target_width, target_height):
    w, h = ratio.numerator, ratio.denominator

    if w * target_height >= h * target_width:
        return (
            target_width,
            max(1, (h * target_width + w // 2) // w)
        )

    return (
        max(1, (w * target_height + h // 2) // h),
        target_height
    )


print("\n========== DISPLAY RATIO SOURCES ==========")

for name, count in sorted(ratio_sources.items()):
    print(
        name,
        "| Videos:", count,
        "| Frames:", ratio_source_frames[name]
    )

print("\n========== DISPLAY ORIENTATIONS ==========")

for name, count in sorted(orientation_counts.items()):
    print(
        name,
        "| Videos:", count,
        "| Frames:", orientation_frames[name]
    )

print("\n========== SAR/DAR CONSISTENCY ==========")
print("Relative disagreement above 1 percent:", dar_mismatches)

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
    subgroup_occupied = Counter()
    subgroup_frames = Counter()

    for ratio, frames, source_type in geometry:
        w, h = fitted_size(
            ratio, target_width, target_height
        )

        occupied = w * h
        assert 0 < occupied <= canvas_pixels

        video_utilization.append(
            occupied / canvas_pixels
        )

        occupied_pixel_frames += occupied * frames
        subgroup_occupied[source_type] += occupied * frames
        subgroup_frames[source_type] += frames

    result = {
        "width": target_width,
        "height": target_height,
        "pixels_per_frame": canvas_pixels,
        "mean_video_utilization_percent":
            100 * sum(video_utilization) / len(video_utilization),
        "median_video_utilization_percent":
            100 * median(video_utilization),
        "frame_weighted_utilization_percent":
            100 * occupied_pixel_frames / (
                canvas_pixels * 21108285
            ),
        "utilization_by_ratio_source_percent": {
            name: 100 * occupied / (
                canvas_pixels * subgroup_frames[name]
            )
            for name, occupied in sorted(subgroup_occupied.items())
        }
    }

    results.append(result)

    print("\n========== {}x{} ==========".format(
        target_width, target_height
    ))

    print(json.dumps(result, indent=2))

summary = {
    "source_sha256": expected,
    "scope": "training_only",
    "training_videos": len(rows),
    "ratio_source_counts": dict(ratio_sources),
    "ratio_source_frame_counts": dict(ratio_source_frames),
    "display_orientation_counts": dict(orientation_counts),
    "display_orientation_frame_counts": dict(orientation_frames),
    "sar_dar_disagreements_above_one_percent": dar_mismatches,
    "candidates": results
}

output = root / "audit/display_spatial_candidate_analysis.json"

data = (
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
).encode("utf-8")

if output.exists():
    assert output.read_bytes() == data
    print("\nUNCHANGED:", output)
else:
    with output.open("xb") as handle:
        handle.write(data)
    print("\nSAVED:", output)

print("SHA256:", hashlib.sha256(data).hexdigest())
print("PASS: display-aware spatial candidate analysis completed.")

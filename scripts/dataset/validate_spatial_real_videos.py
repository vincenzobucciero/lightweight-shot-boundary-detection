import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from shot_detection.data.spatial import (
    resolve_display_ratio,
    letterbox_rgb,
    normalize_rgb
)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--ffmpeg", default="ffmpeg")
args = parser.parse_args()

root = args.dataset_root
config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)["spatial"]

width = config["width"]
height = config["height"]


def verified_jsonl(relative_path, expected):
    data = (root / relative_path).read_bytes()

    assert hashlib.sha256(data).hexdigest() == expected

    print("PASS:", relative_path)

    return [
        json.loads(line)
        for line in data.splitlines()
    ]


splits = verified_jsonl(
    "manifests/development_split_v1.jsonl",
    "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
)

geometry = verified_jsonl(
    "audit/training_display_geometry.jsonl",
    "216685e51a7623c64a85cec06fdcd89af7003420b0e7f5afcdca6276affd9df1"
)

training = {
    r["filename"]: r
    for r in splits
    if r["role"] == "training"
}

assert len(training) == 3273

candidates = []

for row in sorted(geometry, key=lambda r: r["filename"]):
    assert row["filename"] in training

    ratio = resolve_display_ratio(
        row["width"],
        row["height"],
        row["sample_aspect_ratio"],
        row["display_aspect_ratio"]
    )

    candidates.append((row, ratio))


groups = [
    (
        "Square with encoded fallback",
        lambda r, d: (
            r["width"] == r["height"]
            and d.source == "ENCODED_RATIO_FALLBACK"
        )
    ),
    (
        "Anamorphic landscape",
        lambda r, d: (
            r["width"] == r["height"]
            and d.ratio > 1
            and d.source == "DECLARED_SAR"
        )
    ),
    (
        "Native landscape",
        lambda r, d: (
            r["width"] > r["height"]
            and d.ratio > 1
        )
    ),
    (
        "Display portrait",
        lambda r, d: d.ratio < 1
    ),
    (
        "Square with declared SAR",
        lambda r, d: (
            d.ratio == 1
            and d.source == "DECLARED_SAR"
        )
    )
]

selected = []
used = set()

for label, predicate in groups:
    for row, ratio in candidates:
        if row["filename"] in used:
            continue

        if predicate(row, ratio):
            selected.append((label, row, ratio))
            used.add(row["filename"])
            break
    else:
        print("WARNING: no candidate for:", label)

assert len(selected) >= 4


def decode_sample(record, row):
    path = root / record["relative_path"]

    number = min(5, record["decoded_frames"])

    process = subprocess.run(
        [
            args.ffmpeg,
            "-v", "error",
            "-noautorotate",
            "-i", str(path),
            "-map", "0:v:0",
            "-frames:v", str(number),
            "-pix_fmt", "rgb24",
            "-f", "rawvideo",
            "pipe:1"
        ],
        capture_output=True,
        timeout=60
    )

    if process.returncode != 0:
        raise RuntimeError(
            process.stderr.decode("utf-8", errors="replace")
        )

    expected_bytes = (
        number * row["width"] * row["height"] * 3
    )

    assert len(process.stdout) == expected_bytes

    frames = np.frombuffer(
        process.stdout, dtype=np.uint8
    ).reshape(
        number,
        row["height"],
        row["width"],
        3
    )

    # Select a visually informative frame for the contact sheet.
    # This rule is for visualization only, not training sampling.
    index = max(
        range(number),
        key=lambda i: float(frames[i].std())
    )

    return frames[index], index


fig, axes = plt.subplots(
    len(selected),
    3,
    figsize=(12, 3 * len(selected)),
    squeeze=False
)

results = []

for index, (label, row, ratio) in enumerate(selected):

    record = training[row["filename"]]

    assert row["rotation_tag"] is None
    assert row["side_data_rotations"] == []

    frame, frame_index = decode_sample(record, row)

    processed, layout = letterbox_rgb(
        frame,
        target_width=width,
        target_height=height,
        sample_aspect_ratio=row["sample_aspect_ratio"],
        display_aspect_ratio=row["display_aspect_ratio"],
        padding_value=config["padding_value"]
    )

    normalized = normalize_rgb(processed)

    assert processed.shape == (height, width, 3)
    assert processed.dtype == np.uint8
    assert normalized.dtype == np.float32
    assert normalized.min() >= 0
    assert normalized.max() <= 1

    assert layout.display_ratio == ratio

    # Verify the padding region is exactly the configured value.
    mask = np.ones((height, width), dtype=bool)

    mask[
        layout.top:layout.top + layout.content_height,
        layout.left:layout.left + layout.content_width
    ] = False

    assert np.all(
        processed[mask] == config["padding_value"]
    )

    print("\n========== {} ==========".format(label))
    print("Video:", row["filename"])
    print("Frame index:", frame_index)
    print("Encoded geometry:", frame.shape)
    print("Display aspect ratio:", ratio.ratio)
    print("Aspect source:", ratio.source)
    print("Output shape:", processed.shape)
    print(
        "Content dimensions:",
        layout.content_width,
        layout.content_height
    )
    print("PASS: real-frame checks")

    axes[index, 0].imshow(frame)
    axes[index, 0].set_title(
        "{}\nEncoded {} x {}".format(
            label, row["width"], row["height"]
        ),
        fontsize=10
    )

    axes[index, 1].imshow(
        frame,
        extent=(0, float(ratio.ratio), 1, 0),
        aspect="equal"
    )
    axes[index, 1].set_title(
        "Display ratio {}".format(ratio.ratio),
        fontsize=10
    )

    axes[index, 2].imshow(
        processed,
        interpolation="nearest"
    )
    axes[index, 2].set_title(
        "Letterboxed {} x {}".format(width, height),
        fontsize=10
    )

    for axis in axes[index]:
        axis.axis("off")

    results.append({
        "group": label,
        "filename": row["filename"],
        "frame_index": frame_index,
        "encoded_width": row["width"],
        "encoded_height": row["height"],
        "display_ratio": str(ratio.ratio),
        "ratio_source": ratio.source,
        "output_shape": list(processed.shape),
        "content_width": layout.content_width,
        "content_height": layout.content_height,
        "padding": [
            layout.left, layout.top,
            layout.right, layout.bottom
        ],
        "status": "PASS"
    })


output = root / "audit/figures/phase05"
output.mkdir(parents=True, exist_ok=True)

fig.suptitle("ClipShots — Display-aware spatial preprocessing")
fig.tight_layout(rect=(0, 0, 1, 0.97))

figure_path = output / "spatial_smoke_v1.png"

fig.savefig(figure_path, dpi=200)
plt.close(fig)

report_path = root / "audit/spatial_smoke_v1.json"

report = {
    "scope": "training_only",
    "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    "tested_videos": len(results),
    "results": results
}

report_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n"
)

print("\n========== FINAL SUMMARY ==========")
print("Tested videos:", len(results))
print("Successful:", len(results))
print("Figure:", figure_path)
print("Report:", report_path)
print("Report SHA256:", hashlib.sha256(
    report_path.read_bytes()
).hexdigest())

print("PASS: real-video spatial smoke test completed.")

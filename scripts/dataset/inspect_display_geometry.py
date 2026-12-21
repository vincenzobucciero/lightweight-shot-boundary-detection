import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--ffprobe", default="ffprobe")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument(
    "--roles",
    nargs="+",
    choices=("training", "validation", "supplemental", "test"),
    default=["training"]
)
args = parser.parse_args()

root = args.dataset_root


def verified_jsonl(relative_path, expected):
    data = (root / relative_path).read_bytes()

    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("FAIL: checksum mismatch: " + relative_path)

    print("PASS:", relative_path)

    return [
        json.loads(line)
        for line in data.splitlines()
    ]


source = verified_jsonl(
    "manifests/dataset_manifest.jsonl",
    "f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00"
)

splits = verified_jsonl(
    "manifests/development_split_v1.jsonl",
    "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
)

source_map = {
    (r["split"], r["filename"]): r
    for r in source
}

expected_counts = {
    "training": 3273,
    "validation": 364,
    "supplemental": 1752,
    "test": 500
}

roles = sorted(set(args.roles))

selected = sorted(
    [r for r in splits if r["role"] in roles],
    key=lambda r: r["filename"]
)

expected_count = sum(expected_counts[role] for role in roles)

actual_counts = Counter(r["role"] for r in selected)

print("\n========== SELECTED ROLES ==========")

for role in roles:
    count = actual_counts[role]

    if count != expected_counts[role]:
        raise SystemExit("FAIL: unexpected role count: " + role)

    print(role, count)

assert len(selected) == expected_count


def inspect(record):
    path = root / record["relative_path"]

    result = subprocess.run(
        [
            args.ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_streams",
            "-of", "json",
            str(path)
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFprobe failed: " + str(path) + "\n" + result.stderr
        )

    streams = json.loads(result.stdout)["streams"]

    if len(streams) != 1:
        raise RuntimeError("Unexpected video stream count: " + str(path))

    stream = streams[0]

    original = source_map[
        (record["source_split"], record["filename"])
    ]["metadata"]

    assert stream["width"] == original["width"]
    assert stream["height"] == original["height"]
    assert stream["index"] == original["stream_index"]

    side_data = stream.get("side_data_list", [])

    rotations = [
        item["rotation"]
        for item in side_data
        if "rotation" in item
    ]

    return {
        "filename": record["filename"],
        "width": stream["width"],
        "height": stream["height"],
        "decoded_frames": record["decoded_frames"],
        "sample_aspect_ratio":
            stream.get("sample_aspect_ratio", "UNSPECIFIED"),
        "display_aspect_ratio":
            stream.get("display_aspect_ratio", "UNSPECIFIED"),
        "rotation_tag":
            stream.get("tags", {}).get("rotate"),
        "side_data_rotations": rotations,
        "side_data_types": [
            item.get("side_data_type", "UNKNOWN")
            for item in side_data
        ]
    }


rows = []

with ThreadPoolExecutor(max_workers=args.workers) as executor:
    for index, row in enumerate(executor.map(inspect, selected), 1):
        rows.append(row)

        if index % 500 == 0:
            print("Processed:", index)

assert len(rows) == expected_count

sar = Counter(r["sample_aspect_ratio"] for r in rows)

rotation_tags = Counter(
    str(r["rotation_tag"]) for r in rows
)

rotation_side_data = Counter(
    str(r["side_data_rotations"]) for r in rows
)

side_data_types = Counter(
    kind for r in rows for kind in r["side_data_types"]
)

print("\n========== SAMPLE ASPECT RATIOS ==========")

for value, count in sar.most_common():
    print(value, count)

print("\n========== ROTATION TAGS ==========")

for value, count in rotation_tags.most_common():
    print(value, count)

print("\n========== ROTATION SIDE DATA ==========")

for value, count in rotation_side_data.most_common():
    print(value, count)

print("\n========== SIDE DATA TYPES ==========")

for value, count in side_data_types.most_common():
    print(value, count)

if roles == ["training"]:
    output = root / "audit/training_display_geometry.jsonl"
else:
    output = root / (
        "audit/display_geometry_" + "_".join(roles) + ".jsonl"
    )

data = "".join(
    json.dumps(row, sort_keys=True) + "\n"
    for row in rows
).encode("utf-8")

if output.exists():
    if output.read_bytes() != data:
        raise SystemExit("FAIL: existing geometry audit differs")
    print("\nUNCHANGED:", output)
else:
    with output.open("xb") as handle:
        handle.write(data)
    print("\nSAVED:", output)

print("SHA256:", hashlib.sha256(data).hexdigest())
print("Verified roles:", ", ".join(roles))
print("Verified videos:", len(rows))
print("PASS: display geometry audit completed.")

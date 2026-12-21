import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from shot_detection.data.targets import generate_targets
from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows,
    extract_window_targets
)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
args = parser.parse_args()

root = args.dataset_root

config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)

spec = WindowSpec(
    window_size=config["window_size"],
    left_context=config["left_context"],
    right_context=config["right_context"]
)

assert spec.core_size == config["core_size"]

sources = {
    "manifests/development_split_v1.jsonl":
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "annotations/train.json":
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0",
    "annotations/only_gradual.json":
        "e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53",
    "audit/target_coverage_v1.jsonl":
        "739e0bd694fb105b78ac15aca86dc5d19c93ed8fa5eca78c587558b89b6f75e3"
}

for name, expected in sources.items():
    actual = hashlib.sha256(
        (root / name).read_bytes()
    ).hexdigest()

    assert actual == expected, "Source mismatch: " + name
    print("PASS:", name)


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


splits = read_jsonl(
    root / "manifests/development_split_v1.jsonl"
)

coverage = read_jsonl(
    root / "audit/target_coverage_v1.jsonl"
)

coverage_map = {
    (r["source_split"], r["filename"]): r
    for r in coverage
}

annotations = {
    split: json.loads(
        (root / "annotations" / (split + ".json")).read_text()
    )
    for split in ("train", "only_gradual")
}

roles = ("training", "validation", "supplemental")

development = [
    r for r in splits
    if r["role"] in roles
]

assert len(development) == 5389
assert len(coverage_map) == 5389

role_totals = {
    role: Counter()
    for role in roles
}

categories = {
    role: Counter()
    for role in roles
}

channel_totals = {
    role: {
        "hard_cut": Counter(),
        "gradual_transition": Counter()
    }
    for role in roles
}

output = root / "manifests/development_window_index_v1.jsonl"

digest = hashlib.sha256()
temporary_path = None

try:
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=output.parent,
        prefix=".window_index_",
        suffix=".tmp",
        delete=False
    ) as handle:

        temporary_path = Path(handle.name)

        for index, record in enumerate(development, 1):

            split = record["source_split"]
            filename = record["filename"]
            role = record["role"]
            n = record["decoded_frames"]

            annotation = annotations[split][filename]

            assert annotation["frame_num"] == n

            sequence = generate_targets(
                n,
                annotation["transitions"],
                supervision=record["supervision"]
            )

            previous = coverage_map[(split, filename)]

            video_positives = np.zeros(2, dtype=np.int64)
            video_negatives = np.zeros(2, dtype=np.int64)
            video_masked = np.zeros(2, dtype=np.int64)

            last_core_end = 0

            role_totals[role]["videos"] += 1

            for window in iter_windows(n, spec):

                assert window.core_start == last_core_end
                last_core_end = window.core_end

                result = extract_window_targets(
                    sequence, window
                )

                core = result.core_mask

                assert not result.supervision_mask[~core].any()

                target = result.targets[core].astype(bool)
                mask = result.supervision_mask[core]

                positive = np.count_nonzero(
                    target & mask, axis=0
                )

                negative = np.count_nonzero(
                    ~target & mask, axis=0
                )

                masked = np.count_nonzero(
                    ~mask, axis=0
                )

                actual_core = window.actual_core_size

                assert np.all(
                    positive + negative + masked
                    == actual_core
                )

                video_positives += positive
                video_negatives += negative
                video_masked += masked

                if positive[0] and positive[1]:
                    category = "both"
                elif positive[0]:
                    category = "hard_only"
                elif positive[1]:
                    category = "gradual_only"
                elif mask.any():
                    category = "reference_negative_only"
                else:
                    category = "no_supervision"

                categories[role][category] += 1

                totals = role_totals[role]

                totals["windows"] += 1
                totals["core_frames"] += actual_core
                totals["input_positions"] += spec.window_size

                totals["real_input_positions"] += (
                    window.read_end - window.read_start
                )

                totals["virtual_input_positions"] += (
                    window.pad_left + window.pad_right
                )

                if actual_core < spec.core_size:
                    totals["partial_core_windows"] += 1

                for j, channel in enumerate(
                    ("hard_cut", "gradual_transition")
                ):
                    channel_totals[role][channel].update({
                        "supervised_positives": int(positive[j]),
                        "supervised_negatives": int(negative[j]),
                        "masked_positions": int(masked[j])
                    })

                row = {
                    "source_split": split,
                    "filename": filename,
                    "role": role,
                    "frame_count": n,
                    "core_start": window.core_start,
                    "core_end": window.core_end,
                    "read_start": window.read_start,
                    "read_end": window.read_end,
                    "pad_left": window.pad_left,
                    "pad_right": window.pad_right,
                    "category": category,
                    "supervised_positives": positive.tolist(),
                    "supervised_negatives": negative.tolist()
                }

                data = (
                    json.dumps(
                        row,
                        sort_keys=True,
                        separators=(",", ":")
                    ) + "\n"
                ).encode("utf-8")

                handle.write(data)
                digest.update(data)

            assert last_core_end == n

            for j, channel in enumerate(
                ("hard_cut", "gradual_transition")
            ):
                old = previous["channels"][channel]

                assert video_positives[j] == old["supervised_positives"]
                assert video_negatives[j] == old["supervised_negatives"]
                assert video_masked[j] == old["masked_positions"]

            if index % 500 == 0:
                print("Processed videos:", index)

    if output.exists():
        existing_digest = hashlib.sha256()

        with output.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                existing_digest.update(chunk)

        assert existing_digest.hexdigest() == digest.hexdigest()

        print("UNCHANGED:", output)

    else:
        os.link(temporary_path, output)
        print("SAVED:", output)

finally:
    if temporary_path is not None and temporary_path.exists():
        temporary_path.unlink()

expected = {
    "training": (3273, 21108285),
    "validation": (364, 2341034),
    "supplemental": (1752, 5871911)
}

summary = {
    "schema_version": 1,
    "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    "source_sha256": sources,
    "window_index_sha256": digest.hexdigest(),
    "window_size": spec.window_size,
    "left_context": spec.left_context,
    "right_context": spec.right_context,
    "core_size": spec.core_size,
    "roles": {},
    "test_annotations_loaded": False
}

for role in roles:

    totals = role_totals[role]

    assert totals["videos"] == expected[role][0]
    assert totals["core_frames"] == expected[role][1]

    assert (
        totals["real_input_positions"]
        + totals["virtual_input_positions"]
        == totals["input_positions"]
    )

    assert sum(categories[role].values()) == totals["windows"]

    result = {
        "statistics": dict(totals),
        "categories": dict(categories[role]),
        "channels": {
            name: dict(channel_totals[role][name])
            for name in ("hard_cut", "gradual_transition")
        },
        "real_frame_read_amplification_if_decoded_independently":
            totals["real_input_positions"] / totals["core_frames"]
    }

    summary["roles"][role] = result

    print("\n========== {} ==========".format(role.upper()))
    print(json.dumps(result, indent=2))

summary_path = root / "manifests/development_window_index_v1_summary.json"

data = (
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
).encode("utf-8")

if summary_path.exists():
    assert summary_path.read_bytes() == data
    print("UNCHANGED:", summary_path)
else:
    with summary_path.open("xb") as handle:
        handle.write(data)

    print("SAVED:", summary_path)

print("\n========== FINAL SUMMARY ==========")
print("Window index SHA256:", digest.hexdigest())
print("Summary SHA256:", hashlib.sha256(data).hexdigest())
print("PASS: disjoint core coverage verified for all development videos.")
print("PASS: supervision counts preserved for every video.")
print("PASS: no supervision on context or virtual positions.")
print("PASS: test annotations not loaded.")
print("PASS: temporal window audit completed.")

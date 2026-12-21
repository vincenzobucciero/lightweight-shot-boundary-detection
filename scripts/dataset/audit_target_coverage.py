import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import shot_detection.data.targets as target_module
from shot_detection.data.targets import generate_targets


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
args = parser.parse_args()

root = args.dataset_root

config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)

assert config["targets"]["channels"] == [
    "hard_cut",
    "gradual_transition"
]

assert config["targets"]["primary_supervision"] == "reference_based"
assert config["targets"]["supplemental_supervision"] == "positive_only"

sources = {
    "manifests/development_split_v1.jsonl":
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "annotations/train.json":
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0",
    "annotations/only_gradual.json":
        "e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53"
}

for name, expected in sources.items():
    actual = hashlib.sha256(
        (root / name).read_bytes()
    ).hexdigest()

    assert actual == expected, "Source mismatch: " + name

    print("PASS:", name)

splits = [
    json.loads(line)
    for line in (
        root / "manifests/development_split_v1.jsonl"
    ).read_text().splitlines()
]

annotations = {
    split: json.loads(
        (root / "annotations" / (split + ".json")).read_text()
    )
    for split in ("train", "only_gradual")
}

roles = ("training", "validation", "supplemental")

development = [
    record for record in splits
    if record["role"] in roles
]

assert len(development) == 5389

channels = ("hard_cut", "gradual_transition")

role_totals = {
    role: Counter()
    for role in roles
}

channel_totals = {
    role: {
        channel: Counter()
        for channel in channels
    }
    for role in roles
}

audit = []

for index, record in enumerate(development, 1):

    role = record["role"]
    split = record["source_split"]
    filename = record["filename"]
    n = record["decoded_frames"]

    assert split in ("train", "only_gradual")

    annotation = annotations[split][filename]

    assert annotation["frame_num"] == n

    supervision = record["supervision"]

    result = generate_targets(
        n,
        annotation["transitions"],
        supervision=supervision
    )

    targets = result.targets
    mask = result.mask

    assert targets.shape == (n, 2)
    assert mask.shape == (n, 2)
    assert targets.dtype == np.uint8
    assert mask.dtype == np.bool_
    assert not mask[0].any()

    assert not np.any(
        targets[:, 0].astype(bool)
        & targets[:, 1].astype(bool)
    )

    assert (
        len(result.valid_intervals)
        + len(result.invalid_intervals)
        == len(annotation["transitions"])
    )

    expected_hard = sum(
        end - begin == 1
        for begin, end in result.valid_intervals
    )

    expected_gradual_frames = sum(
        end - begin
        for begin, end in result.valid_intervals
        if end - begin > 1
    )

    assert int(targets[:, 0].sum()) == expected_hard
    assert int(targets[:, 1].sum()) == expected_gradual_frames

    if supervision == "positive_only":
        assert not np.any(mask & (targets == 0))

    elif supervision == "reference_based":
        expected_mask = ~result.ambiguous_frames.copy()
        expected_mask[0] = False

        assert np.array_equal(mask[:, 0], expected_mask)
        assert np.array_equal(mask[:, 1], expected_mask)

    else:
        raise RuntimeError("Unexpected supervision mode")

    stats = {
        "videos": 1,
        "decoded_frames": n,
        "valid_events": len(result.valid_intervals),
        "invalid_events": len(result.invalid_intervals),
        "ambiguous_frames": int(
            np.count_nonzero(result.ambiguous_frames)
        ),
        "videos_with_invalid_events": int(
            bool(result.invalid_intervals)
        ),
        "videos_without_supervision": int(not mask.any()),
        "videos_without_effective_positives": int(
            not np.any(mask & (targets == 1))
        )
    }

    role_totals[role].update(stats)

    row = {
        "role": role,
        "source_split": split,
        "filename": filename,
        "supervision": supervision,
        "category": record["category"],
        "statistics": stats,
        "channels": {}
    }

    for channel_index, channel in enumerate(channels):
        y = targets[:, channel_index].astype(bool)
        m = mask[:, channel_index]

        channel_stats = {
            "nominal_positives": int(np.count_nonzero(y)),
            "supervised_positives": int(np.count_nonzero(y & m)),
            "supervised_negatives": int(np.count_nonzero(~y & m)),
            "masked_positions": int(np.count_nonzero(~m)),
            "masked_positives": int(np.count_nonzero(y & ~m))
        }

        assert (
            channel_stats["supervised_positives"]
            + channel_stats["supervised_negatives"]
            + channel_stats["masked_positions"]
            == n
        )

        assert (
            channel_stats["supervised_positives"]
            + channel_stats["masked_positives"]
            == channel_stats["nominal_positives"]
        )

        channel_totals[role][channel].update(channel_stats)
        row["channels"][channel] = channel_stats

    audit.append(row)

    if index % 500 == 0:
        print("Processed videos:", index)


expected = {
    "training": (3273, 21108285),
    "validation": (364, 2341034),
    "supplemental": (1752, 5871911)
}

summary = {
    "schema_version": 1,
    "target_config_sha256":
        hashlib.sha256(config_bytes).hexdigest(),
    "target_module_sha256":
        hashlib.sha256(
            Path(target_module.__file__).read_bytes()
        ).hexdigest(),
    "source_sha256": sources,
    "roles": {},
    "test_annotations_loaded": False
}

for role in roles:
    totals = role_totals[role]

    assert totals["videos"] == expected[role][0]
    assert totals["decoded_frames"] == expected[role][1]

    report = {
        "statistics": dict(totals),
        "channels": {}
    }

    for channel in channels:
        counts = dict(channel_totals[role][channel])

        positive = counts["supervised_positives"]
        negative = counts["supervised_negatives"]
        known = positive + negative

        counts["supervised_positive_percent"] = (
            100 * positive / known
            if known else None
        )

        counts["negative_to_positive_ratio"] = (
            negative / positive
            if positive and role != "supplemental"
            else None
        )

        report["channels"][channel] = counts

    summary["roles"][role] = report

    print("\n========== {} ==========".format(role.upper()))
    print(json.dumps(report, indent=2))

manifest_data = "".join(
    json.dumps(row, sort_keys=True) + "\n"
    for row in audit
).encode("utf-8")

summary["audit_sha256"] = hashlib.sha256(
    manifest_data
).hexdigest()


def write_once(path, data):
    if path.exists():
        assert path.read_bytes() == data
        print("UNCHANGED:", path)
    else:
        with path.open("xb") as handle:
            handle.write(data)

        print("SAVED:", path)

    print("SHA256:", hashlib.sha256(data).hexdigest())


print("\n========== OUTPUT FILES ==========")

write_once(
    root / "audit/target_coverage_v1.jsonl",
    manifest_data
)

write_once(
    root / "audit/target_coverage_v1_summary.json",
    (
        json.dumps(summary, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
)

print("\nPASS: all 5389 development videos processed.")
print("PASS: effective supervision consistency verified.")
print("PASS: test annotations not loaded.")
print("PASS: dense target arrays not persisted.")

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit("FAIL: " + message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


def write_once(path, data):
    if path.exists():
        require(path.read_bytes() == data,
                "existing output differs: " + str(path))
        print("UNCHANGED:", path)
    else:
        with path.open("xb") as handle:
            handle.write(data)
        print("SAVED:", path)

    print("SHA256:", sha256(data))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)

    args = parser.parse_args()
    root = args.dataset_root

    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)

    require(config["schema_version"] == 1,
            "unsupported configuration schema")

    for name, expected in config["source_sha256"].items():
        actual = sha256((root / name).read_bytes())
        require(actual == expected, "source checksum: " + name)
        print("PASS:", name)

    source = read_jsonl(
        root / "manifests/dataset_manifest.jsonl"
    )

    duplicates = read_jsonl(
        root / "audit/duplicate_annotation_analysis.jsonl"
    )

    profiles = read_jsonl(
        root / "audit/video_transition_profile.jsonl"
    )

    profile_map = {
        (p["split"], p["filename"]): p
        for p in profiles
    }

    duplicate_map = {
        d["sha256"]: d["status"]
        for d in duplicates
    }

    require(len(source) == 5917, "unexpected manifest size")
    require(len(profile_map) == 5917, "unexpected profile size")
    require(len(duplicate_map) == 19, "unexpected duplicate count")

    groups = defaultdict(list)

    for record in source:
        if record["status"] == "DECODE_VERIFIED":
            groups[record["sha256"]].append(record)

    require(len(groups) == 5897, "unexpected content group count")

    decisions = {}

    for digest, members in sorted(groups.items()):

        members = sorted(
            members,
            key=lambda r: (r["split"], r["filename"])
        )

        require(
            len({r["split"] for r in members}) == 1,
            "cross-split content duplication detected"
        )

        for index, record in enumerate(members):
            key = (record["split"], record["filename"])

            if duplicate_map.get(digest) == "CONFLICTING_VALID_INTERVALS":
                decisions[key] = "excluded_conflict"

            elif index > 0:
                require(
                    duplicate_map.get(digest) in (
                        "IDENTICAL_ANNOTATIONS",
                        "IDENTICAL_VALID_INTERVALS"
                    ),
                    "unclassified duplicate"
                )
                decisions[key] = "excluded_redundant"

            else:
                decisions[key] = "candidate"

    strata = defaultdict(list)

    for record in source:
        key = (record["split"], record["filename"])

        if record["status"] != "DECODE_VERIFIED":
            decisions[key] = "excluded_unavailable"

        elif record["split"] == "train" and decisions[key] == "candidate":
            category = profile_map[key]["category"]
            strata[category].append(record)

    percentage = config["split"]["validation_percentage"]
    seed = config["split"]["seed"]

    candidate_count = sum(len(v) for v in strata.values())

    require(candidate_count == 3637,
            "unexpected primary training candidate count")

    # Allocate the requested validation size using largest remainder.
    target_validation = (candidate_count * percentage + 50) // 100

    allocation = {
        category: len(members) * percentage // 100
        for category, members in strata.items()
    }

    remainders = {
        category: len(members) * percentage % 100
        for category, members in strata.items()
    }

    remaining = target_validation - sum(allocation.values())

    ranked_categories = sorted(
        strata,
        key=lambda c: (-remainders[c], c)
    )

    for category in ranked_categories[:remaining]:
        allocation[category] += 1

    def ranking(record):
        payload = "{}:{}".format(seed, record["sha256"])
        return sha256(payload.encode("utf-8"))

    validation_keys = set()

    for category, members in sorted(strata.items()):

        ordered = sorted(
            members,
            key=lambda r: (ranking(r), r["filename"])
        )

        selected = ordered[:allocation[category]]

        validation_keys.update(
            (r["split"], r["filename"])
            for r in selected
        )

    rows = []
    counts = Counter()
    frames = Counter()
    category_counts = Counter()
    active_hashes = {}

    for record in sorted(
        source,
        key=lambda r: (r["split"], r["filename"])
    ):
        split = record["split"]
        key = (split, record["filename"])
        decision = decisions[key]

        if decision != "candidate":
            role = decision

        elif split == "train":
            role = (
                "validation"
                if key in validation_keys
                else "training"
            )

        elif split == "only_gradual":
            role = "supplemental"

        elif split == "test":
            role = "test"

        else:
            raise SystemExit("FAIL: unexpected source split")

        supervision = {
            "training": "reference_based",
            "validation": "reference_based",
            "supplemental": "positive_only",
            "test": "evaluation_only"
        }.get(role, "none")

        row = {
            "source_split": split,
            "filename": record["filename"],
            "relative_path": record["relative_path"],
            "sha256": record["sha256"],
            "decoded_frames": record["decoded_frames"],
            "role": role,
            "supervision": supervision
        }

        # Test annotations are not used in split construction.
        if split != "test":
            row["category"] = profile_map[key]["category"]

        rows.append(row)
        counts[role] += 1

        if role in ("training", "validation", "supplemental", "test"):
            digest = record["sha256"]

            require(digest not in active_hashes,
                    "repeated active content hash")

            active_hashes[digest] = role
            frames[role] += record["decoded_frames"]

            if split != "test":
                category_counts[(role, row["category"])] += 1

    expected_counts = {
        "training": 3273,
        "validation": 364,
        "supplemental": 1752,
        "test": 500,
        "excluded_conflict": 16,
        "excluded_redundant": 11,
        "excluded_unavailable": 1
    }

    require(dict(counts) == expected_counts,
            "unexpected final role counts: " + str(counts))

    require(len(rows) == 5917, "incomplete manifest coverage")

    require(
        all(r["role"] == "test"
            for r in rows if r["source_split"] == "test"),
        "official test set was modified"
    )

    print("\n========== STRATIFIED SPLIT ==========")

    for category in sorted(strata):
        print(
            category,
            "| Training:", category_counts[("training", category)],
            "| Validation:", category_counts[("validation", category)]
        )

    print("\n========== FINAL ROLE COUNTS ==========")

    for role, count in sorted(counts.items()):
        print(role, count, "| Frames:", frames[role])

    manifest_bytes = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in rows
    ).encode("utf-8")

    summary = {
        "schema_version": 1,
        "config_sha256": sha256(config_bytes),
        "source_sha256": config["source_sha256"],
        "split_manifest_sha256": sha256(manifest_bytes),
        "seed": seed,
        "validation_percentage": percentage,
        "role_counts": dict(counts),
        "active_frame_counts": dict(frames),
        "stratification": {
            category: {
                "training": category_counts[("training", category)],
                "validation": category_counts[("validation", category)]
            }
            for category in sorted(strata)
        },
        "supplemental_without_valid_annotations":
            category_counts[("supplemental", "no_valid_annotations")],
        "official_test_preserved": True,
        "active_content_hashes_unique": True
    }

    print("\n========== OUTPUT MANIFESTS ==========")

    write_once(
        root / "manifests/development_split_v1.jsonl",
        manifest_bytes
    )

    write_once(
        root / "manifests/development_split_v1_summary.json",
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    print("\nPASS: deterministic stratified split created.")
    print("PASS: unique active content hashes.")
    print("PASS: all 5917 source records accounted for.")
    print("PASS: official 500-video test set preserved.")


if __name__ == "__main__":
    main()

"""Real-video integration of dataset selection and batch collation."""

import argparse
import hashlib
import json
import os
import time

from pathlib import Path

import numpy as np

from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches


SEED = 42

EXPECTED_WINDOWS = {
    "training": 162717,
    "validation": 18049,
    "supplemental": 7358
}

EXPECTED_VIDEO_RECORDS = {
    "training": 3273,
    "validation": 364,
    "supplemental": 1752
}


def rank(key, role, purpose):

    return hashlib.sha256(
        "{}:{}:{}:{}:{}".format(
            SEED,
            role,
            purpose,
            key[0],
            key[1]
        ).encode()
    ).hexdigest()


def select_test_videos(dataset):

    eligible = []

    for key in dataset.video_keys:

        record = dataset.records[key]

        if not 132 <= record["decoded_frames"] <= 6000:
            continue

        group = dataset.groups[key]

        counts = np.sum(
            [
                row["supervised_positives"]
                for row, _ in group
            ],
            axis=0
        )

        eligible.append({
            "key": key,
            "hard": int(counts[0]),
            "gradual": int(counts[1])
        })

    if dataset.role == "supplemental":

        purposes = (
            ("hard_positive", lambda r: r["hard"] > 0),
            ("gradual_positive", lambda r: r["gradual"] > 0)
        )

    else:

        purposes = (
            (
                "positive",
                lambda r: r["hard"] + r["gradual"] > 0
            ),
            (
                "reference_negative_only",
                lambda r: r["hard"] + r["gradual"] == 0
            )
        )

    selected = []

    for purpose, predicate in purposes:

        candidates = [
            record["key"]
            for record in eligible
            if predicate(record)
            and record["key"] not in selected
        ]

        if not candidates:
            raise RuntimeError(
                "No eligible smoke video: " + purpose
            )

        key = min(
            candidates,
            key=lambda k: (rank(k, dataset.role, purpose), k)
        )

        selected.append(key)

    return selected


def digest_arrays(arrays):

    digest = hashlib.sha256()

    for array in arrays:
        digest.update(array.tobytes(order="C"))

    return digest.hexdigest()


def sample_digest(sample):

    return digest_arrays((
        sample.frames,
        sample.targets,
        sample.supervision_mask,
        sample.input_mask,
        sample.core_mask,
        sample.frame_indices
    ))


def batch_item_digest(batch, index):

    return digest_arrays((
        batch.frames[index].transpose(0, 2, 3, 1),
        batch.targets[index],
        batch.supervision_mask[index],
        batch.input_mask[index],
        batch.core_mask[index],
        batch.frame_indices[index]
    ))


def validate_role(args, role):

    dataset = ClipShotsWindowDataset(
        dataset_root=args.dataset_root,
        role=role,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe
    )

    summary = dataset.summary()

    print("\n========== {} INVENTORY ==========".format(
        role.upper()
    ))

    print(json.dumps(summary, indent=2))

    assert len(dataset) == EXPECTED_WINDOWS[role]

    assert (
        summary["eligible_video_records"]
        == EXPECTED_VIDEO_RECORDS[role]
    )

    keys = select_test_videos(dataset)

    expected_identities = []
    expected_positives = np.zeros(2, dtype=np.int64)
    expected_negatives = np.zeros(2, dtype=np.int64)

    selected_records = []

    for key in keys:

        group = dataset.groups[key]

        selected_records.append({
            "filename": key[1],
            "decoded_frames":
                dataset.records[key]["decoded_frames"],
            "selected_windows": len(group)
        })

        for row, _ in group:

            expected_identities.append((
                row["source_split"],
                row["filename"],
                row["core_start"]
            ))

            expected_positives += row["supervised_positives"]
            expected_negatives += row["supervised_negatives"]

    print("\nSelected videos:")
    print(json.dumps(selected_records, indent=2))

    reference_digests = {}

    def recording_samples():

        for key in keys:

            for item in dataset.iter_video(key):

                if item.identity in reference_digests:
                    raise RuntimeError("Duplicate sample identity")

                reference_digests[item.identity] = (
                    sample_digest(item.sample)
                )

                yield item

    batch_size = 4

    emitted_identities = []
    actual_positives = np.zeros(2, dtype=np.int64)
    actual_negatives = np.zeros(2, dtype=np.int64)

    batch_sizes = []

    start = time.perf_counter()

    for batch in iter_batches(
        recording_samples(),
        batch_size=batch_size
    ):

        b = batch.batch_size

        batch_sizes.append(b)

        assert 1 <= b <= batch_size
        assert batch.role == role

        assert batch.frames.shape == (
            b, 256, 3, 36, 64
        )

        assert batch.targets.shape == (
            b, 256, 2
        )

        assert batch.frames.dtype == np.uint8
        assert batch.frames.flags.c_contiguous

        for index, identity in enumerate(batch.identities):

            actual_digest = batch_item_digest(
                batch,
                index
            )

            if actual_digest != reference_digests.pop(identity):
                raise RuntimeError(
                    "Batch collation changed sample content"
                )

            emitted_identities.append(identity)

        actual_positives += np.sum(
            (batch.targets == 1)
            & batch.supervision_mask,
            axis=(0, 1)
        )

        actual_negatives += np.sum(
            (batch.targets == 0)
            & batch.supervision_mask,
            axis=(0, 1)
        )

        if role == "supplemental":

            assert not np.any(
                (batch.targets == 0)
                & batch.supervision_mask
            )

    elapsed = time.perf_counter() - start

    assert not reference_digests

    assert emitted_identities == expected_identities

    assert np.array_equal(
        actual_positives,
        expected_positives
    )

    assert np.array_equal(
        actual_negatives,
        expected_negatives
    )

    assert all(
        size == batch_size
        for size in batch_sizes[:-1]
    )

    report = {
        "inventory": summary,
        "selected_videos": selected_records,
        "verified_windows": len(emitted_identities),
        "batch_size": batch_size,
        "batches": len(batch_sizes),
        "final_batch_size": batch_sizes[-1],
        "supervised_positives": actual_positives.tolist(),
        "supervised_negatives": actual_negatives.tolist(),
        "elapsed_seconds": elapsed,
        "membership_preserved": True,
        "sample_content_preserved": True,
        "status": "PASS"
    }

    print("\n========== {} INTEGRATION ==========".format(
        role.upper()
    ))

    print(json.dumps(report, indent=2))

    return report


def validate_stratified_membership(args):

    dataset = ClipShotsWindowDataset(
        dataset_root=args.dataset_root,
        role="training",
        mode="stratified_subset",
        seed=SEED,
        epoch=0,
        budget=40,
        validate_full_stream=False,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe
    )

    summary = dataset.summary()

    assert len(dataset) == 40

    assert summary["categories"] == {
        "reference_negative_only": 16,
        "hard_only": 12,
        "gradual_only": 8,
        "both": 4
    }

    print("\n========== STRATIFIED INTERFACE ==========")
    print(json.dumps(summary, indent=2))
    print("PASS: stratified membership; no decoding performed.")

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path
    )

    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")

    args = parser.parse_args()

    results = {}

    for role in (
        "training",
        "validation",
        "supplemental"
    ):

        results[role] = validate_role(args, role)

    stratified = validate_stratified_membership(args)

    total_videos = sum(
        len(result["selected_videos"])
        for result in results.values()
    )

    total_windows = sum(
        result["verified_windows"]
        for result in results.values()
    )

    total_batches = sum(
        result["batches"]
        for result in results.values()
    )

    report = {
        "schema_version": 1,
        "selection_seed": SEED,
        "results": results,
        "stratified_membership": stratified,
        "verified_videos": total_videos,
        "verified_windows": total_windows,
        "verified_batches": total_batches,
        "status": "PASS"
    }

    job_id = os.environ.get("SLURM_JOB_ID", "manual")

    output = (
        args.dataset_root
        / "audit"
        / ("dataset_interface_validation_" + job_id + ".json")
    )

    data = (
        json.dumps(
            report,
            sort_keys=True,
            indent=2
        ) + "\n"
    ).encode()

    with output.open("xb") as handle:
        handle.write(data)

    print("\n========== FINAL SUMMARY ==========")
    print("Videos verified:", total_videos)
    print("Windows verified:", total_windows)
    print("Batches verified:", total_batches)

    print("SAVED:", output)
    print("SHA256:", hashlib.sha256(data).hexdigest())

    print("PASS: all development inventories verified.")
    print("PASS: selected window membership preserved.")
    print("PASS: batch content preserved byte for byte.")
    print("PASS: supplemental supervision remains positive-only.")
    print("PASS: dataset interface integration completed.")


if __name__ == "__main__":
    main()

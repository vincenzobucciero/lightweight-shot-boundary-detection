"""Validate the complete SBD model on real development videos."""

import argparse
import hashlib
import json
import os
import tempfile

from pathlib import Path

import numpy as np
import torch

from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.models.configuration import build_model_and_loss


ROOT = Path(__file__).resolve().parents[2]
SEED = 42
BATCH_SIZE = 4


def select_videos(dataset):

    eligible = []

    for key in dataset.video_keys:

        record = dataset.records[key]

        if not 132 <= record["decoded_frames"] <= 2500:
            continue

        counts = np.sum(
            [
                row["supervised_positives"]
                for row, _ in dataset.groups[key]
            ],
            axis=0
        )

        eligible.append({
            "key": key,
            "hard": int(counts[0]),
            "gradual": int(counts[1])
        })

    if dataset.role == "training":
        predicates = [
            ("hard_positive", lambda r: r["hard"] > 0),
            ("gradual_positive", lambda r: r["gradual"] > 0),
            ("reference_negative_only",
             lambda r: r["hard"] + r["gradual"] == 0)
        ]
    else:
        predicates = [
            ("positive",
             lambda r: r["hard"] + r["gradual"] > 0),
            ("reference_negative_only",
             lambda r: r["hard"] + r["gradual"] == 0)
        ]

    selected = []

    for purpose, predicate in predicates:

        candidates = [
            row["key"]
            for row in eligible
            if predicate(row)
            and row["key"] not in selected
        ]

        if not candidates:
            raise RuntimeError(
                "No eligible video: " + dataset.role + "/" + purpose
            )

        def rank(key):
            return hashlib.sha256(
                f"{SEED}:{dataset.role}:{purpose}:{key}".encode()
            ).hexdigest()

        selected.append(
            min(candidates, key=rank)
        )

    return selected


def batch_to_device(batch, device):

    return {
        name: torch.from_numpy(
            getattr(batch, name)
        ).to(device)
        for name in (
            "frames",
            "targets",
            "input_mask",
            "core_mask",
            "supervision_mask",
            "frame_indices"
        )
    }


def validate_role(args, role, model, criterion, device):

    training = role == "training"

    model.train(training)

    dataset = ClipShotsWindowDataset(
        dataset_root=args.dataset_root,
        role=role,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe
    )

    keys = select_videos(dataset)

    expected = {}

    selected_records = []

    for key in keys:

        record = dataset.records[key]

        selected_records.append({
            "source_split": key[0],
            "filename": key[1],
            "decoded_frames": record["decoded_frames"],
            "sha256": record["sha256"]
        })

        for row, _ in dataset.groups[key]:

            identity = (
                row["source_split"],
                row["filename"],
                row["core_start"]
            )

            expected[identity] = row

    print("\n==========", role.upper(), "==========")
    print(json.dumps(selected_records, indent=2))

    def samples():
        for key in keys:
            yield from dataset.iter_video(key)

    seen = []

    positives = np.zeros(2, dtype=np.int64)
    negatives = np.zeros(2, dtype=np.int64)

    losses = []
    batches = 0
    backward_passes = 0

    # Reconstruct the first validation video for an independent
    # full-sequence versus stitched-window model comparison.
    reference_key = keys[0] if not training else None

    reference_frames = []
    reference_logits = []

    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)

    for batch in iter_batches(
        samples(),
        batch_size=BATCH_SIZE
    ):

        b = batch.batch_size

        assert batch.role == role
        assert batch.frames.shape == (b, 256, 3, 36, 64)
        assert batch.targets.shape == (b, 256, 2)
        assert batch.frames.dtype == np.uint8

        assert not np.any(
            batch.supervision_mask
            & ~batch.core_mask[:, :, None]
        )

        assert not np.any(
            batch.supervision_mask
            & ~batch.input_mask[:, :, None]
        )

        assert not np.any(
            batch.supervision_mask
            & (batch.frame_indices == 0)[:, :, None]
        )

        for i, identity in enumerate(batch.identities):

            row = expected[identity]

            actual_indices = batch.frame_indices[i][
                batch.core_mask[i]
            ]

            np.testing.assert_array_equal(
                actual_indices,
                np.arange(
                    row["core_start"],
                    row["core_end"]
                )
            )

            p = np.sum(
                (batch.targets[i] == 1)
                & batch.supervision_mask[i],
                axis=0
            )

            n = np.sum(
                (batch.targets[i] == 0)
                & batch.supervision_mask[i],
                axis=0
            )

            np.testing.assert_array_equal(
                p,
                row["supervised_positives"]
            )

            np.testing.assert_array_equal(
                n,
                row["supervised_negatives"]
            )

            positives += p
            negatives += n
            seen.append(identity)

        tensors = batch_to_device(batch, device)

        model.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            logits = model(
                tensors["frames"],
                tensors["input_mask"],
                tensors["frame_indices"]
            )

            assert logits.shape == (b, 256, 2)
            assert torch.isfinite(logits).all()

            loss = criterion(
                logits,
                tensors["targets"],
                tensors["supervision_mask"]
            )

            if loss is not None:

                assert torch.isfinite(loss)

                losses.append(loss.item())

                if training:

                    loss.backward()

                    assert all(
                        p.grad is not None
                        and torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.requires_grad
                    )

                    assert any(
                        torch.count_nonzero(p.grad).item() > 0
                        for p in model.parameters()
                        if p.grad is not None
                    )

                    backward_passes += 1

            else:
                assert not tensors["supervision_mask"].any()

        if not training:

            logits_cpu = logits.detach().cpu().numpy()

            for i, identity in enumerate(batch.identities):

                if identity[:2] == reference_key:

                    core = batch.core_mask[i]

                    reference_frames.append(
                        batch.frames[i][core].copy()
                    )

                    reference_logits.append(
                        logits_cpu[i][core].copy()
                    )

        batches += 1

    assert seen == list(expected)
    assert len(seen) == len(set(seen))

    assert losses

    if training:
        assert positives[0] > 0
        assert positives[1] > 0
        assert backward_passes > 0

    torch.cuda.synchronize()

    result = {
        "role": role,
        "selected_videos": selected_records,
        "windows": len(seen),
        "batches": batches,
        "batch_size": BATCH_SIZE,
        "backward_passes": backward_passes,
        "supervised_positives": positives.tolist(),
        "supervised_negatives": negatives.tolist(),
        "minimum_batch_loss": min(losses),
        "maximum_batch_loss": max(losses),
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated(device) / 1024**2,
        "status": "PASS"
    }

    print(json.dumps(result, indent=2))

    model.zero_grad(set_to_none=True)

    reference = None

    if not training:

        frames = np.concatenate(reference_frames, axis=0)
        stitched = np.concatenate(reference_logits, axis=0)

        assert len(frames) == dataset.records[
            reference_key
        ]["decoded_frames"]

        reference = (reference_key, frames, stitched)

    return result, reference


@torch.no_grad()
def validate_real_equivalence(model, reference, device):

    key, frames, stitched = reference

    video = torch.from_numpy(frames).unsqueeze(0).to(device)

    n = video.shape[1]

    mask = torch.ones(
        (1, n),
        dtype=torch.bool,
        device=device
    )

    indices = torch.arange(
        n,
        dtype=torch.int64,
        device=device
    ).unsqueeze(0)

    model.eval()

    full = model(video, mask, indices)[0].cpu()

    expected = torch.from_numpy(stitched)

    torch.testing.assert_close(
        full,
        expected,
        atol=1e-5,
        rtol=1e-4
    )

    difference = (full - expected).abs().max().item()

    result = {
        "video": list(key),
        "frames": n,
        "max_absolute_error": difference,
        "status": "PASS"
    }

    print("\n========== REAL VIDEO EQUIVALENCE ==========")
    print(json.dumps(result, indent=2))

    length = min(n, 256)

    checkpoint_input = (
        video[:, :length].clone(),
        mask[:, :length].clone(),
        indices[:, :length].clone()
    )

    return result, checkpoint_input


@torch.no_grad()
def validate_checkpoint(model, config, inputs, device):

    model.eval()

    original = model(*inputs)

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "model.pt"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "design_sha256": config.design_sha256
            },
            path
        )

        checkpoint_bytes = path.stat().st_size

        restored = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        assert restored["design_sha256"] == config.design_sha256

        replica, _, _ = build_model_and_loss(ROOT)

        replica.load_state_dict(
            restored["model_state_dict"],
            strict=True
        )

        for name, value in model.state_dict().items():

            assert torch.equal(
                value.cpu(),
                replica.state_dict()[name]
            )

        replica.to(device).eval()

        recreated = replica(*inputs)

        torch.testing.assert_close(
            original,
            recreated,
            atol=1e-5,
            rtol=1e-4
        )

        error = (
            original - recreated
        ).abs().max().item()

    result = {
        "checkpoint_bytes": checkpoint_bytes,
        "parameter_values_preserved": True,
        "max_absolute_logit_error": error,
        "status": "PASS"
    }

    print("\n========== CHECKPOINT RESTORATION ==========")
    print(json.dumps(result, indent=2))

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--report", required=True, type=Path)

    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(device))

    model, criterion, config = build_model_and_loss(ROOT)

    model.to(device)
    criterion.to(device)

    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    training, _ = validate_role(
        args, "training", model, criterion, device
    )

    validation, reference = validate_role(
        args, "validation", model, criterion, device
    )

    train_hashes = {
        row["sha256"]
        for row in training["selected_videos"]
    }

    validation_hashes = {
        row["sha256"]
        for row in validation["selected_videos"]
    }

    assert train_hashes.isdisjoint(validation_hashes)

    equivalence, checkpoint_input = validate_real_equivalence(
        model, reference, device
    )

    checkpoint = validate_checkpoint(
        model, config, checkpoint_input, device
    )

    for name, value in model.state_dict().items():
        assert torch.equal(
            initial_state[name],
            value.cpu()
        )

    report = {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(device),
        "design_sha256": config.design_sha256,
        "training": training,
        "validation": validation,
        "real_video_equivalence": equivalence,
        "checkpoint": checkpoint,
        "optimizer_update_performed": False,
        "model_state_unchanged": True,
        "official_test_accessed": False,
        "status": "PASS"
    }

    data = (
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    ).encode()

    with args.report.open("xb") as handle:
        handle.write(data)

    print("\n========== FINAL SUMMARY ==========")
    print("PASS: real ClipShots training and validation integration.")
    print("PASS: target and frame alignment.")
    print("PASS: complete GPU forward and backward execution.")
    print("PASS: real-video temporal reconstruction.")
    print("PASS: model checkpoint restoration.")
    print("PASS: model parameters unchanged.")
    print("PASS: official test set not accessed.")
    print("SAVED:", args.report)
    print("SHA256:", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()

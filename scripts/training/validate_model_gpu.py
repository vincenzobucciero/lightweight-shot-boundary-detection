"""Full-model CUDA integration and temporal boundary validation."""

import argparse
import hashlib
import json
import os
import socket

from pathlib import Path

import torch

from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows
)

from shot_detection.models.configuration import (
    build_model_and_loss
)


ROOT = Path(__file__).resolve().parents[2]

ATOL = 1e-5
RTOL = 1e-4

SEQUENCE_LENGTHS = (
    1, 70, 131, 132, 256, 263, 400, 1024
)


def make_video(frame_count, device):

    return torch.randint(
        0,
        256,
        (1, frame_count, 3, 36, 64),
        dtype=torch.uint8,
        device=device
    )


def make_window_input(video, window):

    indices = torch.as_tensor(
        window.frame_indices(),
        dtype=torch.int64,
        device=video.device
    )

    mask = indices >= 0

    frames = video.index_select(
        1,
        indices.clamp_min(0)
    )

    frames = frames.masked_fill(
        ~mask[None, :, None, None, None],
        0
    )

    return (
        frames,
        mask.unsqueeze(0),
        indices.unsqueeze(0)
    )


@torch.no_grad()
def validate_equivalence(model, device, spec, frame_count):

    video = make_video(frame_count, device)

    full_mask = torch.ones(
        (1, frame_count),
        dtype=torch.bool,
        device=device
    )

    full_indices = torch.arange(
        frame_count,
        dtype=torch.int64,
        device=device
    ).unsqueeze(0)

    full_logits = model(
        video,
        full_mask,
        full_indices
    )

    stitched = torch.empty_like(full_logits)

    coverage = torch.zeros(
        frame_count,
        dtype=torch.int64,
        device=device
    )

    windows = list(
        iter_windows(frame_count, spec)
    )

    for window in windows:

        frames, mask, indices = make_window_input(
            video,
            window
        )

        assert frames.shape == (1, 256, 3, 36, 64)

        logits = model(
            frames,
            mask,
            indices
        )

        assert logits.shape == (1, 256, 2)

        start = window.local_core_start
        end = window.local_core_end

        global_indices = indices[0, start:end]

        expected_indices = torch.arange(
            window.core_start,
            window.core_end,
            dtype=torch.int64,
            device=device
        )

        assert torch.equal(
            global_indices,
            expected_indices
        )

        assert mask[0, start:end].all()

        stitched[
            0, global_indices
        ] = logits[0, start:end]

        coverage[global_indices] += 1

    assert torch.all(coverage == 1)
    assert torch.isfinite(full_logits).all()
    assert torch.isfinite(stitched).all()

    difference = (
        full_logits - stitched
    ).abs().max().item()

    torch.testing.assert_close(
        stitched,
        full_logits,
        atol=ATOL,
        rtol=RTOL
    )

    result = {
        "frames": frame_count,
        "windows": len(windows),
        "max_absolute_error": difference,
        "complete_unique_core_coverage": True,
        "status": "PASS"
    }

    print(
        f"Frames: {frame_count} | "
        f"Windows: {len(windows)} | "
        f"Max error: {difference:.3e} | PASS"
    )

    return result


@torch.no_grad()
def validate_virtual_input_isolation(model, device, spec):

    video = make_video(70, device)

    window = next(
        iter_windows(70, spec)
    )

    frames, mask, indices = make_window_input(
        video,
        window
    )

    original = model(
        frames,
        mask,
        indices
    )

    altered = frames.masked_fill(
        ~mask[:, :, None, None, None],
        255
    )

    modified = model(
        altered,
        mask,
        indices
    )

    torch.testing.assert_close(
        original[mask],
        modified[mask],
        atol=ATOL,
        rtol=RTOL
    )

    print("PASS: virtual pixels do not affect real logits.")


def validate_backward(model, criterion, device, spec):

    model.train()
    model.zero_grad(set_to_none=True)

    video = make_video(132, device)

    window = next(
        iter_windows(132, spec)
    )

    frames_u8, input_mask, indices = make_window_input(
        video,
        window
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    frames = (
        frames_u8.to(torch.float32)
        .div(255.0)
        .requires_grad_(True)
    )

    core_mask = torch.zeros_like(input_mask)

    core_mask[
        :, window.local_core_start:window.local_core_end
    ] = True

    supervised = (
        input_mask
        & core_mask
        & (indices > 0)
    )

    supervision_mask = (
        supervised.unsqueeze(-1)
        .expand(-1, -1, 2)
        .clone()
    )

    targets = torch.zeros(
        (1, 256, 2),
        dtype=torch.float32,
        device=device
    )

    targets[:, :, 0] = (
        (indices == 10)
        | (indices == 57)
    ).to(torch.float32)

    targets[:, :, 1] = (
        (indices >= 76)
        & (indices <= 95)
    ).to(torch.float32)

    logits = model(
        frames,
        input_mask,
        indices
    )

    assert logits.shape == (1, 256, 2)
    assert torch.isfinite(logits).all()

    loss = criterion(
        logits,
        targets,
        supervision_mask
    )

    assert loss is not None
    assert torch.isfinite(loss)

    loss.backward()

    component_results = {}

    for name in (
        "spatial_encoder",
        "temporal_fusion",
        "temporal_network",
        "classification_head"
    ):

        component = getattr(model, name)

        parameters = [
            p for p in component.parameters()
            if p.requires_grad
        ]

        assert all(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            for p in parameters
        )

        assert any(
            torch.count_nonzero(p.grad).item() > 0
            for p in parameters
        )

        component_results[name] = {
            "finite_gradients": True,
            "nonzero_gradients": True
        }

        print("PASS: finite gradients through", name)

    assert frames.grad is not None
    assert torch.isfinite(frames.grad).all()

    assert torch.count_nonzero(
        frames.grad[~input_mask]
    ).item() == 0

    torch.cuda.synchronize()

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    result = {
        "input_shape": list(frames.shape),
        "output_shape": list(logits.shape),
        "loss": loss.item(),
        "supervised_positions": supervision_mask.sum().item(),
        "maximum_allocated_memory_mib": peak_allocated / 1024**2,
        "maximum_reserved_memory_mib": peak_reserved / 1024**2,
        "component_gradients": component_results,
        "virtual_input_gradients_zero": True,
        "optimizer_update_performed": False,
        "status": "PASS"
    }

    print(json.dumps(result, indent=2))

    print("PASS: virtual input gradients excluded.")
    print("PASS: full-model CUDA backward pass.")

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--report",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(4)

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    torch.backends.cudnn.benchmark = False

    properties = torch.cuda.get_device_properties(device)

    environment = {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "pytorch": torch.__version__,
        "compiled_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": properties.name,
        "compute_capability": list(
            torch.cuda.get_device_capability(device)
        ),
        "total_memory_mib": properties.total_memory / 1024**2
    }

    print("========== GPU EXECUTION ENVIRONMENT ==========")
    print(json.dumps(environment, indent=2))

    print("\n========== VERIFIED MODEL CONSTRUCTION ==========")

    model, criterion, config = build_model_and_loss(ROOT)

    model = model.to(device)
    criterion = criterion.to(device)

    model.eval()

    spec = WindowSpec()

    assert spec.window_size == config.window_size
    assert spec.left_context == config.left_context
    assert spec.core_size == config.core_size
    assert spec.right_context == config.right_context

    print("Trainable parameters:", config.trainable_parameters)
    print("Raw-frame receptive field:", config.raw_frame_receptive_field)

    print("\n========== FULL / CHUNKED CUDA EQUIVALENCE ==========")

    equivalence = [
        validate_equivalence(
            model,
            device,
            spec,
            frame_count
        )
        for frame_count in SEQUENCE_LENGTHS
    ]

    print("\n========== VIRTUAL INPUT ISOLATION ==========")

    validate_virtual_input_isolation(
        model,
        device,
        spec
    )

    print("\n========== OPERATIONAL WINDOW BACKWARD PASS ==========")

    backward = validate_backward(
        model,
        criterion,
        device,
        spec
    )

    report = {
        "environment": environment,
        "architecture_sha256": config.design_sha256,
        "trainable_parameters": config.trainable_parameters,
        "absolute_tolerance": ATOL,
        "relative_tolerance": RTOL,
        "full_chunked_equivalence": equivalence,
        "virtual_input_isolation": True,
        "backward_validation": backward,
        "synthetic_data_only": True,
        "dataset_accessed": False,
        "training_started": False,
        "status": "PASS"
    }

    data = (
        json.dumps(
            report,
            indent=2,
            sort_keys=True
        ) + "\n"
    ).encode("utf-8")

    with args.report.open("xb") as handle:
        handle.write(data)

    print("\n========== FINAL SUMMARY ==========")
    print("Sequence lengths verified:", len(equivalence))
    print("SAVED:", args.report)
    print("SHA256:", hashlib.sha256(data).hexdigest())
    print("PASS: complete model CUDA execution.")
    print("PASS: full/chunked numerical equivalence.")
    print("PASS: unique core reconstruction.")
    print("PASS: forward and backward validation.")
    print("PASS: no optimizer update performed.")


if __name__ == "__main__":
    main()

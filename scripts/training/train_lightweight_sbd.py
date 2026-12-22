"""Reproducible, single-GPU training with restartable epoch membership."""

import argparse
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import tempfile
import time
import uuid

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.models.configuration import build_model_and_loss
from shot_detection.training.experiment import (
    build_epoch_plan, load_training_configuration, require,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_HASHES = {
    "manifests/dataset_manifest.jsonl": "f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00",
    "manifests/development_split_v1.jsonl": "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "manifests/development_window_index_v1.jsonl": "e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316",
    "annotations/train.json": "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0",
}
PAUSE = False


def request_pause(signum, frame):
    global PAUSE
    PAUSE = True


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            name = f.name
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            os.unlink(name)


def write_json(path, data):
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
               + "\n").encode()
    atomic_write(path, lambda f: f.write(payload))


@contextmanager
def locked_run(path, resume):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            require((path / "latest.pt").is_file(), "No checkpoint to resume")
        else:
            require(not any(p.name != ".run.lock" for p in path.iterdir()),
                    "New run directory must be empty")
        yield


def rng_state():
    name, arr, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [name, arr.tolist(), pos, has_gauss, cached],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, arr, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(arr, dtype=np.uint32),
                         pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def initialize_randomness(cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = cfg["deterministic"]


def runtime_signature(args, cfg_sha, architecture_sha):
    for relative, expected in SOURCE_HASHES.items():
        require(sha(args.dataset_root / relative) == expected,
                "Dataset artifact mismatch: " + relative)
    paths = sorted((ROOT / "src/shot_detection").rglob("*.py"))
    paths.append(Path(__file__).resolve())
    return {
        "training_config_sha256": cfg_sha,
        "architecture_sha256": architecture_sha,
        "dataset_artifacts": SOURCE_HASHES,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "python": subprocess.check_output(
            [os.sys.executable, "--version"], text=True).strip(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "ffmpeg": sha(args.ffmpeg),
        "ffprobe": sha(args.ffprobe),
    }


def fresh_metrics():
    return {
        "batches": 0, "optimizer_updates": 0, "skipped_batches": 0,
        "windows": 0, "core_frames": 0, "seconds": 0.0,
        "loss_sum": [0.0, 0.0], "supervised": [0, 0],
        "tp": [0, 0], "fp": [0, 0], "fn": [0, 0],
        "peak_allocated_mib": 0.0, "peak_reserved_mib": 0.0,
    }


def accumulate(metrics, logits, targets, mask, weights):
    with torch.no_grad():
        for channel in range(2):
            valid = mask[..., channel]
            scores = logits[..., channel][valid]
            truth = targets[..., channel][valid].bool()
            count = scores.numel()
            if count == 0:
                continue
            total = F.binary_cross_entropy_with_logits(
                scores, truth.to(scores.dtype),
                pos_weight=weights[channel].to(scores.dtype), reduction="sum"
            ).item()
            require(np.isfinite(total), "Nonfinite supervised loss")
            prediction = scores >= 0
            metrics["loss_sum"][channel] += total
            metrics["supervised"][channel] += count
            metrics["tp"][channel] += int((prediction & truth).sum().item())
            metrics["fp"][channel] += int((prediction & ~truth).sum().item())
            metrics["fn"][channel] += int((~prediction & truth).sum().item())


def summarize(metrics):
    channel_losses = [
        total / count if count else None
        for total, count in zip(metrics["loss_sum"], metrics["supervised"])
    ]
    active = [value for value in channel_losses if value is not None]
    result = dict(metrics)
    result["weighted_loss"] = sum(active) / len(active) if active else None
    result["channel_losses"] = channel_losses
    result["frame_f1_at_0_5"] = [
        (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None
        for tp, fp, fn in zip(metrics["tp"], metrics["fp"], metrics["fn"])
    ]
    result["core_frames_per_second"] = (
        metrics["core_frames"] / metrics["seconds"]
        if metrics["seconds"] else None
    )
    return result


def make_dataset(args, cfg, role, epoch=0):
    d = cfg["dataset"]
    training = role == "training"
    return ClipShotsWindowDataset(
        dataset_root=args.dataset_root, role=role,
        mode=d["training_mode"] if training else "exhaustive",
        seed=cfg["seed"], epoch=epoch,
        budget=d["training_window_budget"] if training else None,
        validate_full_stream=d.get("training_validate_full_stream", True)
        if training else True,
        ffmpeg=str(args.ffmpeg), ffprobe=str(args.ffprobe),
    )


def process_batch(batch, model, criterion, optimizer, cfg, metrics, role, start):
    training = role == "training"
    require(batch.role == role, "Unexpected batch role")
    frames, targets, mask, inputs, indices = [
        torch.from_numpy(value).to("cuda")
        for value in (batch.frames, batch.targets, batch.supervision_mask,
                      batch.input_mask, batch.frame_indices)
    ]
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        logits = model(frames, inputs, indices)
        loss = criterion(logits, targets, mask)
        if loss is not None:
            require(bool(torch.isfinite(loss).item()), "Nonfinite batch loss")
        # Validate/accumulate diagnostics before updating parameters.
        accumulate(metrics, logits.detach(), targets, mask,
                   criterion.positive_weights)
        if training and loss is not None:
            loss.backward()
            max_norm = cfg["gradient_clip_norm"]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float("inf") if max_norm is None else max_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()
            metrics["optimizer_updates"] += 1
        if loss is None:
            metrics["skipped_batches"] += 1
    torch.cuda.synchronize()
    metrics["batches"] += 1
    metrics["windows"] += batch.batch_size
    metrics["core_frames"] += int(np.count_nonzero(batch.core_mask))
    metrics["seconds"] += time.perf_counter() - start
    metrics["peak_allocated_mib"] = max(metrics["peak_allocated_mib"],
                                       torch.cuda.max_memory_allocated() / 2**20)
    metrics["peak_reserved_mib"] = max(metrics["peak_reserved_mib"],
                                      torch.cuda.max_memory_reserved() / 2**20)
    return None if loss is None else float(loss.detach().item())


def run_training(args, cfg, cfg_sha):
    require(torch.cuda.is_available(), "CUDA unavailable; use a GPU node")
    require(torch.cuda.device_count() == 1, "Exactly one visible GPU required")
    if cfg["deterministic"]:
        require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"),
                "Set CUBLAS_WORKSPACE_CONFIG before starting Python")
    initialize_randomness(cfg)
    model, criterion, architecture = build_model_and_loss(ROOT)
    if "loss" in cfg:
        with torch.no_grad():
            criterion.positive_weights.copy_(
                torch.tensor(
                    cfg["loss"]["positive_weights"],
                    dtype=criterion.positive_weights.dtype
                )
            )

    model = model.to("cuda")
    criterion = criterion.to("cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["optimizer"]["learning_rate"],
        weight_decay=cfg["optimizer"]["weight_decay"], foreach=False,
    )
    if cfg["scheduler"]["name"] == "constant":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"],
            eta_min=cfg["scheduler"]["minimum_learning_rate"],
        )
    signature = runtime_signature(args, cfg_sha, architecture.design_sha256)
    d = cfg["dataset"]
    val_dataset = make_dataset(args, cfg, "validation")
    val_plan = build_epoch_plan(val_dataset, d["validation_video_keys"],
                                cfg["seed"], 0, False)
    train_dataset = None
    if d["training_mode"] == "exhaustive":
        train_dataset = make_dataset(args, cfg, "training")

    run = args.run_dir
    latest = run / "latest.pt"
    progress = {
        "epoch": 0, "cursor": 0, "plan_sha": None,
        "global_batches": 0, "global_updates": 0,
        "training": fresh_metrics(), "history": [],
    }

    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        require(state["schema_version"] == 1 and state["signature"] == signature,
                "Checkpoint runtime/configuration/data signature mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        progress = state["progress"]
        restore_rng(state["rng"])
        del state
    else:
        metadata = {
            "signature": signature, "configuration": cfg,
            "git_head": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "validation_plan_sha256": val_plan.sha256,
            "validation_windows": val_plan.window_count,
            "created_unix": time.time(),
        }
        write_json(run / "run_metadata.json", metadata)

    invocation = uuid.uuid4().hex

    def event(kind, **fields):
        record = {"event": kind, "invocation": invocation,
                  "time_unix": time.time(),
                  "job_id": os.environ.get("SLURM_JOB_ID"),
                  **fields}
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        with (run / "events.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def save(epoch_snapshot=False):
        state = {
            "schema_version": 1, "signature": signature,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "progress": progress,
            "rng": rng_state(),
        }
        atomic_write(latest, lambda f: torch.save(state, f))
        if epoch_snapshot:
            atomic_write(run / ("epoch_%04d.pt" % progress["epoch"]),
                         lambda f: torch.save(state, f))
        write_json(run / "history.json", progress["history"])

    # Repair the history projection if a previous process ended after
    # committing latest.pt but before writing history.json.
    write_json(run / "history.json", progress["history"])
    event("start", resume=args.resume, epoch=progress["epoch"] + 1,
          cursor=progress["cursor"], global_batches=progress["global_batches"])
    invocation_batches = 0

    def pause_now():
        return PAUSE or (args.stop_after_batches is not None
                         and invocation_batches >= args.stop_after_batches)

    def paused():
        save()
        event("paused", epoch=progress["epoch"] + 1,
              cursor=progress["cursor"], global_batches=progress["global_batches"],
              global_updates=progress["global_updates"])

    while progress["epoch"] < cfg["epochs"]:
        epoch = progress["epoch"]
        dataset = train_dataset if train_dataset is not None else make_dataset(
            args, cfg, "training", epoch)
        plan = build_epoch_plan(dataset, d["training_video_keys"],
                                cfg["seed"], epoch, d["shuffle_training_videos"])
        require(set(plan.video_keys).isdisjoint(val_plan.video_keys),
                "Training and validation membership overlap")
        if progress["plan_sha"] is None:
            progress["plan_sha"] = plan.sha256
        require(progress["plan_sha"] == plan.sha256, "Epoch plan changed")
        cursor = progress["cursor"]
        require(0 <= cursor <= plan.window_count and
                (cursor == plan.window_count or cursor % cfg["batch_size"] == 0)
                and cursor == progress["training"]["windows"],
                "Checkpoint cursor inconsistent with batch boundaries")
        event("epoch_start", epoch=epoch + 1, cursor=cursor,
              train_windows=plan.window_count, validation_windows=val_plan.window_count,
              membership_sha256=plan.sha256, learning_rate=optimizer.param_groups[0]["lr"])
        if pause_now():
            paused()
            return
        model.train()
        torch.cuda.reset_peak_memory_stats()
        with closing(plan.samples(cursor)) as samples, closing(
                iter_batches(samples, cfg["batch_size"])) as batches:
            while True:
                start = time.perf_counter()
                batch = next(batches, None)
                if batch is None:
                    break
                m = progress["training"]
                loss = process_batch(batch, model, criterion, optimizer,
                                     cfg, m, "training", start)
                progress["cursor"] += batch.batch_size
                progress["global_batches"] += 1
                if loss is not None:
                    progress["global_updates"] += 1
                invocation_batches += 1
                if progress["global_batches"] % cfg["logging"]["every_batches"] == 0:
                    event("train_batch", epoch=epoch + 1,
                          global_batch=progress["global_batches"],
                          global_updates=progress["global_updates"],
                          cursor=progress["cursor"], loss=loss)
                if pause_now():
                    paused()
                    return
                if progress["global_batches"] % cfg["checkpoint"]["every_batches"] == 0:
                    save()
        require(progress["cursor"] == plan.window_count, "Incomplete training epoch")
        require(progress["training"]["optimizer_updates"] > 0,
                "Epoch has no optimizer updates")
        save()  # A validation interruption never repeats trained batches.

        model.eval()
        # Clear training gradients before measuring validation allocation.
        optimizer.zero_grad(set_to_none=True)
        val_metrics = fresh_metrics()
        torch.cuda.reset_peak_memory_stats()
        with closing(val_plan.samples()) as samples, closing(
                iter_batches(samples, cfg["batch_size"])) as batches:
            while True:
                if PAUSE:
                    paused()
                    return
                start = time.perf_counter()
                batch = next(batches, None)
                if batch is None:
                    break
                process_batch(batch, model, criterion, optimizer, cfg,
                              val_metrics, "validation", start)

        require(val_metrics["windows"] == val_plan.window_count,
                "Incomplete validation epoch")
        require(sum(val_metrics["supervised"]) > 0, "No validation supervision")
        record = {
            "epoch": epoch + 1, "membership_sha256": plan.sha256,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "global_updates": progress["global_updates"],
            "training": summarize(progress["training"]),
            "validation": summarize(val_metrics),
        }
        scheduler.step()
        progress["history"].append(record)
        progress["epoch"] += 1
        progress["cursor"] = 0
        progress["plan_sha"] = None
        progress["training"] = fresh_metrics()
        save(epoch_snapshot=cfg["checkpoint"]["save_every_epoch"])
        event("epoch_complete", **record)

    event("complete", epochs=progress["epoch"],
          global_batches=progress["global_batches"],
          global_updates=progress["global_updates"])
    print("PASS: training workflow completed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-batches", type=int)
    parser.add_argument("--allow-full-training", action="store_true")
    args = parser.parse_args()
    cfg, cfg_sha = load_training_configuration(args.config)
    require(cfg["experiment_type"] != "full" or args.allow_full_training,
            "Full training requires explicit authorization")
    require(args.stop_after_batches is None or args.stop_after_batches > 0,
            "Batch limit must be positive")
    require(args.ffmpeg.is_file() and args.ffprobe.is_file(),
            "FFmpeg and FFprobe must be existing executable paths")
    args.run_dir = args.run_dir.resolve()
    args.dataset_root = args.dataset_root.resolve()
    for signum in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(signum, request_pause)
    with locked_run(args.run_dir, args.resume):
        run_training(args, cfg, cfg_sha)


if __name__ == "__main__":
    main()

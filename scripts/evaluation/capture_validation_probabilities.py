"""Decode the complete development validation split once for both checkpoints."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.models.configuration import build_model_and_loss
from shot_detection.training.experiment import build_epoch_plan, require
from shot_detection.evaluation.event_metrics import reference_events

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "configs/model/transition_postprocessing_v1.json"
CALIBRATION = ROOT / "configs/evaluation/validation_event_calibration_v1.json"
TRAINING = ROOT / "configs/training/full_24h_v1.json"
RUN = ROOT / "logs/training/full_24h_v1"
OUTPUT = ROOT / "logs/evaluation/full_24h_v1_validation"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--ffmpeg", required=True, type=Path)
    parser.add_argument("--ffprobe", required=True, type=Path)
    args = parser.parse_args()
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Exactly one visible CUDA device required")
    require(not OUTPUT.exists(), "Capture output already exists; preserve or rename it before retry")
    cfg = json.loads(CALIBRATION.read_text())
    require(cfg["scope"] == "validation_only" and cfg["checkpoint_epochs"] == [6, 8]
            and not cfg["official_test_access"], "Unexpected calibration scope")
    require(sha(DESIGN) == cfg["postprocessing_design_sha256"], "Design checksum mismatch")
    training = json.loads(TRAINING.read_text())
    metadata = json.loads((RUN / "run_metadata.json").read_text())
    signature = metadata["signature"]
    require(training == metadata["configuration"]
            and sha(TRAINING) == signature["training_config_sha256"],
            "Training configuration mismatch")
    require(training["epochs"] == 8 and training["dataset"]["validation_video_keys"] is None,
            "Unexpected training run")
    allowed_sources = {"manifests/dataset_manifest.jsonl",
                       "manifests/development_split_v1.jsonl",
                       "manifests/development_window_index_v1.jsonl",
                       "annotations/train.json"}
    require(set(signature["dataset_artifacts"]) == allowed_sources, "Unexpected source artifacts")
    for relative, expected in signature["dataset_artifacts"].items():
        require(sha(args.dataset_root / relative) == expected, "Source mismatch: " + relative)
    for relative, expected in signature["code_sha256"].items():
        require(sha(ROOT / relative) == expected, "Training code mismatch: " + relative)
    require(sha(args.ffmpeg) == signature["ffmpeg"] and sha(args.ffprobe) == signature["ffprobe"],
            "Decoder binary mismatch")
    require(str(torch.__version__) == signature["torch"] and np.__version__ == signature["numpy"]
            and cv2.__version__ == signature["opencv"]
            and torch.version.cuda == signature["cuda_build"]
            and torch.backends.cudnn.version() == signature["cudnn"], "Runtime version mismatch")
    torch.use_deterministic_algorithms(training["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = training["deterministic"]
    torch.manual_seed(training["seed"])

    models = {}
    checkpoints = {}
    for epoch in cfg["checkpoint_epochs"]:
        path = RUN / ("epoch_%04d.pt" % epoch)
        checkpoint_sha = sha(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["schema_version"] == 1 and state["signature"] == signature,
                "Checkpoint provenance mismatch")
        require(state["progress"]["epoch"] == epoch
                and state["progress"]["global_updates"] == epoch * 10170
                and state["progress"]["cursor"] == 0, "Not a complete epoch snapshot")
        model, _, architecture = build_model_and_loss(ROOT)
        require(architecture.design_sha256 == signature["architecture_sha256"],
                "Architecture mismatch")
        model.load_state_dict(state["model"], strict=True)
        models[epoch] = model.to("cuda").eval()
        checkpoints[str(epoch)] = {"path": str(path.relative_to(ROOT)), "sha256": checkpoint_sha}
        del state
    ds = ClipShotsWindowDataset(dataset_root=args.dataset_root, role="validation",
                                mode="exhaustive", seed=training["seed"],
                                validate_full_stream=True, ffmpeg=str(args.ffmpeg),
                                ffprobe=str(args.ffprobe))
    plan = build_epoch_plan(ds, None, training["seed"], 0, False)
    require(len(plan.video_keys) == 364 and plan.window_count == 18049
            and plan.sha256 == metadata["validation_plan_sha256"], "Validation membership mismatch")
    index = []
    video_ids = {}
    coverage = {}
    arrays = {epoch: {} for epoch in models}
    for i, key in enumerate(plan.video_keys):
        record = ds.records[key]
        require(key[0] == "train", "Unexpected validation source")
        n = record["decoded_frames"]
        refs, invalid = reference_events(ds.annotations[key[1]]["transitions"], n)
        video_id = "v%04d" % i
        video_ids[key] = video_id
        index.append({"id": video_id, "source_split": key[0], "filename": key[1],
                      "frame_count": n, "references": refs, "invalid_references": invalid})
        coverage[video_id] = np.zeros(n, dtype=bool)
        for epoch in models:
            arrays[epoch][video_id] = np.empty((n, 2), dtype=np.float32)
    require(sum(v["frame_count"] for v in index) == 2341034, "Unexpected frame inventory")
    require(sum(len(v["references"]) for v in index) == 14811
            and sum(v["invalid_references"] for v in index) == 1,
            "Reference inventory differs from target audit")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    print("PASS: checkpoint signatures and validation inventory", flush=True)
    start = time.perf_counter()
    windows = 0
    with torch.inference_mode(), closing(plan.samples()) as samples, closing(
            iter_batches(samples, training["batch_size"])) as batches:
        for batch in batches:
            require(batch.role == "validation", "Non-validation batch")
            frames, mask, indices = [torch.from_numpy(a).to("cuda") for a in
                                     (batch.frames, batch.input_mask, batch.frame_indices)]
            results = {}
            for epoch, model in models.items():
                logits = model(frames, mask, indices)
                require(tuple(logits.shape) == (batch.batch_size, 256, 2), "Unexpected logits")
                require(bool(torch.isfinite(logits).all().item()), "Nonfinite logits")
                results[epoch] = logits.sigmoid().cpu().numpy()
            for i, identity in enumerate(batch.identities):
                video_id = video_ids[tuple(identity[:2])]
                local = batch.core_mask[i]
                global_indices = batch.frame_indices[i][local]
                require(len(global_indices) > 0 and np.array_equal(
                    global_indices, np.arange(identity[2], identity[2] + len(global_indices))),
                    "Noncontiguous core")
                seen = coverage[video_id]
                require(global_indices[0] >= 0 and global_indices[-1] < len(seen)
                        and not seen[global_indices].any() and batch.input_mask[i][local].all(),
                        "Invalid/duplicate core coverage")
                for epoch, result in results.items():
                    arrays[epoch][video_id][global_indices] = result[i][local]
                seen[global_indices] = True
            windows += batch.batch_size
            if windows % (training["batch_size"] * 100) == 0:
                print("Validation windows:", windows, "/", plan.window_count,
                      "| seconds:", round(time.perf_counter() - start, 1), flush=True)
    require(windows == plan.window_count and all(a.all() for a in coverage.values()),
            "Incomplete stitched probabilities")
    artifacts = {}
    for epoch, values in arrays.items():
        name = "epoch_%04d_probabilities.npz" % epoch
        tmp = OUTPUT / (name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez(handle, **values)
        os.replace(tmp, OUTPUT / name)
        artifacts[name] = sha(OUTPUT / name)
    write_json(OUTPUT / "video_index.json", index)
    artifacts["video_index.json"] = sha(OUTPUT / "video_index.json")
    write_json(OUTPUT / "capture_metadata.json", {
        "status": "PASS", "scope": "validation_only", "official_test_access": False,
        "videos": len(index), "frames": sum(v["frame_count"] for v in index),
        "windows": windows, "validation_plan_sha256": plan.sha256,
        "calibration_config_sha256": sha(CALIBRATION), "checkpoints": checkpoints,
        "training_signature": signature, "artifacts": artifacts,
        "gpu": torch.cuda.get_device_name(0), "job_id": os.environ.get("SLURM_JOB_ID"),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })
    print("PASS: complete validation probabilities saved for both checkpoints", flush=True)
    print("Output:", OUTPUT, flush=True)


if __name__ == "__main__":
    main()

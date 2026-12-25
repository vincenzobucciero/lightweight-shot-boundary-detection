"""Fixed-setting prediction capture and common evaluation; official test requires explicit authorization."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from calibrate_baselines import (
    ROOT, PySceneBaseline, TransNetBaseline, require, sha, verified, read_json,
    write_json, validation_inventory, event_summary, CAPTURE, EVIDENCE,
)
from shot_detection.evaluation.event_metrics import HARD, GRADUAL, counts, typed_counts, reference_events
from shot_detection.inference.postprocessing import decode_events

FREEZE_COMMIT = "a81c70b78fea65776393a67700dd4e390d3ade75"
FROZEN = "configs/evaluation/common_benchmark_v1.json"
RUNNER = "scripts/evaluation/run_common_benchmark.py"
BASE = ROOT / "logs/evaluation/common_benchmark_v1"
METHODS = ("B01", "B02", "M01")
TEST_ANNOTATIONS_SHA256 = "8fc882eef50ef769ce210ae7e2d0de51fc1a9b6348ec487df5b573815c5dee76"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def tracked_at(commit, relative):
    require((ROOT / relative).read_bytes() == git("show", commit + ":" + relative),
            "Git-pinned artifact differs: " + relative)


def check_ref(ref):
    path = (ROOT / ref["path"]).resolve()
    require(ROOT in path.parents, "Unsafe artifact path")
    verified(path, ref["sha256"])
    return path


def verify_freeze():
    tracked_at(FREEZE_COMMIT, FROZEN)
    cfg = read_json(ROOT / FROZEN)
    require(cfg["schema_version"] == 1 and cfg["status"] == "frozen_before_official_test"
            and cfg["official_test_access"] is False
            and cfg["official_test_authorized"] is False
            and cfg["official_test_expected_videos"] == 500, "Invalid freeze")
    require(cfg["protocol"]["matching"] == "maximum_cardinality_one_to_one_inclusive_overlap"
            and cfg["protocol"]["interval_convention"] == "zero_based_closed"
            and cfg["protocol"]["invalid_reference_policy"] == "exclude_invalid_geometry_count_all_predictions"
            and cfg["protocol"]["primary_selection_metric"] == "mean_of_hard_and_gradual_event_f1",
            "Protocol mismatch")
    for group in ("implementation_sha256", "environment_evidence_sha256"):
        for relative, expected in cfg[group].items():
            verified(ROOT / relative, expected)
    check_ref(cfg["baseline_calibration"])
    meta = read_json(check_ref(cfg["validation_inventory"]["capture_metadata"]))
    check_ref(cfg["runtime_validation"])
    for method in METHODS:
        check_ref(cfg["methods"][method]["selection_evidence"])
    model = cfg["methods"]["M01"]
    descriptor = read_json(check_ref(model["trained_descriptor"]))
    check_ref(model["checkpoint"])
    require(descriptor["model"]["checkpoint"] == model["checkpoint"]
            and descriptor["model"]["epoch"] == model["selected_epoch"] == 8,
            "Checkpoint descriptor mismatch")
    verify_config_values(cfg)
    return cfg, meta


def verify_config_values(cfg):
    require(cfg["methods"]["B01"]["selected_threshold"] == 35.0
            and cfg["methods"]["B02"]["selected_threshold"] == .2,
            "Baseline thresholds changed")
    m = cfg["methods"]["M01"]
    require((m["hard_threshold"], m["gradual_threshold"], m["maximum_merge_gap"]) == (.9, .7, 2),
            "M01 settings changed")


def authorize(scope, authorization_file, frozen_sha, head):
    if scope == "validation_smoke":
        require(authorization_file is None, "Smoke scope does not use authorization")
        return None
    require(authorization_file is not None, "Official test is not authorized")
    # Authorization must be supplied separately after smoke validation.
    auth = read_json(authorization_file)
    require(auth.get("official_test_authorized") is True
            and auth.get("instructor_prerequisite_confirmed") is True
            and auth.get("frozen_config_sha256") == frozen_sha
            and auth.get("runner_commit") == head
            and isinstance(auth.get("authorization_note"), str)
            and bool(auth["authorization_note"].strip()), "Invalid authorization")
    smoke = read_json(BASE / "validation_smoke/summary/summary.json")
    require(smoke["status"] == "PASS" and smoke["scope"] == "validation_smoke"
            and smoke["official_test_access"] is False
            and smoke["frozen_config_sha256"] == frozen_sha
            and set(smoke["runs"]) == set(METHODS)
            and all(r["runner_sha256"] == sha(ROOT/RUNNER) and r["status"] == "PASS"
                    for r in smoke["runs"].values()), "Matching validation smoke gate required")
    tracked_at(head, RUNNER)
    require(not git("status", "--porcelain", "--untracked-files=no").strip(),
            "Tracked modifications present during official evaluation")
    return sha(authorization_file)


def inventory(scope, root, cfg):
    if scope == "validation_smoke":
        videos, _ = validation_inventory(root)
        # Predeclared rule: shortest video per category, with >=132 frames
        # for the positive examples to exercise multiple temporal windows.
        ordered = sorted(videos, key=lambda v: (v["frame_count"], v["filename"]))
        chosen = []
        rules = [
            lambda v: not v["references"],
            lambda v: v["frame_count"] >= 132 and any(e["type"] == HARD for e in v["references"]),
            lambda v: v["frame_count"] >= 132 and any(e["type"] == GRADUAL for e in v["references"]),
        ]
        for rule in rules:
            valid = [v for v in ordered if rule(v) and v["id"] not in {x["id"] for x in chosen}]
            require(valid, "Smoke category has no distinct candidate")
            chosen.append(valid[0])
        return chosen
    # Called only after authorize(). No test labels used for prediction.
    split = root / "manifests/development_split_v1.jsonl"
    verified(split, cfg["development_artifact_sha256"]["manifests/development_split_v1.jsonl"])
    rows = [json.loads(line) for line in split.read_text().splitlines() if line.strip()]
    records = sorted((r for r in rows if r["role"] == "test"), key=lambda r: r["filename"])
    require(len(records) == len({r["filename"] for r in records}) == 500
            and sum(r["decoded_frames"] for r in records) == 3241806,
            "Official inventory differs from acquisition audit")
    videos = []
    for i, record in enumerate(records):
        require(record["source_split"] == "test", "Non-test source in official inventory")
        path = (root / record["relative_path"]).resolve()
        require(root.resolve() in path.parents and path.is_file(), "Missing or unsafe test video: " + str(path))
        videos.append({"id": "t%04d" % i, "filename": record["filename"], "source_split": "test",
                       "path": path, "frame_count": record["decoded_frames"],
                       "content_sha256": record["sha256"]})
    return videos


def public_inventory(videos):
    return [{k: v[k] for k in ("id", "filename", "source_split", "frame_count", "content_sha256")}
            for v in videos]


def coordinates(events):
    return [(e["type"], e["begin"], e["end"]) for e in events]


def validate_events(events, frame_count):
    for e in events:
        a, b = e["begin"], e["end"]
        require(type(a) is int and type(b) is int and 0 <= a < b < frame_count,
                "Invalid predicted interval")
        require(e["type"] == (HARD if b-a == 1 else GRADUAL), "Invalid predicted type")
    require(all(a["end"] <= b["begin"] for a, b in zip(events, events[1:])),
            "Predictions unsorted or overlap in interior")


class Lightweight:
    def __init__(self, cfg, meta, ffmpeg, ffprobe):
        import cv2
        import torch
        from shot_detection.models.configuration import build_model_and_loss
        from shot_detection.data.pipeline import iter_video_samples
        self.torch, self.samples = torch, iter_video_samples
        self.ffmpeg, self.ffprobe = ffmpeg, ffprobe
        self.cfg = cfg
        signature = meta["training_signature"]
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                "Exactly one GPU required")
        require(str(torch.__version__) == signature["torch"] and np.__version__ == signature["numpy"]
                and cv2.__version__ == signature["opencv"]
                and torch.version.cuda == signature["cuda_build"]
                and torch.backends.cudnn.version() == signature["cudnn"], "M01 runtime differs")
        for relative, expected in signature["code_sha256"].items():
            verified(ROOT / relative, expected)
        training_path = ROOT / "configs/training/full_24h_v1.json"
        verified(training_path, signature["training_config_sha256"])
        training = read_json(training_path)
        require(training["batch_size"] == 16, "Unexpected batch size")
        self.batch_size = training["batch_size"]
        torch.use_deterministic_algorithms(training["deterministic"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = training["deterministic"]
        torch.manual_seed(training["seed"])
        state = torch.load(check_ref(cfg["checkpoint"]), map_location="cpu", weights_only=True)
        require(state["schema_version"] == 1 and state["signature"] == signature
                and state["progress"]["epoch"] == 8
                and state["progress"]["global_updates"] == 81360
                and state["progress"]["cursor"] == 0, "Checkpoint provenance mismatch")
        net, _, arch = build_model_and_loss(ROOT)
        require(arch.design_sha256 == signature["architecture_sha256"], "Architecture mismatch")
        net.load_state_dict(state["model"], strict=True)
        self.model = net.to("cuda").eval()
        require(sum(p.numel() for p in self.model.parameters() if p.requires_grad) == 183474,
                "Unexpected parameter count")
        del state
        self.provenance = {"torch": str(torch.__version__), "numpy": np.__version__,
                           "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0),
                           "checkpoint": cfg["checkpoint"]}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def capture(self, video):
        torch = self.torch
        n = video["frame_count"]
        arrays = np.empty((n, 2), dtype=np.float32)
        seen = np.zeros(n, dtype=bool)
        group = []

        def consume(items):
            frames = np.ascontiguousarray(np.stack([s.frames.transpose(0, 3, 1, 2) for s in items]))
            masks = np.stack([s.input_mask for s in items])
            indices = np.stack([s.frame_indices for s in items])
            require(frames.shape[1:] == (256, 3, 36, 64) and frames.dtype == np.uint8
                    and masks.dtype == np.bool_ and indices.dtype == np.int64,
                    "Unexpected inference tensors")
            logits = self.model(*(torch.from_numpy(a).to("cuda") for a in (frames, masks, indices)))
            require(tuple(logits.shape) == (len(items), 256, 2)
                    and bool(torch.isfinite(logits).all().item()), "Invalid logits")
            probs = logits.sigmoid().cpu().numpy()
            for item, p in zip(items, probs):
                core = item.core_mask
                idx = item.frame_indices[core]
                require(len(idx) > 0 and np.array_equal(idx, np.arange(item.window.core_start, item.window.core_end))
                        and idx[0] >= 0 and idx[-1] < n and item.input_mask[core].all()
                        and not seen[idx].any(), "Invalid/duplicate core coverage")
                arrays[idx] = p[core]
                seen[idx] = True

        # No real annotation or label is passed into preprocessing during inference.
        # The existing pipeline produces dummy empty-interval targets, which are ignored.
        with torch.inference_mode(), closing(self.samples(
                path=video["path"], frame_count=n, intervals=[],
                supervision="reference_based", validate_full_stream=True,
                ffmpeg=self.ffmpeg, ffprobe=self.ffprobe)) as it:
            for sample in it:
                group.append(sample)
                if len(group) == self.batch_size:
                    consume(group)
                    group.clear()
            if group:
                consume(group)
        require(seen.all(), "Incomplete stitched probabilities")
        return arrays, None

    def events(self, scores, threshold=None):
        return decode_events(scores, self.cfg["hard_threshold"], self.cfg["gradual_threshold"],
                             self.cfg["maximum_merge_gap"])


def smoke_reference(method, cfg, meta):
    if method == "M01":
        score_path = CAPTURE / "epoch_0008_probabilities.npz"
        verified(score_path, meta["artifacts"][score_path.name])
        sel = read_json(EVIDENCE / "selection.json")
        pred_path = CAPTURE / "calibration/selected_per_video.jsonl"
        verified(pred_path, sel["predictions_sha256"])
    else:
        directory = ROOT / "logs/evaluation/baseline_validation_v1" / method
        sel = read_json(check_ref(cfg["methods"][method]["selection_evidence"]))
        score_path = directory / "scores.npz"
        pred_path = directory / "selected_per_video.jsonl"
        verified(score_path, sel["artifacts"][score_path.name])
        verified(pred_path, sel["artifacts"][pred_path.name])
    rows = [json.loads(line) for line in pred_path.read_text().splitlines()]
    require(len(rows) == len({r["id"] for r in rows}) == 364, "Invalid smoke reference")
    return np.load(score_path, allow_pickle=False), {r["id"]: r for r in rows}


def gpu_memory(model):
    if isinstance(model, Lightweight):
        return {"allocator_peak_mib": model.torch.cuda.max_memory_allocated() / 2**20,
                "reserved_peak_mib": model.torch.cuda.max_memory_reserved() / 2**20}
    if isinstance(model, TransNetBaseline):
        try:
            return {"allocator_peak_mib": model.tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20}
        except (ValueError, RuntimeError) as exc:
            return {"allocator_peak_mib": None, "unavailable_reason": str(exc)}
    return {}


def run_method(args, cfg, meta, videos, auth_sha, head):
    method = args.method
    d = BASE / args.scope / method
    require(not d.exists(), "Output exists; preserve evidence before retry: " + str(d))
    require(args.ffmpeg and args.ffprobe, "Decoder paths required")
    verified(args.ffmpeg, meta["training_signature"]["ffmpeg"])
    verified(args.ffprobe, meta["training_signature"]["ffprobe"])
    m = cfg["methods"][method]
    start = time.perf_counter()
    if method == "M01":
        model = Lightweight(m, meta, args.ffmpeg, args.ffprobe)
    elif method == "B01":
        model = PySceneBaseline(m["implementation"], args.ffmpeg, args.ffprobe)
    else:
        model = TransNetBaseline(m["implementation"], args.ffmpeg)
    if method != "M01":
        expected = m["provenance"]
        require(all(model.provenance[k] == v for k,v in expected.items() if k != "gpu"),
                "Baseline provenance mismatch")
        require(np.__version__ == read_json(check_ref(m["selection_evidence"]))["numpy"],
                "Baseline NumPy mismatch")
    load_secs = time.perf_counter() - start
    archive = references = None
    if args.scope == "validation_smoke":
        archive, references = smoke_reference(method, cfg, meta)
    d.mkdir(parents=True, exist_ok=False)
    write_json(d/"inventory.json", public_inventory(videos))
    nframes = 0
    elapsed = 0.0
    try:
        with (d/"predictions.jsonl").open("x") as handle:
            for i, video in enumerate(videos, 1):
                verified(video["path"], video["content_sha256"])
                t = time.perf_counter()
                scores, _ = model.capture(video)
                events = model.events(scores, m.get("selected_threshold"))
                inference = time.perf_counter() - t
                validate_events(events, video["frame_count"])
                require(len(scores) == video["frame_count"] and np.isfinite(scores).all(),
                        "Invalid score coverage")
                if archive is not None:
                    previous = archive[video["id"]]
                    require(previous.shape == scores.shape, "Smoke score shape mismatch")
                    error = float(np.max(np.abs(previous - scores)))
                    require(np.array_equal(scores, previous) if method == "B01" else
                            np.allclose(scores, previous, rtol=1e-4, atol=5e-5),
                            "Smoke probability/score replay mismatch: " + str(error))
                    require(coordinates(events) == coordinates(references[video["id"]]["predictions"]),
                            "Smoke selected event replay mismatch")
                else:
                    error = None
                row = {"id": video["id"], "filename": video["filename"],
                       "frame_count": video["frame_count"], "predictions": events,
                       "inference_seconds": inference, "smoke_max_score_error": error}
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                nframes += len(scores)
                elapsed += inference
                print("%s %d/%d %s frames=%d events=%d seconds=%.3f" %
                      (method, i, len(videos), video["filename"], len(scores), len(events), inference), flush=True)
    finally:
        if archive is not None:
            archive.close()
    write_json(d/"completion.json", {
        "status": "PASS", "scope": args.scope, "method": method,
        "official_test_access": args.scope == "official_test",
        "authorization_sha256": auth_sha, "runner_commit": head,
        "runner_sha256": sha(ROOT/RUNNER), "frozen_config_sha256": sha(ROOT/FROZEN),
        "job_id": os.environ.get("SLURM_JOB_ID"), "provenance": model.provenance,
        "videos": len(videos), "frames": nframes, "model_and_preflight_seconds": load_secs,
        "inference_seconds": elapsed, "frames_per_second": nframes / elapsed,
        "python_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "child_peak_rss_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        "gpu_memory": gpu_memory(model),
        "inventory_sha256": sha(d/"inventory.json"), "predictions_sha256": sha(d/"predictions.jsonl"),
        "timing_note": "Includes decoding, inference and selected event conversion; excludes hashes, model loading and evaluation. Not a controlled Phase 15 benchmark."
    })
    print("PASS:", method, args.scope, "complete", flush=True)


def summarize(args, cfg, videos, auth_sha, head):
    base = BASE / args.scope
    out = base / "summary"
    require(not out.exists(), "Summary already exists")
    all_predictions = {}
    completion = {}
    # Do not load test labels until all methods have complete, matching predictions.
    for method in METHODS:
        d = base / method
        m = read_json(d/"completion.json")
        require(m["status"] == "PASS" and m["scope"] == args.scope and m["method"] == method
                and m["official_test_access"] == (args.scope == "official_test")
                and m["authorization_sha256"] == auth_sha and m["runner_commit"] == head
                and m["runner_sha256"] == sha(ROOT/RUNNER)
                and m["frozen_config_sha256"] == sha(ROOT/FROZEN)
                and m["videos"] == len(videos)
                and m["frames"] == sum(v["frame_count"] for v in videos),
                "Inconsistent run completion: " + method)
        verified(d/"inventory.json", m["inventory_sha256"])
        verified(d/"predictions.jsonl", m["predictions_sha256"])
        require(read_json(d/"inventory.json") == public_inventory(videos), "Inventory mismatch")
        rows = [json.loads(line) for line in (d/"predictions.jsonl").read_text().splitlines()]
        require(len(rows) == len(videos), "Prediction membership mismatch")
        for row, v in zip(rows, videos):
            require((row["id"], row["filename"], row["frame_count"]) ==
                    (v["id"], v["filename"], v["frame_count"]), "Prediction identity mismatch")
            validate_events(row["predictions"], v["frame_count"])
        all_predictions[method], completion[method] = rows, m
    if args.scope == "official_test":
        labels_path = args.dataset_root / "annotations/test.json"
        verified(labels_path, TEST_ANNOTATIONS_SHA256)
        labels = read_json(labels_path)
        require(set(labels) == {v["filename"] for v in videos}, "Test annotation membership differs")
        for v in videos:
            v["references"], v["invalid_references"] = reference_events(
                labels[v["filename"]]["transitions"], v["frame_count"])
        require(sum(len(v["references"]) for v in videos) == 7204
                and sum(v["invalid_references"] for v in videos) == 5,
                "Test reference inventory differs from Phase 04 audit")
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for method in METHODS:
        totals = np.zeros((3, 3), dtype=np.int64)
        with (out/(method+"_per_video.jsonl")).open("x") as handle:
            for row, v in zip(all_predictions[method], videos):
                predictions = row["predictions"]
                typed = typed_counts(predictions, v["references"])
                agnostic = counts(predictions, v["references"])
                totals += [typed[HARD], typed[GRADUAL], agnostic]
                handle.write(json.dumps({"id": v["id"], "filename": v["filename"],
                                         "references": v["references"],
                                         "invalid_references": v["invalid_references"],
                                         "predictions": predictions, "typed_counts": typed,
                                         "type_agnostic_counts": agnostic}, allow_nan=False)+"\n")
        results[method] = event_summary(totals)
    write_json(out/"summary.json", {
        "status": "PASS", "scope": args.scope, "official_test_access": args.scope == "official_test",
        "authorization_sha256": auth_sha, "frozen_config_sha256": sha(ROOT/FROZEN),
        "runner_commit": head, "videos": len(videos), "frames": sum(v["frame_count"] for v in videos),
        "reference_events": sum(len(v["references"]) for v in videos),
        "invalid_reference_events": sum(v["invalid_references"] for v in videos),
        "excluded_videos": [], "results": results, "runs": completion,
        "per_video_sha256": {m: sha(out/(m+"_per_video.jsonl")) for m in METHODS}})
    print(json.dumps(results, indent=2))
    print("PASS: common evaluation completed:", args.scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=(*METHODS, "summary"))
    parser.add_argument("--scope", choices=("validation_smoke", "official_test"), default="validation_smoke")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--authorization-file", type=Path)
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from repository root")
    cfg, meta = verify_freeze()
    head = git("rev-parse", "HEAD").decode().strip()
    auth_sha = authorize(args.scope, args.authorization_file, sha(ROOT/FROZEN), head)
    videos = inventory(args.scope, args.dataset_root, cfg)
    if args.method == "summary":
        summarize(args, cfg, videos, auth_sha, head)
    else:
        run_method(args, cfg, meta, videos, auth_sha, head)


if __name__ == "__main__":
    main()

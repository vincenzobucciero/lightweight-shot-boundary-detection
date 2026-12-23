"""Calibrate B01 or B02 using the exact Phase 12 validation membership."""
import argparse
from contextlib import closing, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from shot_detection.evaluation.event_metrics import HARD, GRADUAL, counts, metrics, typed_counts, typed_summary, reference_events
from shot_detection.evaluation.baseline_events import cuts_to_events, scenes_to_events

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/baseline_calibration_v1.json"
CAPTURE = ROOT / "logs/evaluation/full_24h_v1_validation"
EVIDENCE = ROOT / "docs/evidence/phase12"
EXTERNAL = Path.home() / "projects/shot-boundary-detection/external"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def verified(path, expected):
    require(sha(path) == expected, "Checksum mismatch: " + str(path))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def verify_external(path, commit):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    require(git("rev-parse", "HEAD") == commit, "External baseline commit changed")
    require(not git("status", "--porcelain", "--untracked-files=no"), "External tracked files modified")
    return {"commit": commit, "license_sha256": sha(path / "LICENSE")}


def validation_inventory(dataset_root):
    meta = read_json(EVIDENCE / "capture_metadata.json")
    evidence_selection = read_json(EVIDENCE / "selection.json")
    verified(EVIDENCE / "capture_metadata.json", evidence_selection["capture_metadata_sha256"])
    require(meta["scope"] == "validation_only" and not meta["official_test_access"],
            "Unexpected Phase 12 capture scope")
    verified(CAPTURE / "video_index.json", meta["artifacts"]["video_index.json"])
    index = read_json(CAPTURE / "video_index.json")
    require(len(index) == 364 and len({v["id"] for v in index}) == 364
            and sum(v["frame_count"] for v in index) == 2341034, "Unexpected validation inventory")
    split = dataset_root / "manifests/development_split_v1.jsonl"
    annotations = dataset_root / "annotations/train.json"
    hashes = meta["training_signature"]["dataset_artifacts"]
    verified(split, hashes["manifests/development_split_v1.jsonl"])
    verified(annotations, hashes["annotations/train.json"])
    ref = read_json(annotations)
    rows = [json.loads(line) for line in split.read_text().splitlines() if line.strip()]
    val_rows = [r for r in rows if r["role"] == "validation"]
    by_filename = {r["filename"]: r for r in val_rows}
    require(len(val_rows) == len(by_filename) == len(index)
            and set(by_filename) == {v["filename"] for v in index}, "Validation membership differs")
    for video in index:
        record = by_filename[video["filename"]]
        require(record["source_split"] == video["source_split"] == "train"
                and record["decoded_frames"] == video["frame_count"], "Inconsistent record")
        path = (dataset_root / record["relative_path"]).resolve()
        require(dataset_root.resolve() in path.parents and path.is_file(), "Unsafe/missing video")
        references, invalid = reference_events(ref[video["filename"]]["transitions"],
                                                video["frame_count"])
        require(references == video["references"] and invalid == video["invalid_references"],
                "Reference differs from Phase 12")
        video["path"] = path
        video["content_sha256"] = record["sha256"]
    require(sum(len(v["references"]) for v in index) == 14811
            and sum(v["invalid_references"] for v in index) == 1, "Reference count differs")
    return index, meta


class PySceneBaseline:
    def __init__(self, cfg, ffmpeg, ffprobe):
        import cv2
        import scenedetect
        from scenedetect import ContentDetector, FrameTimecode
        from scenedetect.scene_manager import compute_downscale_factor
        from shot_detection.data.video import probe_video, iter_decoded_frames
        self.cv2, self.detector, self.timecode = cv2, ContentDetector, FrameTimecode
        self.downscale = compute_downscale_factor
        self.probe, self.decode = probe_video, iter_decoded_frames
        self.ffmpeg, self.ffprobe = ffmpeg, ffprobe
        self.cfg = cfg
        external = EXTERNAL / "PySceneDetect"
        require(external.resolve() in Path(scenedetect.__file__).resolve().parents, "Wrong PySceneDetect checkout")
        self.provenance = verify_external(external, cfg["external_commit"])
        self.provenance.update({"scenedetect": scenedetect.__version__, "opencv": cv2.__version__})
        cv2.setNumThreads(1)
        self.self_test()

    def clock(self, index):
        stamp = self.timecode(index, fps=30.0)
        require(stamp.frame_num == index, "FrameTimecode index mismatch")
        return stamp

    def new_detector(self, threshold):
        return self.detector(threshold=threshold, min_scene_len=self.cfg["minimum_scene_length_frames"])

    def replay(self, scores, threshold):
        # Use the original detector process_frame/FlashFilter, replacing only
        # the threshold-independent score function with its recorded values.
        detector = self.new_detector(threshold)
        detector._calculate_frame_score = lambda timecode, frame_img: float(scores[timecode.frame_num])
        cuts = []
        last = None
        for i in range(len(scores)):
            last = self.clock(i)
            cuts.extend(int(t.frame_num) for t in detector.process_frame(last, None))
        cuts.extend(int(t.frame_num) for t in detector.post_process(last))
        return cuts_to_events(cuts, len(scores))

    def direct(self, frames, threshold):
        detector = self.new_detector(threshold)
        scores = []
        cuts = []
        last = None
        for i, frame in enumerate(frames):
            last = self.clock(i)
            cuts.extend(int(t.frame_num) for t in detector.process_frame(last, frame))
            scores.append(float(detector._frame_score))
        require(last is not None, "Empty input")
        cuts.extend(int(t.frame_num) for t in detector.post_process(last))
        return np.asarray(scores, dtype=np.float64), cuts_to_events(cuts, len(scores))

    def self_test(self):
        rng = np.random.default_rng(42)
        frames = np.concatenate([
            np.repeat(rng.integers(0, 256, (1, 32, 48, 3), dtype=np.uint8), 20, axis=0)
            for _ in range(6)], axis=0)
        # Rapid flashes and a final frame are deliberately retained.
        frames[22:25] = 255
        direct_scores, _ = self.direct(frames, self.cfg["default_threshold"])
        for threshold in self.cfg["thresholds"]:
            scores, events = self.direct(frames, threshold)
            require(np.array_equal(scores, direct_scores)
                    and events == self.replay(direct_scores, threshold),
                    "Score replay differs from actual ContentDetector")
        print("PASS: score reuse matches original ContentDetector for all synthetic thresholds", flush=True)

    def capture(self, video):
        geometry = self.probe(video["path"], ffprobe=self.ffprobe)
        def frames():
            with closing(self.decode(video["path"], geometry, video["frame_count"],
                                     ffmpeg=self.ffmpeg)) as source:
                for rgb in source:
                    h, w = rgb.shape[:2]
                    factor = self.downscale(w)
                    if factor > 1:
                        rgb = self.cv2.resize(rgb, (max(1, int(w / factor)), max(1, int(h / factor))),
                                              interpolation=self.cv2.INTER_AREA)
                    yield self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
        with closing(frames()) as source:
            scores, direct = self.direct(source, self.cfg["default_threshold"])
        require(len(scores) == video["frame_count"] and np.isfinite(scores).all(),
                "Invalid PySceneDetect scores")
        return scores, direct

    def events(self, scores, threshold):
        return self.replay(scores, threshold)


class TransNetBaseline:
    def __init__(self, cfg, ffmpeg):
        import tensorflow as tf
        external = EXTERNAL / "TransNetV2"
        self.provenance = verify_external(external, cfg["external_commit"])
        weights = external / "inference/transnetv2-weights"
        actual = {str(p.relative_to(weights)): sha(p) for p in weights.rglob("*") if p.is_file()}
        require(actual == cfg["weights_sha256"], "TransNetV2 weights changed")
        self.provenance.update({"tensorflow": tf.__version__, "weights_sha256": actual})
        sys.path.insert(0, str(external / "inference"))
        from transnetv2 import TransNetV2
        gpus = tf.config.list_physical_devices("GPU")
        require(tf.__version__ == "2.15.1" and len(gpus) == 1, "Invalid TransNet GPU runtime")
        tf.config.experimental.set_memory_growth(gpus[0], True)
        self.provenance["gpu"] = tf.config.experimental.get_device_details(gpus[0])
        self.tf, self.ffmpeg, self.cfg = tf, ffmpeg, cfg
        with tf.device("/GPU:0"):
            self.model = TransNetV2(str(weights))
            outputs = self.model.predict_raw(np.zeros((1, 100, 27, 48, 3), dtype=np.uint8))
        require(all("GPU:0" in x.device and np.isfinite(x.numpy()).all() for x in outputs),
                "TransNetV2 GPU smoke failed")
        self.self_test()

    def self_test(self):
        # Original upstream conversion: singleton run becomes [i,i+1];
        # consecutive positives form a longer interval between scenes.
        p = np.zeros(20, dtype=np.float32)
        p[4] = .9
        p[9:12] = .9
        require(self.events(np.column_stack([p,p]), .5) ==
                [{"begin": 4, "end": 5, "type": HARD},
                 {"begin": 9, "end": 12, "type": GRADUAL}],
                "Unexpected upstream scene interval convention")
        for p in (np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32),
                  np.ones(20, dtype=np.float32)):
            require(self.events(np.column_stack([p,p]), .5) == [], "Boundary convention mismatch")
        print("PASS: TransNetV2 original scene conversion and endpoint convention", flush=True)

    def capture(self, video):
        cmd = [self.ffmpeg, "-nostdin", "-v", "error", "-noautorotate",
               "-threads", "1", "-i", str(video["path"]), "-map", "0:v:0",
               "-an", "-sn", "-dn", "-filter_threads", "1", "-s", "48x27",
               "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-threads:v", "1",
               "-f", "rawvideo", "pipe:1"]
        result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        expected = video["frame_count"] * 27 * 48 * 3
        require(len(result.stdout) == expected, "TransNetV2 decoded-frame count mismatch")
        frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape((-1, 27, 48, 3))
        with self.tf.device("/GPU:0"), redirect_stdout(io.StringIO()):
            single, all_frames = self.model.predict_frames(frames)
        scores = np.column_stack((single, all_frames))
        require(scores.shape == (video["frame_count"], 2)
                and np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)),
                "Invalid TransNetV2 probabilities")
        return scores, None

    def events(self, scores, threshold):
        return scenes_to_events(self.model.predictions_to_scenes(scores[:, 0], threshold=threshold), len(scores))


def event_summary(totals):
    return {"typed": typed_summary(totals[0], totals[1]),
            "type_agnostic": metrics(*map(int, totals[2]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["B01", "B02"])
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--smoke", action="store_true", help="Three short validation videos, no selection")
    args = parser.parse_args()
    cfg_all = read_json(CONFIG)
    require(cfg_all["scope"] == "validation_only" and not cfg_all["official_test_access"],
            "Invalid calibration scope")
    cfg = cfg_all[args.method]
    index, meta = validation_inventory(args.dataset_root)
    require(sha(args.ffmpeg) == meta["training_signature"]["ffmpeg"]
            and sha(args.ffprobe) == meta["training_signature"]["ffprobe"], "Decoder binaries differ")
    if args.smoke:
        index = sorted(index, key=lambda v: (v["frame_count"], v["filename"]))[:3]
    suffix = "_smoke" if args.smoke else ""
    output = ROOT / "logs/evaluation/baseline_validation_v1" / (args.method + suffix)
    require(not output.exists(), "Output exists; preserve or rename before retry")
    start = time.perf_counter()
    model = (PySceneBaseline(cfg, args.ffmpeg, args.ffprobe) if args.method == "B01"
             else TransNetBaseline(cfg, args.ffmpeg))
    load_seconds = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=False)
    threshold_values = cfg["thresholds"]
    totals = np.zeros((len(threshold_values), 3, 3), dtype=np.int64)
    archives = {}
    timings = []
    for i, video in enumerate(index, 1):
        verified(video["path"], video["content_sha256"])
        t0 = time.perf_counter()
        scores, direct = model.capture(video)
        capture_seconds = time.perf_counter() - t0
        archives[video["id"]] = scores
        t1 = time.perf_counter()
        for j, threshold in enumerate(threshold_values):
            events = model.events(scores, threshold)
            if direct is not None and threshold == cfg["default_threshold"]:
                require(events == direct, "Real-video score replay mismatch")
            typed = typed_counts(events, video["references"])
            totals[j] += [typed[HARD], typed[GRADUAL], counts(events, video["references"])]
        timings.append({"id": video["id"], "filename": video["filename"],
                        "frames": len(scores), "capture_seconds": capture_seconds,
                        "calibration_seconds": time.perf_counter() - t1})
        print("Video %d/%d | %s | %d frames | capture %.2fs | elapsed %.1fs" %
              (i, len(index), video["filename"], len(scores), capture_seconds, time.perf_counter()-start),
              flush=True)
    rows = [{"threshold": t, "metrics": event_summary(totals[i])} for i,t in enumerate(threshold_values)]
    def rank(row):
        met = row["metrics"]["typed"]
        return (-met["macro_f1"], -met["all_typed"]["f1"],
                abs(row["threshold"] - cfg["default_threshold"]), row["threshold"])
    rows.sort(key=rank)
    default = next(r for r in rows if r["threshold"] == cfg["default_threshold"])
    chosen = None if args.smoke else rows[0]
    with (output / "scores.npz").open("xb") as handle:
        np.savez(handle, **archives)
    write_json(output / "grid_results.json", rows)
    write_json(output / "timings.json", timings)
    if chosen is not None:
        replay_totals = np.zeros((3,3), dtype=np.int64)
        with (output / "selected_per_video.jsonl").open("x") as handle:
            for video in index:
                events = model.events(archives[video["id"]], chosen["threshold"])
                typed = typed_counts(events, video["references"])
                agnostic = counts(events, video["references"])
                replay_totals += [typed[HARD], typed[GRADUAL], agnostic]
                handle.write(json.dumps({"id": video["id"], "filename": video["filename"],
                                         "predictions": events, "typed_counts": typed,
                                         "type_agnostic_counts": agnostic}, allow_nan=False) + "\n")
        require(event_summary(replay_totals) == chosen["metrics"], "Selected replay mismatch")
    files = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
    selection = {
        "status": "PASS", "scope": "validation_only", "smoke": args.smoke,
        "official_test_access": False, "method": args.method, "config_sha256": sha(CONFIG),
        "phase12_capture_sha256": sha(EVIDENCE / "capture_metadata.json"),
        "provenance": model.provenance, "numpy": np.__version__, "job_id": os.environ.get("SLURM_JOB_ID"),
        "videos": len(index), "frames": sum(v["frame_count"] for v in index),
        "reference_events": sum(len(v["references"]) for v in index),
        "invalid_excluded": sum(v["invalid_references"] for v in index),
        "candidate_count": len(rows), "default": default, "selected": chosen,
        "model_and_preflight_seconds": load_seconds,
        "capture_seconds": sum(t["capture_seconds"] for t in timings),
        "elapsed_seconds": time.perf_counter() - start, "artifacts": files,
        "interpretation": "Validation-only selection; times include capture and calibration and are not standalone inference benchmarks."
    }
    write_json(output / "selection.json", selection)
    print(json.dumps(selection, indent=2))
    print("PASS: baseline validation completed.", flush=True)


if __name__ == "__main__":
    main()

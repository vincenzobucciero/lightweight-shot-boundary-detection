"""Joint event-level checkpoint and postprocessing selection, validation only."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from shot_detection.evaluation.event_metrics import (
    HARD, GRADUAL, counts, typed_counts, typed_summary, metrics,
)
from shot_detection.inference.postprocessing import (
    validate_probabilities, hard_events, gradual_runs, gradual_events, decode_events,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/evaluation/validation_event_calibration_v1.json"
CAPTURE = ROOT / "logs/evaluation/full_24h_v1_validation"
OUTPUT = CAPTURE / "calibration"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def selection_key(row):
    return (-row["metrics"]["macro_f1"], -row["metrics"]["all_typed"]["f1"],
            row["epoch"], row["maximum_merge_gap"],
            abs(row["hard_threshold"] - 0.5) + abs(row["gradual_threshold"] - 0.5),
            row["hard_threshold"], row["gradual_threshold"])


def grid_for_checkpoint(index, archive, h_values, g_values, gaps):
    grid = np.zeros((len(h_values), len(g_values), len(gaps), 2, 3), dtype=np.int64)
    require(set(archive.files) == {v["id"] for v in index}, "Probability inventory mismatch")
    for i, video in enumerate(index, 1):
        p = validate_probabilities(archive[video["id"]])
        require(len(p) == video["frame_count"], "Frame count mismatch")
        hard_ref = [e for e in video["references"] if e["type"] == HARD]
        gradual_ref = [e for e in video["references"] if e["type"] == GRADUAL]
        hard = [hard_events(p[:, 0], h) for h in h_values]
        peaks = [[e["end"] for e in events] for events in hard]
        prefix = np.r_[0., np.cumsum(p[:, 1], dtype=np.float64)]
        for h, events in enumerate(hard):
            grid[h, :, :, 0] += counts(events, hard_ref)
        for g, threshold in enumerate(g_values):
            for m, gap in enumerate(gaps):
                runs = gradual_runs(p[:, 1], threshold, gap)
                for h, hard_peaks in enumerate(peaks):
                    predicted = gradual_events(runs, hard_peaks, prefix)
                    grid[h, g, m, 1] += counts(predicted, gradual_ref)
        if i % 25 == 0 or i == len(index):
            print("Calibrated videos:", i, "/", len(index), flush=True)
    return grid


def main():
    cfg = json.loads(CONFIG.read_text())
    meta_path = CAPTURE / "capture_metadata.json"
    meta = json.loads(meta_path.read_text())
    require(meta["status"] == "PASS" and meta["scope"] == cfg["scope"] == "validation_only"
            and not meta["official_test_access"] and not cfg["official_test_access"],
            "Invalid validation capture")
    require(meta["calibration_config_sha256"] == sha(CONFIG), "Calibration config changed")
    for name, expected in meta["artifacts"].items():
        require(sha(CAPTURE / name) == expected, "Artifact mismatch: " + name)
    require(sha(ROOT / "configs/model/transition_postprocessing_v1.json")
            == cfg["postprocessing_design_sha256"], "Postprocessing design changed")
    index = json.loads((CAPTURE / "video_index.json").read_text())
    require(len(index) == meta["videos"] == 364 and len({v["id"] for v in index}) == 364
            and sum(v["frame_count"] for v in index) == meta["frames"] == 2341034
            and all(v["source_split"] == "train" for v in index), "Invalid video inventory")
    require(sum(len(v["references"]) for v in index) == 14811, "Invalid reference inventory")
    require(not OUTPUT.exists(), "Calibration output exists; preserve or rename before retry")
    OUTPUT.mkdir()
    h_values, g_values, gaps = (cfg[k] for k in
                                ("hard_thresholds", "gradual_thresholds", "gradual_merge_gaps"))
    rows = []
    for epoch in cfg["checkpoint_epochs"]:
        print("========== EPOCH %d ==========" % epoch, flush=True)
        with np.load(CAPTURE / ("epoch_%04d_probabilities.npz" % epoch), allow_pickle=False) as archive:
            grid = grid_for_checkpoint(index, archive, h_values, g_values, gaps)
        for h, hard in enumerate(h_values):
            for g, gradual in enumerate(g_values):
                for m, gap in enumerate(gaps):
                    rows.append({"epoch": epoch, "hard_threshold": hard,
                                 "gradual_threshold": gradual, "maximum_merge_gap": gap,
                                 "metrics": typed_summary(*grid[h, g, m])})
    require(len(rows) == 600, "Unexpected number of grid candidates")
    rows.sort(key=selection_key)
    selected = rows[0]
    best_by_epoch = [next(row for row in rows if row["epoch"] == epoch)
                     for epoch in cfg["checkpoint_epochs"]]
    defaults = [row for row in rows if row["hard_threshold"] == row["gradual_threshold"] == 0.5
                and row["maximum_merge_gap"] == 0]
    # Replay the winning rule, preserve predictions and verify aggregate counts.
    total = np.zeros((2, 3), dtype=np.int64)
    agnostic = np.zeros(3, dtype=np.int64)
    per_video = []
    with np.load(CAPTURE / ("epoch_%04d_probabilities.npz" % selected["epoch"]),
                 allow_pickle=False) as archive:
        for video in index:
            predictions = decode_events(
                archive[video["id"]], selected["hard_threshold"],
                selected["gradual_threshold"], selected["maximum_merge_gap"])
            typed = typed_counts(predictions, video["references"])
            total += [typed[HARD], typed[GRADUAL]]
            overall = counts(predictions, video["references"])
            agnostic += overall
            per_video.append({"id": video["id"], "filename": video["filename"],
                              "predictions": predictions, "typed_counts": typed,
                              "type_agnostic_counts": overall})
    require(typed_summary(*total) == selected["metrics"], "Selected replay disagreement")
    with (OUTPUT / "selected_per_video.jsonl").open("x") as handle:
        for row in per_video:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    write_json(OUTPUT / "grid_results.json", rows)
    selection = {
        "status": "PASS", "scope": "validation_only", "official_test_access": False,
        "interpretation": "Selection on the same validation split is not an unbiased test estimate.",
        "candidate_count": len(rows), "selected": selected, "best_by_epoch": best_by_epoch,
        "default_threshold_results": defaults,
        "selected_checkpoint": meta["checkpoints"][str(selected["epoch"])],
        "selected_type_agnostic": metrics(*map(int, agnostic)),
        "reference_events": 14811, "invalid_excluded": sum(v["invalid_references"] for v in index),
        "capture_metadata_sha256": sha(meta_path), "calibration_config_sha256": sha(CONFIG),
        "grid_sha256": sha(OUTPUT / "grid_results.json"),
        "predictions_sha256": sha(OUTPUT / "selected_per_video.jsonl"),
    }
    write_json(OUTPUT / "selection.json", selection)
    print("========== SELECTION ==========")
    print(json.dumps(selection, indent=2))
    print("PASS: joint validation event calibration completed.")


if __name__ == "__main__":
    main()

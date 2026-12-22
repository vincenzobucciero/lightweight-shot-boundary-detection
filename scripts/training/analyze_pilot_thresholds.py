import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shot_detection.models.configuration import build_model_and_loss
from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.training.experiment import build_epoch_plan

home = Path.home()
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path,
                    default=Path("configs/training/pilot_v1.json"))
parser.add_argument("--run-dir", type=Path,
                    default=Path("logs/training/pilot_v1"))
args = parser.parse_args()
run = args.run_dir

config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)

checkpoint = torch.load(
    run / "latest.pt",
    map_location="cpu",
    weights_only=True
)

assert checkpoint["signature"]["training_config_sha256"] == (
    hashlib.sha256(config_bytes).hexdigest()
)

assert checkpoint["progress"]["epoch"] == config["epochs"]

model, _, _ = build_model_and_loss(Path.cwd())
model.load_state_dict(checkpoint["model"], strict=True)
model = model.cuda().eval()

del checkpoint

dataset = ClipShotsWindowDataset(
    dataset_root=home / "datasets/clipshots",
    role="validation",
    ffmpeg=str(home / ".micromamba/envs/sbd-ml/bin/ffmpeg"),
    ffprobe=str(home / ".micromamba/envs/sbd-ml/bin/ffprobe")
)

plan = build_epoch_plan(
    dataset,
    config["dataset"]["validation_video_keys"],
    config["seed"],
    0,
    False
)

scores = [[], []]
labels = [[], []]

with torch.inference_mode():
    for batch in iter_batches(plan.samples(), 16):
        logits = model(
            torch.from_numpy(batch.frames).cuda(),
            torch.from_numpy(batch.input_mask).cuda(),
            torch.from_numpy(batch.frame_indices).cuda()
        )

        probabilities = logits.sigmoid().cpu().numpy()

        for channel in range(2):
            valid = batch.supervision_mask[..., channel]

            scores[channel].append(
                probabilities[..., channel][valid]
            )

            labels[channel].append(
                batch.targets[..., channel][valid]
            )

results = {}

for channel, name in enumerate(["Hard cut", "Gradual"]):
    p = np.concatenate(scores[channel])
    y = np.concatenate(labels[channel]).astype(bool)

    assert np.isfinite(p).all()
    assert y.any()

    order = np.argsort(-p, kind="stable")
    s = p[order]
    truth = y[order]

    ends = np.flatnonzero(
        np.r_[s[1:] != s[:-1], True]
    )

    tp = np.cumsum(truth)[ends]
    predicted = ends + 1
    precision = tp / predicted
    recall = tp / y.sum()
    f1 = 2 * tp / (predicted + y.sum())

    average_precision = np.sum(
        np.diff(np.r_[0.0, recall]) * precision
    )

    best = int(np.argmax(f1))

    summary = {
        "positive_frames": int(y.sum()),
        "supervised_frames": int(y.size),
        "positive_prevalence": float(y.mean()),
        "average_precision": float(average_precision),
        "best_frame_f1": float(f1[best]),
        "best_threshold": float(s[ends[best]]),
        "precision": float(precision[best]),
        "recall": float(recall[best])
    }

    print("\n==========", name.upper(), "==========")
    print(json.dumps(summary, indent=4))

    print("\nThreshold | Precision | Recall | F1")

    curve = []

    for threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        pred = p >= threshold

        true_positive = int((pred & y).sum())

        pr = true_positive / max(int(pred.sum()), 1)
        rc = true_positive / int(y.sum())
        score = 2 * true_positive / (int(pred.sum()) + int(y.sum()))

        print("{:.2f} | {:.4f} | {:.4f} | {:.4f}".format(
            threshold, pr, rc, score
        ))

        curve.append({
            "threshold": threshold,
            "precision": pr,
            "recall": rc,
            "f1": score
        })

    summary["threshold_curve"] = curve
    results[name] = summary

output = run / "threshold_diagnostic.json"
output.write_text(json.dumps(results, indent=4) + "\n")

print("\nPASS: pilot threshold analysis completed.")

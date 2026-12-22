import os
import random
from pathlib import Path

import numpy as np
import torch

from shot_detection.models.configuration import build_model_and_loss
from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.training.experiment import build_epoch_plan

root = Path.cwd()
home = Path.home()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)

model, criterion, _ = build_model_and_loss(root)

model = model.cuda()
criterion = criterion.cuda()

dataset = ClipShotsWindowDataset(
    dataset_root=home / "datasets/clipshots",
    role="training",
    ffmpeg=str(home / ".micromamba/envs/sbd-ml/bin/ffmpeg"),
    ffprobe=str(home / ".micromamba/envs/sbd-ml/bin/ffprobe")
)

keys = [
    ["train", "zxBj~BjhXbvPrrzabcev2Q__.mp4"],
    ["train", "-V1JEYuavBKrjmDu7626mw__.mp4"],
    ["train", "El28CeRkEuh9QMkhF298yg__.mp4"]
]

plan = build_epoch_plan(dataset, keys, 42, 0, False)
batches = list(iter_batches(plan.samples(), 6))

assert len(batches) == 1

batch = batches[0]

frames = torch.from_numpy(batch.frames).cuda()
targets = torch.from_numpy(batch.targets).cuda()
mask = torch.from_numpy(batch.supervision_mask).cuda()
inputs = torch.from_numpy(batch.input_mask).cuda()
indices = torch.from_numpy(batch.frame_indices).cuda()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0003,
    weight_decay=0.0001,
    foreach=False
)

def evaluate(step):
    model.eval()

    with torch.no_grad():
        logits = model(frames, inputs, indices)
        loss = criterion(logits, targets, mask)
        pred = logits >= 0
        truth = targets.bool()

        tp = (pred & truth & mask).sum(dim=(0, 1))
        fp = (pred & ~truth & mask).sum(dim=(0, 1))
        fn = (~pred & truth & mask).sum(dim=(0, 1))

        f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)

        print(
            "Step:", step,
            "| Loss:", round(loss.item(), 6),
            "| F1:", f1.tolist(),
            "| TP:", tp.tolist(),
            "| FP:", fp.tolist(),
            "| FN:", fn.tolist(),
            flush=True
        )

evaluate(0)

for step in range(1, 201):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    logits = model(frames, inputs, indices)
    loss = criterion(logits, targets, mask)

    assert torch.isfinite(loss).item()

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0,
        error_if_nonfinite=True
    )

    optimizer.step()

    if step % 20 == 0:
        evaluate(step)

print("PASS: fixed-batch optimization completed.")

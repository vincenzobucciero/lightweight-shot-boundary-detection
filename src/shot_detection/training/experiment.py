"""Strict training configuration and deterministic, video-grouped epoch plans."""

import hashlib
import json
import math

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(obj, required, optional=()):
    require(
        isinstance(obj, dict)
        and set(required) <= set(obj)
        and set(obj) <= set(required) | set(optional),
        "Unexpected or missing configuration fields: " + str(obj)
    )


def integer(value, name, minimum=1):
    require(type(value) is int and value >= minimum, "Invalid " + name)


def number(value, name, minimum=0, strictly=False):
    require(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > minimum if strictly else value >= minimum),
        "Invalid " + name
    )


def video_keys(value):
    if value is None:
        return None

    require(isinstance(value, list) and value, "Invalid video selection")

    result = []

    for key in value:
        require(
            isinstance(key, list)
            and len(key) == 2
            and key[0] == "train"
            and isinstance(key[1], str)
            and Path(key[1]).name == key[1]
            and key[1].endswith(".mp4"),
            "Invalid development video key"
        )
        result.append(tuple(key))

    require(len(result) == len(set(result)), "Duplicate video selection")

    return result


def load_training_configuration(path):
    data = Path(path).read_bytes()
    cfg = json.loads(data)

    keys(cfg, (
        "schema_version", "experiment_type", "seed", "deterministic",
        "epochs", "batch_size", "precision", "optimizer", "scheduler",
        "gradient_clip_norm", "dataset", "checkpoint", "logging"
    ), ("loss",))

    require(cfg["schema_version"] == 1, "Unsupported training schema")
    require(cfg["experiment_type"] in ("smoke", "pilot", "full"),
            "Invalid experiment type")
    integer(cfg["seed"], "seed", 0)
    require(cfg["seed"] < 2**32, "Seed exceeds NumPy seed range")
    integer(cfg["epochs"], "epochs")
    integer(cfg["batch_size"], "batch size")
    require(type(cfg["deterministic"]) is bool, "Invalid deterministic flag")
    require(cfg["precision"] == "float32", "Only FP32 is implemented")

    opt = cfg["optimizer"]
    keys(opt, ("name", "learning_rate", "weight_decay"))
    require(opt["name"] == "AdamW", "Unsupported optimizer")
    number(opt["learning_rate"], "learning rate", strictly=True)
    number(opt["weight_decay"], "weight decay")

    scheduler = cfg["scheduler"]
    keys(scheduler, ("name",), ("minimum_learning_rate",))
    require(scheduler["name"] in ("constant", "cosine"),
            "Unsupported scheduler")
    if scheduler["name"] == "cosine":
        require("minimum_learning_rate" in scheduler, "Missing minimum LR")
        number(scheduler["minimum_learning_rate"], "minimum LR")
        require(scheduler["minimum_learning_rate"] <= opt["learning_rate"],
                "Minimum LR exceeds starting LR")
    else:
        require("minimum_learning_rate" not in scheduler,
                "Unexpected minimum LR for constant scheduler")

    if cfg["gradient_clip_norm"] is not None:
        number(cfg["gradient_clip_norm"], "gradient clip", strictly=True)

    if "loss" in cfg:
        keys(cfg["loss"], ("positive_weights",))
        weights = cfg["loss"]["positive_weights"]
        require(isinstance(weights, list) and len(weights) == 2,
                "Expected two positive weights")
        for weight in weights:
            number(weight, "positive weight", strictly=True)

    d = cfg["dataset"]
    keys(d, (
        "training_mode", "training_window_budget", "training_video_keys",
        "validation_video_keys", "shuffle_training_videos",
        "supplemental_enabled"
    ), ("training_validate_full_stream",))
    require(d["training_mode"] in ("exhaustive", "stratified_subset"),
            "Unsupported training mode")
    require(d["supplemental_enabled"] is False,
            "Supplemental training is not implemented")
    require(type(d["shuffle_training_videos"]) is bool,
            "Invalid shuffle policy")
    require(type(d.get("training_validate_full_stream", True)) is bool,
            "Invalid stream validation flag")
    train_keys = video_keys(d["training_video_keys"])
    val_keys = video_keys(d["validation_video_keys"])

    if train_keys is not None and val_keys is not None:
        require(set(train_keys).isdisjoint(val_keys), "Overlapping video roles")

    if d["training_mode"] == "exhaustive":
        require(d["training_window_budget"] is None,
                "Exhaustive selection does not accept a window budget")
        require(d.get("training_validate_full_stream", True),
                "Exhaustive selection requires full stream validation")
    else:
        integer(d["training_window_budget"], "training window budget")
        require(train_keys is None, "Stratified and explicit selection conflict")

    if cfg["experiment_type"] == "full":
        require(
            d["training_mode"] == "exhaustive"
            and train_keys is None
            and val_keys is None,
            "Full experiment requires complete primary development splits"
        )

    cp = cfg["checkpoint"]
    keys(cp, ("every_batches", "save_every_epoch"))
    integer(cp["every_batches"], "checkpoint interval")
    require(type(cp["save_every_epoch"]) is bool, "Invalid checkpoint flag")

    keys(cfg["logging"], ("every_batches",))
    integer(cfg["logging"]["every_batches"], "logging interval")

    return cfg, hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class EpochPlan:
    dataset: object
    video_keys: tuple
    window_count: int
    sha256: str

    def samples(self, cursor=0):
        """Resume at a global window cursor; reread at most a video prefix."""
        require(type(cursor) is int and 0 <= cursor <= self.window_count,
                "Invalid epoch cursor")

        remaining = cursor

        for key in self.video_keys:
            count = len(self.dataset.groups[key])

            if remaining >= count:
                remaining -= count
                continue

            with closing(self.dataset.iter_video(key)) as samples:
                # Finish the decoder before emitting the final sample of
                # each video. A saved cursor may skip that video entirely.
                sentinel = object()
                for index in range(count):
                    sample = next(samples, sentinel)
                    require(sample is not sentinel, "Video emitted too few windows")
                    if index == count - 1:
                        require(next(samples, sentinel) is sentinel,
                                "Video emitted too many windows")
                    if index >= remaining:
                        yield sample

            remaining = 0


def build_epoch_plan(dataset, explicit_keys, seed, epoch, shuffle):
    requested = video_keys(explicit_keys)

    selected = list(dataset.video_keys) if requested is None else requested

    require(selected and len(selected) == len(set(selected)),
            "Empty or duplicate video membership")

    require(all(key in dataset.groups and dataset.groups[key] for key in selected),
            "Video outside selected dataset role or no eligible windows")

    if shuffle:
        def rank(key):
            payload = json.dumps([seed, epoch, *key], separators=(",", ":"))
            return hashlib.sha256(payload.encode()).hexdigest()

        selected.sort(key=lambda key: (rank(key), key))
    else:
        selected.sort()

    digest = hashlib.sha256()
    count = 0

    for key in selected:
        for row, _ in dataset.groups[key]:
            identity = [row["source_split"], row["filename"], row["core_start"]]

            require(tuple(identity[:2]) == key, "Window group identity mismatch")

            digest.update(
                (json.dumps(identity, separators=(",", ":")) + "\n").encode()
            )

            count += 1

    require(count > 0, "Empty epoch plan")

    return EpochPlan(dataset, tuple(selected), count, digest.hexdigest())

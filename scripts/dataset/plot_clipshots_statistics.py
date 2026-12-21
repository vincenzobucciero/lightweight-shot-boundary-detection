import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
args = parser.parse_args()

root = args.dataset_root

sources = {
    "audit/video_transition_profile.jsonl":
        "d78c99a32838997df0439b4e43ba0b28ea015d40da175078d72ab9f8ecd8c86f",
    "manifests/development_split_v1.jsonl":
        "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff",
    "annotations/train.json":
        "5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0",
    "annotations/only_gradual.json":
        "e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53",
    "annotations/test.json":
        "8fc882eef50ef769ce210ae7e2d0de51fc1a9b6348ec487df5b573815c5dee76"
}

for name, expected in sources.items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()

    if actual != expected:
        raise SystemExit("FAIL: checksum mismatch: " + name)

    print("PASS:", name)


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


split_records = read_jsonl(
    root / "manifests/development_split_v1.jsonl"
)

annotations_by_split = {
    split: json.loads(
        (root / "annotations" / (split + ".json")).read_text()
    )
    for split in ("train", "only_gradual", "test")
}

profiles = []

for record in split_records:
    split = record["source_split"]
    filename = record["filename"]

    annotation = annotations_by_split[split][filename]
    n = int(annotation["frame_num"])

    decoded_frames = record["decoded_frames"]

    if decoded_frames is not None and decoded_frames != n:
        raise SystemExit("FAIL: frame-count mismatch: " + filename)

    hard = 0
    gradual = 0
    gradual_frames = 0

    for begin, end in annotation["transitions"]:
        if not (0 <= begin < end < n):
            continue

        duration = int(end - begin)

        if duration == 1:
            hard += 1
        else:
            gradual += 1
            gradual_frames += duration

    profiles.append({
        "split": split,
        "decoded_frames": decoded_frames,
        "valid_hard_cuts": hard,
        "valid_gradual_transitions": gradual,
        "nominal_hard_marked_frames": hard,
        "nominal_gradual_marked_frames": gradual_frames
    })

assert len(profiles) == 5917

print("PASS: visualization profiles reconstructed from source annotations")

output = root / "audit/figures/phase04"
output.mkdir(parents=True, exist_ok=True)

splits = ["train", "only_gradual", "test"]
split_names = ["Train", "Only gradual", "Test"]

blue = "#245A81"
teal = "#299D8F"
gold = "#E8A838"
gray = "#8795A1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


def save(fig, name):
    fig.tight_layout()

    for extension in ("png", "pdf"):
        path = output / (name + "." + extension)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("SAVED:", path.name)

    plt.close(fig)


# ----------------------------------------------------
# FIGURE 1: Valid transition counts
# ----------------------------------------------------

hard = []
gradual = []

for split in splits:
    subset = [p for p in profiles if p["split"] == split]

    hard.append(sum(p["valid_hard_cuts"] for p in subset))
    gradual.append(sum(p["valid_gradual_transitions"] for p in subset))

assert hard == [117456, 4536, 4903]
assert gradual == [31374, 5838, 2301]

x = list(range(len(splits)))

fig, ax = plt.subplots(figsize=(9, 5))

a = ax.bar(
    [i - 0.19 for i in x],
    hard, width=0.36, color=blue, label="Hard cuts"
)

b = ax.bar(
    [i + 0.19 for i in x],
    gradual, width=0.36, color=teal, label="Gradual transitions"
)

for bar in list(a) + list(b):
    h = bar.get_height()
    ax.annotate(
        "{:,}".format(int(h)),
        (bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

ax.set_xticks(x)
ax.set_xticklabels(split_names)
ax.set_ylabel("Number of annotated events")
ax.set_title("Valid shot transitions by official split")
ax.set_ylim(0, max(hard) * 1.15)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "01_transition_distribution")


# ----------------------------------------------------
# FIGURE 2: Nominal frame-level class imbalance
# ----------------------------------------------------

coverage = {
    "Hard cut": [],
    "Gradual transition": [],
    "Unmarked": []
}

for split in splits:
    subset = [
        p for p in profiles
        if p["split"] == split and p["decoded_frames"]
    ]

    total = sum(p["decoded_frames"] for p in subset)
    h = sum(p["nominal_hard_marked_frames"] for p in subset)
    g = sum(p["nominal_gradual_marked_frames"] for p in subset)

    coverage["Hard cut"].append(100 * h / total)
    coverage["Gradual transition"].append(100 * g / total)
    coverage["Unmarked"].append(100 * (total - h - g) / total)

fig, ax = plt.subplots(figsize=(9, 5))

for j, (name, values) in enumerate(coverage.items()):

    bars = ax.bar(
        [i + (j - 1) * 0.25 for i in x],
        values,
        width=0.23,
        label=name,
        color=[blue, teal, gray][j]
    )

    for bar, value in zip(bars, values):
        ax.annotate(
            "{:.2f}%".format(value),
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

ax.set_yscale("log")
ax.set_ylim(0.03, 350)
ax.set_xticks(x)
ax.set_xticklabels(split_names)
ax.set_ylabel("Percentage of decoded frames (log scale)")
ax.set_title("Nominal frame-level annotation imbalance")
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.2)

save(fig, "02_frame_class_imbalance")


# ----------------------------------------------------
# FIGURE 3: Gradual transition duration CDF
# ----------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

for split, label, color in zip(
    splits, split_names, [blue, teal, gold]
):
    annotations = json.loads(
        (root / "annotations" / (split + ".json")).read_text()
    )

    durations = []

    for annotation in annotations.values():
        n = int(annotation["frame_num"])

        for begin, end in annotation["transitions"]:
            if 0 <= begin < end < n and end - begin > 1:
                durations.append(int(end - begin))

    durations.sort()

    cumulative = [
        (i + 1) / len(durations)
        for i in range(len(durations))
    ]

    ax.step(
        durations, cumulative,
        where="post",
        label=label,
        color=color,
        linewidth=2
    )

ax.set_xscale("log")
ax.set_xlabel("Transition duration (end - begin, frames)")
ax.set_ylabel("Cumulative proportion")
ax.set_title("Gradual transition duration distribution")
ax.legend(frameon=False)
ax.grid(alpha=0.2)

save(fig, "03_gradual_transition_duration")


# ----------------------------------------------------
# FIGURE 4: Primary training/validation stratification
# ----------------------------------------------------

categories = [
    "hard_only",
    "gradual_only",
    "both",
    "no_valid_annotations"
]

labels = [
    "Hard only",
    "Gradual only",
    "Both",
    "No valid\nannotations"
]

category_counts = Counter(
    (r["role"], r.get("category"))
    for r in split_records
)

role_counts = Counter(r["role"] for r in split_records)

fig, ax = plt.subplots(figsize=(10, 5))

for j, role in enumerate(["training", "validation"]):

    percentages = [
        100 * category_counts[(role, c)] / role_counts[role]
        for c in categories
    ]

    bars = ax.bar(
        [i + (j - 0.5) * 0.36 for i in range(4)],
        percentages,
        width=0.34,
        color=[blue, teal][j],
        label=role.title()
    )

    for bar, value in zip(bars, percentages):
        ax.annotate(
            "{:.1f}%".format(value),
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10
        )

ax.set_xticks(range(4))
ax.set_xticklabels(labels)
ax.set_ylabel("Percentage of videos")
ax.set_ylim(0, 45)
ax.set_title("Training and validation category balance")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "04_training_validation_stratification")


# ----------------------------------------------------
# FIGURE 5: Final dataset composition
# ----------------------------------------------------

roles = [
    "training",
    "validation",
    "supplemental",
    "test",
    "excluded_conflict",
    "excluded_redundant",
    "excluded_unavailable"
]

role_labels = [
    "Training",
    "Validation",
    "Supplemental",
    "Test",
    "Conflicting annotations",
    "Redundant copies",
    "Unavailable"
]

values = [role_counts[r] for r in roles]

assert sum(values) == 5917

fig, ax = plt.subplots(figsize=(10, 5.5))

bars = ax.barh(
    role_labels,
    values,
    color=[blue, teal, gold, "#596A9D", gray, gray, gray]
)

for bar, value in zip(bars, values):
    ax.annotate(
        "{:,}".format(value),
        (value, bar.get_y() + bar.get_height() / 2),
        xytext=(6, 0),
        textcoords="offset points",
        va="center"
    )

ax.invert_yaxis()
ax.set_xlim(0, 3700)
ax.set_xlabel("Number of source video records")
ax.set_title("Final ClipShots dataset composition")
ax.grid(axis="x", alpha=0.2)

save(fig, "05_dataset_composition")

print("\n========== FINAL SUMMARY ==========")
print("Figures generated:", 5)
print("Output files:", 10)
print("Output directory:", output)
print("PASS: dataset visualization completed.")

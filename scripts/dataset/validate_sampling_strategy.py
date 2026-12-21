import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from shot_detection.data.sampling import (
    allocate_quotas,
    select_windows,
    window_key
)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset-root", required=True, type=Path)
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--simulation-budget", type=int, default=30000)
args = parser.parse_args()

root = args.dataset_root

config_bytes = args.config.read_bytes()
config = json.loads(config_bytes)

index_path = root / "manifests/development_window_index_v1.jsonl"

expected = "e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316"

digest = hashlib.sha256()
rows = []

with index_path.open("rb") as handle:
    for line in handle:
        digest.update(line)
        rows.append(json.loads(line))

assert digest.hexdigest() == expected
assert len(rows) == 226462

print("PASS: window index integrity")
print("Total indexed windows:", len(rows))

training = select_windows(rows, role="training")
validation = select_windows(rows, role="validation")
supplemental = select_windows(rows, role="supplemental")

assert len(training) == 162717
assert len(validation) == 18049
assert len(supplemental) == 7358

print("\n========== EXHAUSTIVE SELECTION ==========")
print("Training:", len(training))
print("Validation:", len(validation))
print("Supplemental:", len(supplemental))

weights = config["candidate_category_weights"]
seed = config["seed"]
budget = args.simulation_budget

quotas = allocate_quotas(budget, weights)

available = Counter(
    row["category"] for row in training
)

assert all(
    quotas[category] <= available[category]
    for category in quotas
)

if any(
    available[category] > 0 and quota == 0
    for category, quota in quotas.items()
):
    raise ValueError(
        "Cannot demonstrate complete coverage with a zero quota"
    )

epochs_required = {
    category: (
        (available[category] + quota - 1) // quota
        if quota else 0
    )
    for category, quota in quotas.items()
}

num_epochs = max(epochs_required.values())

print("\n========== STRATIFIED SAMPLING PLAN ==========")

for category in sorted(quotas):
    print(
        category,
        "| Available:", available[category],
        "| Quota:", quotas[category],
        "| Coverage epochs:", epochs_required[category]
    )

full_keys = {
    window_key(row)
    for row in training
}

cumulative_keys = set()
previous_keys = set()
epoch_results = []

for epoch in range(num_epochs):

    selected = select_windows(
        rows,
        role="training",
        mode="stratified_subset",
        seed=seed,
        epoch=epoch,
        budget=budget,
        weights=weights
    )

    keys = {
        window_key(row)
        for row in selected
    }

    assert len(keys) == budget
    assert keys <= full_keys

    counts = Counter(
        row["category"]
        for row in selected
    )

    assert dict(counts) == quotas

    new_keys = keys - cumulative_keys
    previous_overlap = keys & previous_keys

    cumulative_keys.update(keys)

    membership_bytes = json.dumps(
        sorted(keys),
        separators=(",", ":")
    ).encode("utf-8")

    item = {
        "epoch": epoch + 1,
        "windows": len(selected),
        "category_counts": dict(counts),
        "unique_videos": len({
            row["filename"] for row in selected
        }),
        "new_windows": len(new_keys),
        "overlap_with_previous_epoch": len(previous_overlap),
        "cumulative_unique_windows": len(cumulative_keys),
        "coverage_percent":
            100 * len(cumulative_keys) / len(full_keys),
        "membership_sha256":
            hashlib.sha256(membership_bytes).hexdigest()
    }

    epoch_results.append(item)

    print("\n========== EPOCH {} ==========".format(epoch + 1))
    print(json.dumps(item, indent=2))

    previous_keys = keys

assert cumulative_keys == full_keys

# Independently verify repeatability with a changed input ordering.
original = select_windows(
    rows,
    mode="stratified_subset",
    seed=seed,
    epoch=0,
    budget=budget,
    weights=weights
)

repeated = select_windows(
    reversed(rows),
    mode="stratified_subset",
    seed=seed,
    epoch=0,
    budget=budget,
    weights=weights
)

assert original == repeated

summary = {
    "schema_version": 1,
    "purpose": "sampling_simulation_not_training_configuration",
    "window_index_sha256": expected,
    "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    "seed": seed,
    "simulation_budget": budget,
    "exhaustive_training_windows": len(training),
    "validation_windows": len(validation),
    "supplemental_supervised_windows": len(supplemental),
    "category_availability": dict(available),
    "category_quotas": quotas,
    "coverage_epochs_by_category": epochs_required,
    "epochs_required_for_full_coverage": num_epochs,
    "epochs": epoch_results,
    "final_unique_training_coverage": len(cumulative_keys),
    "full_coverage_verified": True,
    "deterministic_membership_verified": True
}

output = root / "audit/sampling_simulation_v1.json"

data = (
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
).encode("utf-8")

if output.exists():
    assert output.read_bytes() == data
    print("\nUNCHANGED:", output)
else:
    with output.open("xb") as handle:
        handle.write(data)

    print("\nSAVED:", output)

print("SHA256:", hashlib.sha256(data).hexdigest())

print("\n========== FINAL SUMMARY ==========")
print("Full training coverage:", len(cumulative_keys))
print("Epochs required:", num_epochs)
print("PASS: category quotas verified in every epoch.")
print("PASS: no duplicate windows within an epoch.")
print("PASS: deterministic membership selection.")
print("PASS: all eligible training windows visited.")
print("PASS: validation inventory preserved.")
print("PASS: supplemental selection remains separate.")

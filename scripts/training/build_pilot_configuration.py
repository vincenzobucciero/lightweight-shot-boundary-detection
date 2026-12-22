import hashlib
import json
from pathlib import Path
from collections import defaultdict, Counter

root = Path.home() / "datasets/clipshots"

data = (root / "manifests/development_split_v1.jsonl").read_bytes()

assert hashlib.sha256(data).hexdigest() == (
    "1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff"
)

rows = [json.loads(line) for line in data.splitlines()]

def select(role, budget):
    groups = defaultdict(list)

    for row in rows:
        if row["role"] != role:
            continue

        n = row["decoded_frames"]

        length = (
            0 if n < 512 else
            1 if n < 2048 else
            2 if n < 8192 else 3
        )

        groups[(row["category"], length)].append(row)

    total = sum(len(group) for group in groups.values())

    quotas = {
        key: budget * len(group) // total
        for key, group in groups.items()
    }

    remaining = budget - sum(quotas.values())

    ranked_groups = sorted(
        groups,
        key=lambda key: (
            -(budget * len(groups[key]) % total),
            key
        )
    )

    for key in ranked_groups[:remaining]:
        quotas[key] += 1

    selected = []

    for key, group in sorted(groups.items()):
        ranked = sorted(
            group,
            key=lambda row: (
                hashlib.sha256(
                    ("42:" + row["filename"]).encode()
                ).hexdigest(),
                row["filename"]
            )
        )

        selected.extend(ranked[:quotas[key]])

    assert len(selected) == budget

    print("\n==========", role.upper(), "==========")
    print("Videos:", len(selected))
    print("Frames:", sum(r["decoded_frames"] for r in selected))
    print("Categories:", dict(Counter(r["category"] for r in selected)))

    return sorted([
        [r["source_split"], r["filename"]]
        for r in selected
    ])

training = select("training", 96)
validation = select("validation", 24)

assert not set(map(tuple, training)) & set(map(tuple, validation))

with open("configs/training/smoke_v1.json") as f:
    config = json.load(f)

config["experiment_type"] = "pilot"
config["epochs"] = 3
config["batch_size"] = 16
config["dataset"]["training_video_keys"] = training
config["dataset"]["validation_video_keys"] = validation
config["checkpoint"]["every_batches"] = 50
config["logging"]["every_batches"] = 10

path = Path("configs/training/pilot_v1.json")
payload = json.dumps(config, indent=4, sort_keys=True) + "\n"

if path.exists():
    assert path.read_text() == payload
else:
    path.write_text(payload)

print("\nSAVED:", path)
print("SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())
print("PASS: deterministic pilot configuration created.")

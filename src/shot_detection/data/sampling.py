"""Deterministic membership selection for temporal training windows."""

import hashlib
import json
from collections import defaultdict


CATEGORIES = (
    "reference_negative_only",
    "hard_only",
    "gradual_only",
    "both"
)

DEFAULT_WEIGHTS = {
    "reference_negative_only": 40,
    "hard_only": 30,
    "gradual_only": 20,
    "both": 10
}


def window_key(row):
    return (
        row["source_split"],
        row["filename"],
        row["core_start"]
    )


def allocate_quotas(budget, weights):

    if type(budget) is not int or budget <= 0:
        raise ValueError("Budget must be a positive integer")

    if set(weights) != set(CATEGORIES):
        raise ValueError("Unexpected category weights")

    if any(type(w) is not int or w < 0 for w in weights.values()):
        raise ValueError("Weights must be nonnegative integers")

    if sum(weights.values()) != 100:
        raise ValueError("Category weights must sum to 100")

    quotas = {
        category: budget * weights[category] // 100
        for category in CATEGORIES
    }

    remainders = {
        category: budget * weights[category] % 100
        for category in CATEGORIES
    }

    remaining = budget - sum(quotas.values())

    ranked = sorted(
        CATEGORIES,
        key=lambda c: (-remainders[c], c)
    )

    for category in ranked[:remaining]:
        quotas[category] += 1

    return quotas


def seeded_rank(row, seed):
    payload = json.dumps(
        [seed, *window_key(row)],
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def select_windows(
    rows,
    role="training",
    mode="exhaustive",
    seed=42,
    epoch=0,
    budget=None,
    weights=None
):
    """Select unique window memberships.

    Stratified subsets rotate through a fixed seed-ranked pool.
    Returned windows are grouped by video to support efficient
    decoding. Model-batch shuffling is a separate concern.
    """

    expected_sources = {
        "training": "train",
        "validation": "train",
        "supplemental": "only_gradual"
    }

    if role not in expected_sources:
        raise ValueError("Unsupported sampling role")

    if mode not in ("exhaustive", "stratified_subset"):
        raise ValueError("Unsupported sampling mode")

    if type(seed) is not int:
        raise ValueError("Seed must be an integer")

    if type(epoch) is not int or epoch < 0:
        raise ValueError("Epoch must be a nonnegative integer")

    if role != "training" and mode != "exhaustive":
        raise ValueError(
            "Stratified sampling is restricted to training"
        )

    eligible = []
    seen = set()

    for row in rows:
        if row["role"] != role:
            continue

        if row["source_split"] != expected_sources[role]:
            raise ValueError("Unexpected source split")

        key = window_key(row)

        if key in seen:
            raise ValueError("Duplicate window identity")

        seen.add(key)

        category = row["category"]

        if category not in (*CATEGORIES, "no_supervision"):
            raise ValueError("Unknown sampling category")

        if role == "supplemental" and category == "reference_negative_only":
            raise ValueError("Unexpected supplemental negative window")

        if role != "validation" and category == "no_supervision":
            continue

        eligible.append(row)

    if mode == "exhaustive":

        if budget is not None:
            raise ValueError(
                "Exhaustive mode must not specify a budget"
            )

        return sorted(eligible, key=window_key)

    if budget is None:
        raise ValueError("Stratified mode requires a budget")

    if weights is None:
        weights = DEFAULT_WEIGHTS

    quotas = allocate_quotas(budget, weights)

    pools = defaultdict(list)

    for row in eligible:
        pools[row["category"]].append(row)

    selected = []

    for category, quota in quotas.items():

        if quota == 0:
            continue

        pool = sorted(
            pools[category],
            key=lambda r: (seeded_rank(r, seed), window_key(r))
        )

        capacity = len(pool)

        if quota > capacity:
            raise ValueError(
                "Budget exceeds available unique windows in "
                + category
            )

        start = (epoch * quota) % capacity

        for offset in range(quota):
            selected.append(
                pool[(start + offset) % capacity]
            )

    if len(selected) != budget:
        raise RuntimeError("Incorrect sampling budget")

    if len({window_key(r) for r in selected}) != budget:
        raise RuntimeError("Duplicate sampled windows")

    return sorted(selected, key=window_key)

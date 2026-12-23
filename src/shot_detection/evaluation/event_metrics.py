"""One-to-one maximum-cardinality matching of inclusive closed intervals."""

from collections import deque


HARD = "hard_cut"
GRADUAL = "gradual_transition"


def reference_events(intervals, frame_count):
    """Keep geometrically valid source annotations, count excluded records."""
    events = []
    invalid = 0
    for interval in intervals:
        if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                or any(type(v) is not int for v in interval)
                or not 0 <= interval[0] < interval[1] < frame_count):
            invalid += 1
            continue
        begin, end = interval
        events.append({"begin": begin, "end": end,
                       "type": HARD if end - begin == 1 else GRADUAL})
    return sorted(events, key=lambda e: (e["begin"], e["end"])), invalid


def coordinates(events):
    result = sorted((e["begin"], e["end"]) for e in events)
    if any(type(a) is not int or type(b) is not int or not 0 <= a < b
           for a, b in result):
        raise ValueError("Invalid closed event coordinates")
    return result


def disjoint_interiors(intervals):
    return all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))


def maximum_matches(predicted, reference):
    """Fast ordered matching for intervals with disjoint interiors.

    For general overlapping intervals, use deterministic augmenting paths
    on the bipartite overlap graph. This avoids counting aliases twice.
    """
    p, r = coordinates(predicted), coordinates(reference)
    if disjoint_interiors(p) and disjoint_interiors(r):
        i = j = count = 0
        while i < len(p) and j < len(r):
            if p[i][1] < r[j][0]:
                i += 1
            elif r[j][1] < p[i][0]:
                j += 1
            else:
                count += 1
                i += 1
                j += 1
        return count

    adjacency = [[j for j, (c, d) in enumerate(r) if a <= d and c <= b]
                 for a, b in p]
    p_match = [-1] * len(p)
    r_match = [-1] * len(r)
    count = 0
    for source in range(len(p)):
        queue = deque([source])
        seen_p = {source}
        parent_r = {}
        free = -1
        while queue and free < 0:
            node = queue.popleft()
            for other in adjacency[node]:
                if other in parent_r:
                    continue
                parent_r[other] = node
                matched = r_match[other]
                if matched < 0:
                    free = other
                    break
                if matched not in seen_p:
                    seen_p.add(matched)
                    queue.append(matched)
        if free >= 0:
            count += 1
            other = free
            while other >= 0:
                node = parent_r[other]
                previous = p_match[node]
                p_match[node] = other
                r_match[other] = node
                other = previous
    return count


def counts(predicted, reference):
    tp = maximum_matches(predicted, reference)
    return (tp, len(predicted) - tp, len(reference) - tp)


def metrics(tp, fp, fn):
    """Dataset-level micro aggregation; undefined denominators map to zero."""
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def typed_counts(predicted, reference):
    return {
        kind: counts([e for e in predicted if e["type"] == kind],
                     [e for e in reference if e["type"] == kind])
        for kind in (HARD, GRADUAL)
    }


def typed_summary(hard, gradual):
    h = metrics(*map(int, hard))
    g = metrics(*map(int, gradual))
    total = metrics(*(int(a) + int(b) for a, b in zip(hard, gradual)))
    return {HARD: h, GRADUAL: g, "all_typed": total,
            "macro_f1": (h["f1"] + g["f1"]) / 2}

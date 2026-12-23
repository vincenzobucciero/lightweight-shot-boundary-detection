import unittest
import itertools

import numpy as np

from shot_detection.inference.postprocessing import decode_events, HARD, GRADUAL
from shot_detection.evaluation.event_metrics import (
    maximum_matches, counts, typed_counts, typed_summary, reference_events
)


def event(a, b, kind=HARD):
    return {"begin": a, "end": b, "type": kind}


def coords(events):
    return [(e["type"], e["begin"], e["end"]) for e in events]


def brute(p, r):
    # Independent exhaustive tiny matching, used only in unit tests.
    def visit(i, used):
        if i == len(p):
            return 0
        best = visit(i + 1, used)
        a, b = p[i]["begin"], p[i]["end"]
        for j, e in enumerate(r):
            if j not in used and a <= e["end"] and e["begin"] <= b:
                best = max(best, 1 + visit(i + 1, used | {j}))
        return best
    return visit(0, set())


class EventEvaluationTests(unittest.TestCase):
    def fresh(self):
        return np.zeros((12, 2))

    def test_hard_tie_and_boundaries(self):
        p = self.fresh()
        p[0, :] = 1
        p[3:6, 0] = [.7, .9, .9]
        p[-1, 0] = .9
        self.assertEqual(coords(decode_events(p)),
                         [(HARD, 3, 4), (HARD, 10, 11)])

    def test_gradual_singleton_and_conflict(self):
        p = self.fresh()
        p[2:8, 1] = .8
        p[4, 0] = .9
        p[10, 1] = .8
        self.assertEqual(coords(decode_events(p)),
                         [(GRADUAL, 1, 3), (HARD, 3, 4), (GRADUAL, 4, 7)])

    def test_merge_and_confidence(self):
        p = self.fresh()
        p[2:4, 1] = p[5:7, 1] = .8
        merged = decode_events(p, max_gap=1)
        self.assertEqual(coords(merged), [(GRADUAL, 1, 6)])
        self.assertAlmostEqual(merged[0]["confidence"], .64)
        self.assertEqual(len(decode_events(p)), 2)

    def test_empty_short_and_invalid(self):
        self.assertEqual(decode_events(np.ones((1, 2))), [])
        self.assertEqual(decode_events(self.fresh()), [])
        p = self.fresh()
        p[3, 0] = np.nan
        with self.assertRaises(ValueError):
            decode_events(p)

    def test_touching_closed_endpoints(self):
        self.assertEqual(counts([event(1, 2)], [event(2, 3)]), (1, 0, 0))
        self.assertEqual(counts([event(1, 2)], [event(3, 4)]), (0, 1, 1))

    def test_one_prediction_not_two_matches(self):
        self.assertEqual(counts([event(1, 10)],
                                [event(2, 3), event(7, 8)]), (1, 0, 1))

    def test_two_predictions_not_one_double_match(self):
        self.assertEqual(counts([event(2, 3), event(7, 8)],
                                [event(1, 10)]), (1, 1, 0))

    def test_wrong_type_and_agnostic(self):
        p, r = [event(1, 2)], [event(1, 4, GRADUAL)]
        self.assertEqual(typed_counts(p, r),
                         {HARD: (0, 1, 0), GRADUAL: (0, 0, 1)})
        self.assertEqual(maximum_matches(p, r), 1)

    def test_maximum_matching_against_brute_force(self):
        pool = [event(a, b) for a in range(4) for b in range(a + 1, 5)]
        choices = list(itertools.combinations(pool, 2))
        for p in choices:
            for r in choices:
                self.assertEqual(maximum_matches(p, r), brute(p, r))

    def test_reference_filter_and_micro(self):
        r, invalid = reference_events([[0, 1], [1, 4], [4, 4], [4, 6]], 6)
        self.assertEqual(invalid, 2)
        self.assertEqual(coords(r), [(HARD, 0, 1), (GRADUAL, 1, 4)])
        s = typed_summary((2, 1, 0), (1, 0, 1))
        self.assertAlmostEqual(s["macro_f1"], (.8 + 2/3) / 2)
        self.assertAlmostEqual(s["all_typed"]["f1"], .75)


if __name__ == "__main__":
    unittest.main()

"""Adversarial and reference-equivalence tests for diagnostic pair identities."""
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/evaluation"))
from analyze_errors import match_pairs, typed_pairs, reason, duration_bin, iou
from shot_detection.evaluation.event_metrics import counts, typed_counts, HARD, GRADUAL


def e(a,b):
    return {"begin":a,"end":b,"type":HARD if b-a==1 else GRADUAL}


class ErrorAnalysisTests(unittest.TestCase):
    def test_inclusive_endpoint_overlap(self):
        self.assertEqual(match_pairs([e(0,1)],[e(1,2)]),[(0,0)])

    def test_reassignment_and_nonunique_matches(self):
        p=[e(0,10),e(3,4)]
        r=[e(3,4),e(8,9)]
        pairs=match_pairs(p,r)
        self.assertEqual(len(pairs),2)
        self.assertEqual(set(pairs),{(0,1),(1,0)})

    def test_duplicates(self):
        self.assertEqual(len(match_pairs([e(2,3)],[e(2,3),e(2,3)])),1)

    def test_empty(self):
        self.assertEqual(match_pairs([],[e(1,2)]),[])
        self.assertEqual(match_pairs([e(1,2)],[]),[])

    def test_random_reference_equivalence(self):
        rng=random.Random(42)
        for _ in range(600):
            def events():
                return [e(a,a+rng.randint(1,10)) for a in
                        [rng.randint(0,40) for _ in range(rng.randint(0,15))]]
            p,r=events(),events()
            pairs=match_pairs(p,r)
            self.assertEqual(len(pairs),counts(p,r)[0])
            self.assertEqual(len({i for i,j in pairs}),len(pairs))
            self.assertEqual(len({j for i,j in pairs}),len(pairs))
            tp=typed_counts(p,r)
            got=typed_pairs(p,r)
            for k in (HARD,GRADUAL):
                self.assertEqual(sum(p[i]["type"]==k for i,j in got),tp[k][0])

    def test_taxonomy_priority(self):
        self.assertEqual(reason(e(2,3),[e(2,7),e(3,4)]),"same_type_overlap_unmatched")
        self.assertEqual(reason(e(2,3),[e(2,7)]),"opposite_type_overlap")
        self.assertEqual(reason(e(2,3),[e(8,9)]),"near_without_overlap")
        self.assertEqual(reason(e(2,3),[e(9,10)]),"distant_without_overlap")
        self.assertEqual(reason(e(2,3),[]),"no_events")

    def test_duration_boundaries(self):
        self.assertEqual([duration_bin(e(0,n)) for n in (2,5,6,15,16,30,31,60,61)],
                         ["2-5","2-5","6-15","6-15","16-30","16-30","31-60","31-60","61+"])

    def test_closed_interval_iou(self):
        self.assertAlmostEqual(iou(e(0,1),e(1,2)),1/3)
        self.assertEqual(iou(e(0,1),e(2,4)),0)


if __name__=="__main__":
    unittest.main()

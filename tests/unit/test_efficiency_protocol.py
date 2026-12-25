"""Pure-CPU tests for the predeclared timing sample and aggregation."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts/evaluation"))
from measure_efficiency import select_sample,stats,digest_json

class EfficiencyProtocolTests(unittest.TestCase):
    def setUp(self):
        self.videos=[{"id":str(i),"source_split":"train","filename":"v%03d"%i,
                      "frame_count":i+1} for i in range(364)]

    def test_stable_sample_and_quartiles(self):
        selected=select_sample(self.videos)
        self.assertEqual(selected,select_sample(list(reversed(self.videos))))
        self.assertEqual(len({v["id"] for v in selected}),12)
        self.assertEqual([sum(q*91<=int(v["id"])<(q+1)*91 for v in selected)
                          for q in range(4)],[3]*4)

    def test_invalid_small_or_duplicate_membership(self):
        with self.assertRaises(RuntimeError):
            select_sample(self.videos[:11])
        with self.assertRaises(RuntimeError):
            select_sample(self.videos+[self.videos[0]])

    def test_stats(self):
        self.assertEqual(stats([10.,20.,30.])["median"],20.)
        self.assertEqual(stats([10.,20.,30.])["sample_std"],10.)
        with self.assertRaises(RuntimeError):
            stats([float("nan")])

    def test_digest_key_order_invariant(self):
        self.assertEqual(digest_json({"a":1,"b":2}),digest_json({"b":2,"a":1}))

if __name__=="__main__":
    unittest.main()

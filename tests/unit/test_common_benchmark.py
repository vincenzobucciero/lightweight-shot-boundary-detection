"""Pure-CPU checks for inference protocol guards (no dataset or model access)."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/evaluation"))
from run_common_benchmark import authorize, validate_events, verify_config_values, inventory


class CommonBenchmarkTests(unittest.TestCase):
    def test_explicit_authorization_required(self):
        with self.assertRaises(RuntimeError):
            authorize("official_test", None, "digest", "commit")

    def test_invalid_authorization_rejected_before_smoke_access(self):
        with patch("run_common_benchmark.read_json", return_value={"official_test_authorized": True}):
            with self.assertRaises(RuntimeError):
                authorize("official_test", Path("authorization.json"), "digest", "commit")

    def test_smoke_no_authorization(self):
        self.assertIsNone(authorize("validation_smoke", None, "digest", "commit"))

    def test_no_threshold_override(self):
        cfg = {"methods": {"B01": {"selected_threshold": 35.0},
                           "B02": {"selected_threshold": .2},
                           "M01": {"hard_threshold": .9, "gradual_threshold": .7,
                                   "maximum_merge_gap": 2}}}
        verify_config_values(cfg)
        cfg["methods"]["B02"]["selected_threshold"] = .5
        with self.assertRaises(RuntimeError):
            verify_config_values(cfg)

    def test_valid_shared_endpoint(self):
        validate_events([{"begin": 0, "end": 1, "type": "hard_cut"},
                         {"begin": 1, "end": 4, "type": "gradual_transition"}], 5)

    def test_invalid_prediction_geometry(self):
        with self.assertRaises(RuntimeError):
            validate_events([{"begin": 1, "end": 4, "type": "hard_cut"}], 5)
        with self.assertRaises(RuntimeError):
            validate_events([{"begin": 1, "end": 5, "type": "gradual_transition"}], 5)

    def test_interior_overlap_rejected(self):
        with self.assertRaises(RuntimeError):
            validate_events([{"begin": 0, "end": 3, "type": "gradual_transition"},
                             {"begin": 2, "end": 3, "type": "hard_cut"}], 5)

    def test_smoke_selection_distinct_and_development_only(self):
        videos = [{"id": "a", "filename": "a", "frame_count": 1, "references": []},
                  {"id": "b", "filename": "b", "frame_count": 132,
                   "references": [{"type": "hard_cut"}, {"type": "gradual_transition"}]},
                  {"id": "c", "filename": "c", "frame_count": 140,
                   "references": [{"type": "gradual_transition"}]}]
        with patch("run_common_benchmark.validation_inventory", return_value=(videos, {})):
            self.assertEqual([v["id"] for v in inventory("validation_smoke", Path("/unused"), {})],
                             ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()

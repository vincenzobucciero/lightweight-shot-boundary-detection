import unittest
import numpy as np
from shot_detection.evaluation.baseline_events import cuts_to_events, scenes_to_events


class BaselineEventTests(unittest.TestCase):
    def test_cuts(self):
        self.assertEqual(cuts_to_events([8, 3], 10), [
            {"begin": 2, "end": 3, "type": "hard_cut"},
            {"begin": 7, "end": 8, "type": "hard_cut"}])

    def test_invalid_cuts(self):
        for cuts in ([0], [10], [3, 3]):
            with self.assertRaises(ValueError):
                cuts_to_events(cuts, 10)

    def test_scene_mapping(self):
        self.assertEqual(scenes_to_events(np.array([[0, 3], [4, 7], [10, 12]]), 13), [
            {"begin": 3, "end": 4, "type": "hard_cut"},
            {"begin": 7, "end": 10, "type": "gradual_transition"}])

    def test_no_transition(self):
        self.assertEqual(scenes_to_events([[0, 0]], 1), [])
        self.assertEqual(scenes_to_events([[0, 99]], 100), [])
        self.assertEqual(cuts_to_events([], 1), [])

    def test_invalid_scenes(self):
        for scenes in ([[0, 3], [3, 8]], [[0, 10]], [[-1, 0]], []):
            with self.assertRaises(ValueError):
                scenes_to_events(scenes, 10)
        with self.assertRaises(TypeError):
            scenes_to_events([[0., 3.]], 10)

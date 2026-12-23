"""Cross-check production event decoding against the Phase 06 reference."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from shot_detection.inference.postprocessing import decode_events

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / "scripts/inference/validate_transition_postprocessing_reference.py"
    spec = importlib.util.spec_from_file_location("phase06_reference", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    config_path = ROOT / "configs/model/transition_postprocessing_v1.json"
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == (
        "eedbd7ffb61d023ef5ee9fbdeb7d3a7eec6b7cd3cb12125a5debaeb49db03800")
    config = json.loads(config_path.read_text())
    rng = np.random.default_rng(42)
    checks = 0
    for n in (1, 2, 12, 131, 256, 1024):
        for repeat in range(10):
            p = rng.random((n, 2))
            if repeat % 2:
                p = np.round(p, 1)
            if repeat % 3:
                p = p.astype(np.float32)
            for h in (0.1, 0.5, 0.95):
                for g in (0.05, 0.5, 0.9):
                    for gap in (0, 1, 2):
                        candidate = deepcopy(config)
                        candidate["hard_cut"]["threshold"] = h
                        candidate["gradual_transition"]["threshold"] = g
                        candidate["gradual_transition"]["maximum_merge_gap"] = gap
                        expected = reference.decode_reference(p, candidate)
                        actual = decode_events(p, h, g, gap)
                        assert reference.event_coordinates(expected) == reference.event_coordinates(actual)
                        assert np.allclose([e["confidence"] for e in actual],
                                           [e["confidence"] for e in expected],
                                           atol=1e-10, rtol=0)
                        checks += 1
    print("PASS: production/reference equivalence across %d cases" % checks)


if __name__ == "__main__":
    main()

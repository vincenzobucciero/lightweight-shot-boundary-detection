"""Validate verified runtime configuration handling."""

import json
import math
import shutil
import tempfile

from dataclasses import asdict
from pathlib import Path

import torch

from shot_detection.models.configuration import (
    DESIGN_PATH,
    build_model_and_loss,
    load_model_configuration
)


ROOT = Path(__file__).resolve().parents[2]

torch.manual_seed(42)
torch.set_num_threads(2)


print("========== VERIFIED RUNTIME CONFIGURATION ==========")

model, criterion, config = build_model_and_loss(ROOT)

print(json.dumps(asdict(config), indent=2))

assert config.trainable_parameters == 183474
assert config.feature_receptive_field == 125
assert config.raw_frame_receptive_field == 126

print("PASS: architecture artifacts verified.")
print("PASS: configuration-backed model construction.")
print("PASS: parameter count and receptive field.")


print("\n========== CONFIGURED FORWARD PASS ==========")

model.eval()

frames = torch.randint(
    0, 256,
    (1, 8, 3, 36, 64),
    dtype=torch.uint8
)

input_mask = torch.ones(
    (1, 8),
    dtype=torch.bool
)

indices = torch.arange(
    8,
    dtype=torch.int64
).unsqueeze(0)

with torch.no_grad():
    logits = model(frames, input_mask, indices)

assert logits.shape == (1, 8, 2)
assert torch.isfinite(logits).all()

print("Output shape:", tuple(logits.shape))
print("PASS: configured model forward pass.")


print("\n========== CONFIGURED LOSS ==========")

logits = torch.zeros(
    (1, 2, 2),
    dtype=torch.float64
)

targets = torch.tensor(
    [[[1, 1], [0, 0]]],
    dtype=torch.float64
)

mask = torch.ones_like(
    targets,
    dtype=torch.bool
)

actual = criterion(logits, targets, mask).item()

expected = (
    (config.positive_weights[0] + 1)
    + (config.positive_weights[1] + 1)
) * math.log(2) / 4

assert math.isclose(
    actual,
    expected,
    rel_tol=1e-10,
    abs_tol=1e-10
)

print("Configured loss:", actual)
print("Analytical reference:", expected)
print("PASS: configured positive weights used by loss.")


print("\n========== INTEGRITY NEGATIVE CONTROLS ==========")

design = json.loads(
    (ROOT / DESIGN_PATH).read_text()
)

references = [
    DESIGN_PATH,
    design["preprocessing"]["path"],
    design["architecture_document"]["path"]
]

references.extend(
    reference["path"]
    for reference in design["components"].values()
)


def expect_failure(function, label, expected_exception):

    try:
        function()

    except expected_exception as error:
        print("PASS:", label, "-", str(error))

    else:
        raise AssertionError(
            "Expected failure: " + label
        )


with tempfile.TemporaryDirectory() as directory:

    temporary_root = Path(directory)

    for relative_path in references:

        destination = temporary_root / relative_path

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copyfile(
            ROOT / relative_path,
            destination
        )

    assert load_model_configuration(temporary_root) == config

    print("PASS: configuration resolves from relocated project root.")

    component_path = (
        temporary_root
        / design["components"]["temporal_tcn"]["path"]
    )

    original = component_path.read_bytes()

    component_path.write_bytes(original + b"\n")

    expect_failure(
        lambda: load_model_configuration(temporary_root),
        "Modified component rejected",
        ValueError
    )

    component_path.write_bytes(original)

    component_path.unlink()

    expect_failure(
        lambda: load_model_configuration(temporary_root),
        "Missing component rejected",
        FileNotFoundError
    )

    component_path.write_bytes(original)

    design_path = temporary_root / DESIGN_PATH

    altered_design = json.loads(design_path.read_text())
    altered_design["architecture_version"] = "v2"

    design_path.write_text(json.dumps(altered_design))

    expect_failure(
        lambda: load_model_configuration(temporary_root),
        "Modified architecture descriptor rejected",
        ValueError
    )


print("\n========== FINAL SUMMARY ==========")
print("PASS: verified runtime configuration loading.")
print("PASS: configuration-backed model and loss.")
print("PASS: repository artifact integrity enforcement.")
print("PASS: configuration relocation.")
print("PASS: configuration validation completed.")

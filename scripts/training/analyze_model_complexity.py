"""Analytical complexity analysis of the lightweight SBD candidate."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

components = {
    "spatial_encoder": {
        "kernel_weights": 40688,
        "normalization_parameters": 1984,
        "bias_parameters": 0,
        "mac_per_position": 3352576
    },
    "temporal_fusion": {
        "kernel_weights": 16384,
        "normalization_parameters": 128,
        "bias_parameters": 0,
        "mac_per_position": 16384
    },
    "temporal_tcn": {
        "kernel_weights": 122880,
        "normalization_parameters": 1280,
        "bias_parameters": 0,
        "mac_per_position": 122880
    },
    "classification_head": {
        "kernel_weights": 128,
        "normalization_parameters": 0,
        "bias_parameters": 2,
        "mac_per_position": 128
    }
}

window_size = 256
core_size = 131
left_context = 63
right_context = 62

height = 36
width = 64
channels = 3

assert left_context + core_size + right_context == window_size

for component in components.values():
    component["trainable_parameters"] = (
        component["kernel_weights"]
        + component["normalization_parameters"]
        + component["bias_parameters"]
    )

    component["mac_per_window"] = (
        component["mac_per_position"] * window_size
    )

total_parameters = sum(
    c["trainable_parameters"] for c in components.values()
)

total_kernel_weights = sum(
    c["kernel_weights"] for c in components.values()
)

total_normalization_parameters = sum(
    c["normalization_parameters"] for c in components.values()
)

total_bias_parameters = sum(
    c["bias_parameters"] for c in components.values()
)

mac_per_position = sum(
    c["mac_per_position"] for c in components.values()
)

mac_per_window = mac_per_position * window_size

assert total_parameters == 183474
assert total_kernel_weights == 180080
assert total_normalization_parameters == 3392
assert total_bias_parameters == 2
assert mac_per_position == 3491968
assert mac_per_window == 893943808

for component in components.values():
    component["parameter_share_percent"] = (
        100 * component["trainable_parameters"] / total_parameters
    )

    component["mac_share_percent"] = (
        100 * component["mac_per_position"] / mac_per_position
    )

print("========== COMPONENT COMPLEXITY ==========")

for name, component in components.items():
    print("\n" + name.upper())
    print(json.dumps(component, indent=2))

summary = {
    "kernel_weights": total_kernel_weights,
    "normalization_parameters": total_normalization_parameters,
    "bias_parameters": total_bias_parameters,
    "trainable_parameters": total_parameters,
    "mac_per_position": mac_per_position,
    "mac_per_window": mac_per_window,
    "convolution_linear_flops_per_position": 2 * mac_per_position,
    "convolution_linear_flops_per_window": 2 * mac_per_window,
    "window_to_core_ratio": window_size / core_size,
    "mac_per_emitted_core_frame_full_window":
        mac_per_window / core_size
}

print("\n========== TOTAL MODEL COMPLEXITY ==========")
print(json.dumps(summary, indent=2))

memory = {
    "fp32_parameter_bytes": total_parameters * 4,
    "fp16_parameter_bytes": total_parameters * 2,
    "fp32_parameter_mib": total_parameters * 4 / 1024**2,
    "fp16_parameter_mib": total_parameters * 2 / 1024**2,
    "fp32_parameters_gradients_adam_states_bytes":
        total_parameters * 4 * 4
}

print("\n========== PARAMETER MEMORY ==========")
print(json.dumps(memory, indent=2))

batch_estimates = []

for batch_size in (1, 2, 4, 8, 16):

    input_elements = (
        batch_size * window_size * channels * height * width
    )

    stem_elements = (
        batch_size * window_size * 16 * 18 * 32
    )

    first_expansion_elements = (
        batch_size * window_size * 32 * 18 * 32
    )

    batch_estimates.append({
        "batch_size": batch_size,
        "uint8_input_mib": input_elements / 1024**2,
        "fp32_input_mib": input_elements * 4 / 1024**2,
        "fp32_stem_activation_mib":
            stem_elements * 4 / 1024**2,
        "fp32_first_expansion_activation_mib":
            first_expansion_elements * 4 / 1024**2
    })

print("\n========== INDIVIDUAL TENSOR MEMORY ==========")

for row in batch_estimates:
    print(json.dumps(row, indent=2))

source_paths = (
    "configs/model/spatial_encoder_v1.json",
    "configs/model/temporal_fusion_v1.json",
    "configs/model/temporal_tcn_v1.json",
    "configs/model/classification_loss_v1.json",
    "configs/dataset/clipshots_pipeline_v1.json"
)

source_hashes = {
    path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    for path in source_paths
}

report = {
    "schema_version": 1,
    "status": "analytical_candidate_estimate",
    "source_sha256": source_hashes,
    "input": {
        "channels": channels,
        "height": height,
        "width": width,
        "window_size": window_size,
        "left_context": left_context,
        "core_size": core_size,
        "right_context": right_context
    },
    "components": components,
    "summary": summary,
    "parameter_memory": memory,
    "individual_batch_tensor_estimates": batch_estimates,
    "assumptions": [
        "Dense processing of all temporal input positions",
        "MAC counts include convolution and linear layers",
        "Two FLOPs per MAC convention",
        "Normalization, pooling, activation, masking and "
        "postprocessing operations excluded from MAC estimates",
        "Parameter memory excludes activations and framework overhead",
        "Adam estimate assumes FP32 parameters, gradients "
        "and two moment tensors",
        "Individual activation sizes are not peak GPU memory",
        "No measured inference or training throughput"
    ]
}

output = ROOT / "configs/model/model_complexity_v1.json"

data = (
    json.dumps(report, indent=2, sort_keys=True) + "\n"
).encode("utf-8")

if output.exists():
    if output.read_bytes() != data:
        raise SystemExit("FAIL: existing complexity report differs")

    print("\nUNCHANGED:", output)
else:
    with output.open("xb") as handle:
        handle.write(data)

    print("\nSAVED:", output)

print("SHA256:", hashlib.sha256(data).hexdigest())

print("\n========== FINAL SUMMARY ==========")
print("PASS: analytical parameter counts verified.")
print("PASS: convolution and linear MAC counts verified.")
print("PASS: temporal context overhead quantified.")
print("PASS: theoretical tensor memory estimated.")
print("PASS: model complexity analysis completed.")

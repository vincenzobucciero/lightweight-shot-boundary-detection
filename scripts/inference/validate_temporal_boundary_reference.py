"""Numerical reference for temporal padding and core stitching."""

import json
from pathlib import Path

import numpy as np

from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows
)


def relu6(x):
    return np.clip(x, 0.0, 6.0)


def layer_norm(x, gamma, beta):

    mean = x.mean(axis=-1, keepdims=True)

    variance = np.mean(
        (x - mean) ** 2,
        axis=-1,
        keepdims=True
    )

    return (
        (x - mean)
        / np.sqrt(variance + 1e-5)
        * gamma
        + beta
    )


def apply_mask(x, valid):

    return np.where(
        valid[:, None],
        x,
        0.0
    )


def dilated_convolution(x, kernel, dilation):

    length = x.shape[0]
    channels = kernel.shape[-1]

    output = np.zeros(
        (length, channels),
        dtype=x.dtype
    )

    for kernel_index, offset in enumerate(
        (-dilation, 0, dilation)
    ):

        start = max(0, -offset)

        end = min(
            length,
            length - offset
        )

        if start >= end:
            continue

        output[start:end] += (
            x[start + offset:end + offset]
            @ kernel[kernel_index]
        )

    return output


class TemporalReference:

    def __init__(
        self,
        embedding_dim,
        channels,
        dilations,
        seed
    ):

        rng = np.random.default_rng(seed)

        self.dilations = dilations

        self.fusion = rng.normal(
            0.0,
            0.2,
            size=(2 * embedding_dim, channels)
        )

        self.fusion_gamma = rng.normal(
            1.0,
            0.1,
            channels
        )

        self.fusion_beta = rng.normal(
            0.0,
            0.2,
            channels
        )

        self.blocks = []

        for dilation in dilations:

            block = {
                "dilation": dilation,
                "kernel1": rng.normal(
                    0.0, 0.2, (3, channels, channels)
                ),
                "kernel2": rng.normal(
                    0.0, 0.2, (3, channels, channels)
                ),
                "gamma1": rng.normal(1.0, 0.1, channels),
                "beta1": rng.normal(0.0, 0.2, channels),
                "gamma2": rng.normal(1.0, 0.1, channels),
                "beta2": rng.normal(0.0, 0.2, channels)
            }

            self.blocks.append(block)

        self.head = rng.normal(
            0.0, 0.2, (channels, 2)
        )

        self.head_bias = rng.normal(
            0.0, 0.1, 2
        )

    def forward(
        self,
        embeddings,
        frame_indices,
        intermediate_masking=True
    ):

        valid = frame_indices >= 0

        embeddings = apply_mask(
            embeddings,
            valid
        )

        differences = np.zeros_like(embeddings)

        adjacent = (
            valid[1:]
            & valid[:-1]
            & (
                frame_indices[1:]
                == frame_indices[:-1] + 1
            )
        )

        differences[1:] = np.where(
            adjacent[:, None],
            np.abs(
                embeddings[1:] - embeddings[:-1]
            ),
            0.0
        )

        x = np.concatenate(
            [embeddings, differences],
            axis=-1
        )

        x = x @ self.fusion

        x = relu6(layer_norm(
            x,
            self.fusion_gamma,
            self.fusion_beta
        ))

        x = apply_mask(x, valid)

        for block in self.blocks:

            residual = x

            y = dilated_convolution(
                x,
                block["kernel1"],
                block["dilation"]
            )

            y = relu6(layer_norm(
                y,
                block["gamma1"],
                block["beta1"]
            ))

            if intermediate_masking:
                y = apply_mask(y, valid)

            y = dilated_convolution(
                y,
                block["kernel2"],
                block["dilation"]
            )

            y = layer_norm(
                y,
                block["gamma2"],
                block["beta2"]
            )

            if intermediate_masking:
                y = apply_mask(y, valid)

            x = relu6(
                residual + y
            )

            x = apply_mask(x, valid)

        return (
            x @ self.head
            + self.head_bias
        )


def stitch_predictions(
    model,
    embeddings,
    spec,
    intermediate_masking=True
):

    n, embedding_dim = embeddings.shape

    output = np.empty(
        (n, 2),
        dtype=embeddings.dtype
    )

    coverage = np.zeros(
        n,
        dtype=np.int64
    )

    window_count = 0

    for window in iter_windows(n, spec):

        indices = window.frame_indices()
        valid = indices >= 0

        chunk = np.zeros(
            (spec.window_size, embedding_dim),
            dtype=embeddings.dtype
        )

        chunk[valid] = embeddings[
            indices[valid]
        ]

        predictions = model.forward(
            chunk,
            indices,
            intermediate_masking=intermediate_masking
        )

        local_start = window.local_core_start
        local_end = window.local_core_end

        expected_indices = np.arange(
            window.core_start,
            window.core_end
        )

        np.testing.assert_array_equal(
            indices[local_start:local_end],
            expected_indices
        )

        output[
            window.core_start:window.core_end
        ] = predictions[
            local_start:local_end
        ]

        coverage[
            window.core_start:window.core_end
        ] += 1

        window_count += 1

    assert np.all(coverage == 1)

    return output, window_count


def main():

    config = json.loads(
        Path(
            "configs/model/boundary_validation_v1.json"
        ).read_text()
    )

    tcn = json.loads(
        Path(
            "configs/model/temporal_tcn_v1.json"
        ).read_text()
    )

    reference = config["reference_validation"]

    seed = reference["seed"]

    embedding_dim = reference[
        "embedding_dimension"
    ]

    model = TemporalReference(
        embedding_dim=embedding_dim,
        channels=reference["temporal_channels"],
        dilations=tcn["dilations"],
        seed=seed
    )

    rng = np.random.default_rng(seed)

    spec = WindowSpec()

    negative_control_differences = []

    print("========== FULL / CHUNKED EQUIVALENCE ==========")

    for length in reference["video_lengths"]:

        embeddings = rng.normal(
            size=(length, embedding_dim)
        ).astype(np.float64)

        indices = np.arange(
            length,
            dtype=np.int64
        )

        full = model.forward(
            embeddings,
            indices
        )

        stitched, count = stitch_predictions(
            model,
            embeddings,
            spec
        )

        np.testing.assert_allclose(
            stitched,
            full,
            atol=reference["absolute_tolerance"],
            rtol=reference["relative_tolerance"]
        )

        max_error = float(
            np.max(
                np.abs(stitched - full)
            )
        )

        unmasked, _ = stitch_predictions(
            model,
            embeddings,
            spec,
            intermediate_masking=False
        )

        negative_difference = float(
            np.max(
                np.abs(unmasked - full)
            )
        )

        negative_control_differences.append(
            negative_difference
        )

        print(
            "Frames:", length,
            "| Windows:", count,
            "| Max error:", "{:.3e}".format(max_error),
            "| Unmasked control:",
                "{:.3e}".format(negative_difference),
            "| PASS"
        )

    assert max(negative_control_differences) > 1e-6

    print("\n========== FINAL SUMMARY ==========")

    print(
        "Sequence lengths verified:",
        len(reference["video_lengths"])
    )

    print("PASS: every real core position covered exactly once.")
    print("PASS: reference full/chunked logits equivalent.")
    print("PASS: negative control exposes boundary contamination.")
    print("PASS: temporal boundary reference validation completed.")


if __name__ == "__main__":
    main()

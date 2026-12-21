"""Verified runtime configuration for Lightweight SBD v1."""

import hashlib
import json

from dataclasses import dataclass
from pathlib import Path

from shot_detection.models.lightweight_sbd import LightweightSBD
from shot_detection.training.losses import MaskedBinaryCrossEntropy


DESIGN_PATH = "configs/model/lightweight_sbd_v1.json"

DESIGN_SHA256 = (
    "2a2b242daf74464cd65dda9d802049819"
    "a3fb0db713fb1a9ee7de672ce7790d0"
)


@dataclass(frozen=True)
class ModelConfiguration:
    architecture_version: str
    design_sha256: str

    embedding_dimension: int
    temporal_channels: int
    dilations: tuple

    positive_weights: tuple

    spatial_height: int
    spatial_width: int

    window_size: int
    left_context: int
    core_size: int
    right_context: int

    feature_receptive_field: int
    raw_frame_receptive_field: int

    trainable_parameters: int


def verified_bytes(project_root, relative_path, expected_sha256):
    """Read a repository artifact and verify its pinned checksum."""

    root = Path(project_root).resolve()
    relative = Path(relative_path)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid configuration artifact path")

    path = (root / relative).resolve()

    if not path.is_relative_to(root):
        raise ValueError("Configuration artifact escapes project root")

    data = path.read_bytes()

    actual = hashlib.sha256(data).hexdigest()

    if actual != expected_sha256:
        raise ValueError(
            "Checksum mismatch: " + relative_path
        )

    return data


def verified_reference(project_root, reference):
    return verified_bytes(
        project_root,
        reference["path"],
        reference["sha256"]
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_model_configuration(project_root):
    """Load and verify the supported immutable architecture design."""

    design = json.loads(
        verified_bytes(
            project_root,
            DESIGN_PATH,
            DESIGN_SHA256
        )
    )

    require(
        design["schema_version"] == 1,
        "Unsupported configuration schema"
    )

    require(
        design["architecture_version"] == "v1",
        "Unsupported architecture version"
    )

    components = {
        name: json.loads(
            verified_reference(project_root, reference)
        )
        for name, reference in design["components"].items()
    }

    preprocessing = json.loads(
        verified_reference(
            project_root,
            design["preprocessing"]
        )
    )

    verified_reference(
        project_root,
        design["architecture_document"]
    )

    spatial = components["spatial_encoder"]
    fusion = components["temporal_fusion"]
    temporal = components["temporal_tcn"]
    classification = components["classification_and_loss"]

    tensor = design["tensor_contract"]
    geometry = design["temporal_contract"]
    execution = preprocessing["execution"]

    embedding_dimension = spatial["embedding"]["output_features"]
    temporal_channels = temporal["channels"]
    dilations = tuple(temporal["dilations"])

    weights = tuple(
        classification["primary_loss"]["positive_weights"]
    )

    require(
        embedding_dimension
        == fusion["embedding_dimension"]
        == tensor["frame_embedding_dimension"]
        == 128,
        "Incompatible embedding dimensions"
    )

    require(
        temporal_channels
        == fusion["fusion"]["output_features"]
        == classification["classification_head"]["input_features"]
        == tensor["temporal_feature_dimension"]
        == 64,
        "Incompatible temporal dimensions"
    )

    require(
        dilations == (1, 2, 4, 8, 16),
        "Unsupported temporal dilation schedule"
    )

    require(
        fusion["fusion"]["input_features"]
        == 2 * embedding_dimension,
        "Incompatible temporal fusion input"
    )

    require(
        classification["classification_head"]["channels"]
        == ["hard_cut", "gradual_transition"],
        "Unexpected classification channels"
    )

    require(
        classification["classification_head"]["output_features"] == 2,
        "Unexpected classification output dimension"
    )

    require(
        len(weights) == 2 and all(w > 0 for w in weights),
        "Invalid positive class weights"
    )

    require(
        not classification["supplemental_experiment"][
            "enabled_in_primary_candidate"
        ],
        "Supplemental training is not supported by the primary candidate"
    )

    window_size = geometry["window_size"]
    left_context = geometry["left_context"]
    core_size = geometry["core_size"]
    right_context = geometry["right_context"]

    feature_rf = 1 + 4 * sum(dilations)
    raw_rf = feature_rf + 1

    require(
        (window_size, left_context, core_size, right_context)
        == (256, 63, 131, 62),
        "Unsupported temporal window geometry"
    )

    require(
        window_size == left_context + core_size + right_context,
        "Inconsistent temporal window geometry"
    )

    require(
        feature_rf == geometry["feature_receptive_field"]
        and raw_rf == geometry["raw_frame_receptive_field"],
        "Inconsistent receptive field"
    )

    require(
        left_context == (feature_rf - 1) // 2 + 1
        and right_context == (feature_rf - 1) // 2,
        "Insufficient temporal context"
    )

    height = spatial["input"]["height"]
    width = spatial["input"]["width"]

    require(
        (height, width) == (36, 64),
        "Unsupported spatial resolution"
    )

    require(
        tensor["input_shape"]
        == [None, window_size, 3, height, width],
        "Incompatible model input shape"
    )

    require(
        execution["spatial_height"] == height
        and execution["spatial_width"] == width
        and execution["window_frames"] == window_size
        and execution["left_context"] == left_context
        and execution["core_frames"] == core_size
        and execution["right_context"] == right_context,
        "Model and preprocessing configurations disagree"
    )

    expected_parameters = design["complexity"][
        "trainable_parameters"
    ]

    return ModelConfiguration(
        architecture_version="v1",
        design_sha256=DESIGN_SHA256,
        embedding_dimension=embedding_dimension,
        temporal_channels=temporal_channels,
        dilations=dilations,
        positive_weights=weights,
        spatial_height=height,
        spatial_width=width,
        window_size=window_size,
        left_context=left_context,
        core_size=core_size,
        right_context=right_context,
        feature_receptive_field=feature_rf,
        raw_frame_receptive_field=raw_rf,
        trainable_parameters=expected_parameters
    )


def build_model_and_loss(project_root):
    """Construct the verified v1 model and primary masked loss."""

    config = load_model_configuration(project_root)

    model = LightweightSBD(
        embedding_dimension=config.embedding_dimension,
        temporal_channels=config.temporal_channels,
        dilations=config.dilations
    )

    loss = MaskedBinaryCrossEntropy(
        positive_weights=config.positive_weights
    )

    actual_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    require(
        actual_parameters == config.trainable_parameters,
        "Implemented model parameter count does not match configuration"
    )

    require(
        model.feature_receptive_field
        == config.feature_receptive_field
        and model.raw_frame_receptive_field
        == config.raw_frame_receptive_field,
        "Implemented model receptive field does not match configuration"
    )

    return model, loss, config

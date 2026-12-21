"""Display-aware spatial preprocessing for shot boundary detection."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DisplayRatio:
    ratio: Fraction
    source: str
    sar_dar_disagreement: bool


@dataclass(frozen=True)
class LetterboxLayout:
    target_width: int
    target_height: int
    content_width: int
    content_height: int
    left: int
    top: int
    right: int
    bottom: int
    display_ratio: DisplayRatio


def validate_dimensions(width: int, height: int) -> None:
    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Dimensions must be positive integers")


def parse_ratio(value: Optional[str]) -> Optional[Fraction]:
    """Parse a positive aspect ratio; unavailable ratios return None."""

    if value is None:
        return None

    try:
        ratio = Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError, TypeError):
        return None

    return ratio if ratio > 0 else None


def resolve_display_ratio(
    width: int,
    height: int,
    sample_aspect_ratio: Optional[str] = None,
    display_aspect_ratio: Optional[str] = None
) -> DisplayRatio:

    validate_dimensions(width, height)

    encoded_ratio = Fraction(width, height)

    sar = parse_ratio(sample_aspect_ratio)
    dar = parse_ratio(display_aspect_ratio)

    if sar is not None:
        ratio = encoded_ratio * sar

        disagreement = (
            dar is not None
            and abs(float(ratio / dar) - 1.0) > 0.01
        )

        return DisplayRatio(
            ratio=ratio,
            source="DECLARED_SAR",
            sar_dar_disagreement=disagreement
        )

    if dar is not None:
        return DisplayRatio(
            ratio=dar,
            source="DECLARED_DAR_FALLBACK",
            sar_dar_disagreement=False
        )

    return DisplayRatio(
        ratio=encoded_ratio,
        source="ENCODED_RATIO_FALLBACK",
        sar_dar_disagreement=False
    )


def calculate_letterbox(
    display_ratio: DisplayRatio,
    target_width: int,
    target_height: int
) -> LetterboxLayout:

    validate_dimensions(target_width, target_height)

    w = display_ratio.ratio.numerator
    h = display_ratio.ratio.denominator

    if w <= 0 or h <= 0:
        raise ValueError("Display ratio must be positive")

    if w * target_height >= h * target_width:
        content_width = target_width
        content_height = max(
            1, (h * target_width + w // 2) // w
        )
    else:
        content_height = target_height
        content_width = max(
            1, (w * target_height + h // 2) // h
        )

    horizontal_padding = target_width - content_width
    vertical_padding = target_height - content_height

    left = horizontal_padding // 2
    top = vertical_padding // 2

    return LetterboxLayout(
        target_width=target_width,
        target_height=target_height,
        content_width=content_width,
        content_height=content_height,
        left=left,
        top=top,
        right=horizontal_padding - left,
        bottom=vertical_padding - top,
        display_ratio=display_ratio
    )


def validate_rgb_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray):
        raise TypeError("Frame must be a NumPy array")

    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.shape[0] == 0
        or frame.shape[1] == 0
    ):
        raise ValueError("Frame must have nonempty HWC RGB shape")

    if frame.dtype != np.uint8:
        raise TypeError("Frame dtype must be uint8")


def letterbox_rgb(
    frame: np.ndarray,
    target_width: int = 64,
    target_height: int = 36,
    sample_aspect_ratio: Optional[str] = None,
    display_aspect_ratio: Optional[str] = None,
    padding_value: int = 0
) -> Tuple[np.ndarray, LetterboxLayout]:
    """Resize an RGB uint8 frame into a fixed letterboxed canvas.

    Aspect-ratio metadata must refer to the current decoded frame
    orientation. Rotation handling belongs to the video decoder.
    """

    validate_rgb_frame(frame)
    validate_dimensions(target_width, target_height)

    if type(padding_value) is not int or not 0 <= padding_value <= 255:
        raise ValueError("Padding value must be an integer in [0, 255]")

    height, width = frame.shape[:2]

    ratio = resolve_display_ratio(
        width,
        height,
        sample_aspect_ratio,
        display_aspect_ratio
    )

    layout = calculate_letterbox(
        ratio,
        target_width,
        target_height
    )

    if (
        layout.content_width <= width
        and layout.content_height <= height
    ):
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR

    resized = cv2.resize(
        frame,
        (layout.content_width, layout.content_height),
        interpolation=interpolation
    )

    output = np.full(
        (target_height, target_width, 3),
        padding_value,
        dtype=np.uint8
    )

    y = layout.top
    x = layout.left

    output[
        y:y + layout.content_height,
        x:x + layout.content_width
    ] = resized

    return output, layout


def normalize_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB to float32 RGB in the range [0, 1]."""

    validate_rgb_frame(frame)

    return frame.astype(np.float32) / np.float32(255.0)

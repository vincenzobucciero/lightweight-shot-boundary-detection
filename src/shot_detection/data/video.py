"""Sequential FFmpeg video decoding with frame-level geometry checks."""

import json
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np

from shot_detection.data.spatial import (
    validate_dimensions,
    letterbox_rgb
)


@dataclass(frozen=True)
class VideoGeometry:
    width: int
    height: int
    stream_index: int
    sample_aspect_ratio: Optional[str]
    display_aspect_ratio: Optional[str]


def parse_video_geometry(stream):

    width = stream["width"]
    height = stream["height"]

    validate_dimensions(width, height)

    rotation_tag = stream.get("tags", {}).get("rotate")

    if rotation_tag is not None and float(rotation_tag) % 360 != 0:
        raise ValueError("Declared rotation requires explicit handling")

    for item in stream.get("side_data_list", []):

        kind = item.get("side_data_type", "").lower()

        if "display matrix" in kind:
            raise ValueError(
                "Display transformation requires explicit handling"
            )

        if float(item.get("rotation", 0)) % 360 != 0:
            raise ValueError(
                "Declared rotation requires explicit handling"
            )

    return VideoGeometry(
        width=width,
        height=height,
        stream_index=stream["index"],
        sample_aspect_ratio=stream.get("sample_aspect_ratio"),
        display_aspect_ratio=stream.get("display_aspect_ratio")
    )


def probe_video(path, ffprobe="ffprobe"):

    result = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_streams",
            "-of", "json",
            str(path)
        ],
        capture_output=True,
        text=True,
        timeout=30
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFprobe failed: " + result.stderr
        )

    streams = json.loads(result.stdout)["streams"]

    if len(streams) != 1:
        raise ValueError("Expected exactly one selected video stream")

    return parse_video_geometry(streams[0])


def read_header_line(stream):

    for _ in range(16):

        line = stream.readline(256)

        if not line or not line.endswith(b"\n"):
            raise EOFError("Incomplete PPM header")

        line = line.strip()

        if line and not line.startswith(b"#"):
            return line

    raise ValueError("Excessive PPM header length")


def read_exact(stream, size):

    chunks = []
    remaining = size

    while remaining:

        data = stream.read(remaining)

        if not data:
            raise EOFError("Truncated frame payload")

        chunks.append(data)
        remaining -= len(data)

    return b"".join(chunks)


def read_ppm_frame(stream, expected_width, expected_height):
    """Read one P6 RGB frame from FFmpeg image2pipe output."""

    magic = stream.readline(256)

    if magic == b"":
        return None

    if magic.strip() != b"P6":
        raise ValueError("Expected binary P6 PPM image")

    dimensions = read_header_line(stream).split()

    if len(dimensions) != 2:
        raise ValueError("Invalid PPM dimensions")

    width, height = map(int, dimensions)

    validate_dimensions(width, height)

    if (
        width != expected_width
        or height != expected_height
    ):
        raise ValueError(
            "Unexpected decoded frame geometry: {}x{}".format(
                width, height
            )
        )

    max_value = int(read_header_line(stream))

    if max_value != 255:
        raise ValueError("Expected 8-bit RGB image")

    data = read_exact(
        stream, width * height * 3
    )

    return np.frombuffer(
        data, dtype=np.uint8
    ).reshape(height, width, 3)


def iter_decoded_frames(
    path,
    geometry,
    expected_frames,
    ffmpeg="ffmpeg"
):
    """Yield sequential RGB frames without temporal resampling.

    Full frame-count validation is performed when the iterator
    is consumed through its natural end.
    """

    if type(expected_frames) is not int or expected_frames <= 0:
        raise ValueError("Expected frame count must be positive")

    command = [
        ffmpeg,
        "-v", "error",
        "-xerror",
        "-nostdin",
        "-threads", "1",
        "-noautorotate",
        "-i", str(path),
        "-map", "0:{}".format(geometry.stream_index),
        "-an",
        "-sn",
        "-dn",
        "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24",
        "-c:v", "ppm",
        "-threads", "1",
        "-f", "image2pipe",
        "pipe:1"
    ]

    with tempfile.TemporaryFile() as error_file:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=error_file
        )

        count = 0

        try:
            while True:

                frame = read_ppm_frame(
                    process.stdout,
                    geometry.width,
                    geometry.height
                )

                if frame is None:
                    break

                count += 1

                if count > expected_frames:
                    raise RuntimeError(
                        "Decoder produced excess frames"
                    )

                yield frame

            return_code = process.wait()

            if return_code != 0:
                error_file.seek(0)
                message = error_file.read().decode(
                    "utf-8", errors="replace"
                )

                raise RuntimeError(
                    "FFmpeg decoding failed: " + message
                )

            if count != expected_frames:
                raise RuntimeError(
                    "Decoded {} frames; expected {}".format(
                        count, expected_frames
                    )
                )

        finally:
            process.stdout.close()

            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def iter_preprocessed_frames(
    path,
    geometry,
    expected_frames,
    target_width=64,
    target_height=36,
    padding_value=0,
    ffmpeg="ffmpeg"
):

    frames = iter_decoded_frames(
        path,
        geometry,
        expected_frames,
        ffmpeg=ffmpeg
    )

    try:
        for frame in frames:

            processed, _ = letterbox_rgb(
                frame,
                target_width=target_width,
                target_height=target_height,
                sample_aspect_ratio=geometry.sample_aspect_ratio,
                display_aspect_ratio=geometry.display_aspect_ratio,
                padding_value=padding_value
            )

            yield processed

    finally:
        frames.close()

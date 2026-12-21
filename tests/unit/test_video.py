import io
import unittest

import numpy as np

from shot_detection.data.video import (
    parse_video_geometry,
    read_exact,
    read_ppm_frame
)


def make_ppm(width, height, payload):
    header = "P6\n{} {}\n255\n".format(
        width, height
    ).encode("ascii")

    return header + payload


class VideoDecoderTests(unittest.TestCase):

    def test_valid_ppm_frame(self):
        payload = bytes(range(12))

        stream = io.BytesIO(make_ppm(2, 2, payload))

        frame = read_ppm_frame(stream, 2, 2)

        self.assertEqual(frame.shape, (2, 2, 3))
        self.assertEqual(frame.dtype, np.uint8)

        self.assertEqual(
            frame.flatten().tolist(),
            list(range(12))
        )

    def test_multiple_ppm_frames(self):
        first = make_ppm(2, 2, bytes([10] * 12))
        second = make_ppm(2, 2, bytes([20] * 12))

        stream = io.BytesIO(first + second)

        a = read_ppm_frame(stream, 2, 2)
        b = read_ppm_frame(stream, 2, 2)

        self.assertTrue(np.all(a == 10))
        self.assertTrue(np.all(b == 20))
        self.assertIsNone(read_ppm_frame(stream, 2, 2))

    def test_empty_stream(self):
        self.assertIsNone(
            read_ppm_frame(io.BytesIO(b""), 2, 2)
        )

    def test_invalid_magic(self):
        with self.assertRaises(ValueError):
            read_ppm_frame(
                io.BytesIO(b"P3\n2 2\n255\n"),
                2, 2
            )

    def test_wrong_geometry(self):
        stream = io.BytesIO(
            make_ppm(3, 2, bytes(18))
        )

        with self.assertRaises(ValueError):
            read_ppm_frame(stream, 2, 2)

    def test_truncated_payload(self):
        stream = io.BytesIO(
            make_ppm(2, 2, bytes(5))
        )

        with self.assertRaises(EOFError):
            read_ppm_frame(stream, 2, 2)

    def test_truncated_header(self):
        with self.assertRaises(EOFError):
            read_ppm_frame(
                io.BytesIO(b"P6\n2 2\n"),
                2, 2
            )

    def test_unsupported_bit_depth(self):
        with self.assertRaises(ValueError):
            read_ppm_frame(
                io.BytesIO(b"P6\n2 2\n65535\n"),
                2, 2
            )

    def test_exact_payload_read(self):
        self.assertEqual(
            read_exact(io.BytesIO(b"abcdef"), 6),
            b"abcdef"
        )

    def test_ppm_header_comment(self):
        stream = io.BytesIO(
            b"P6\n# comment\n2 2\n255\n" + bytes(12)
        )

        frame = read_ppm_frame(stream, 2, 2)

        self.assertEqual(frame.shape, (2, 2, 3))

    def test_geometry_metadata(self):
        geometry = parse_video_geometry({
            "width": 128,
            "height": 128,
            "index": 0,
            "sample_aspect_ratio": "16:9"
        })

        self.assertEqual(geometry.width, 128)
        self.assertEqual(geometry.sample_aspect_ratio, "16:9")

    def test_rotation_tag_rejected(self):
        with self.assertRaises(ValueError):
            parse_video_geometry({
                "width": 128,
                "height": 128,
                "index": 0,
                "tags": {"rotate": "90"}
            })

    def test_display_matrix_rejected(self):
        with self.assertRaises(ValueError):
            parse_video_geometry({
                "width": 128,
                "height": 128,
                "index": 0,
                "side_data_list": [
                    {
                        "side_data_type": "Display Matrix",
                        "rotation": -90
                    }
                ]
            })


if __name__ == "__main__":
    unittest.main()

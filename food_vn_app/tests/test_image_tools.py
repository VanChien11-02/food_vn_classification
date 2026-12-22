from io import BytesIO
import unittest
from unittest.mock import patch

from food_vn_app import image_tools

import cv2
import numpy as np
from PIL import Image

from food_vn_app.pipeline import extract_rgb


def encode(image, file_format, **options):
    output = BytesIO()
    image.save(output, format=file_format, **options)
    return output.getvalue()


class ImageToolsTests(unittest.TestCase):
    def test_task4b_filters_start_from_unchanged_rgb(self):
        rgb = np.random.default_rng(42).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        original = rgb.copy()
        for method in ("gamma", "clahe", "canny", "unsharp", "median"):
            with self.subTest(method=method):
                result = image_tools.task4b_image(rgb, method)
                self.assertEqual(result.shape, original.shape)
                self.assertEqual(result.dtype, np.uint8)
                self.assertFalse(np.array_equal(result, original))
                np.testing.assert_array_equal(rgb, original)
        gray = np.full_like(rgb, 64)
        expected = round(255 * (64 / 255) ** 0.8)
        np.testing.assert_array_equal(image_tools.task4b_image(gray, "gamma"), np.full_like(gray, expected))
        np.testing.assert_array_equal(image_tools.task4b_image(gray, "unsharp"), gray)
        np.testing.assert_array_equal(image_tools.task4b_image(rgb, "median"), cv2.medianBlur(rgb, 3))
        with self.assertRaises(ValueError):
            image_tools.task4b_image(rgb, "unknown")

    def test_decoder_matches_task2_for_grayscale_alpha_and_oriented_jpeg(self):
        portrait = Image.new("RGB", (3, 7), (200, 20, 100))
        exif = portrait.getexif()
        exif[274] = 6
        for image, file_format in (
            (Image.new("L", (3, 7), 148), "PNG"),
            (Image.new("RGBA", (3, 7), (210, 7, 110, 0)), "PNG"),
            (portrait, "JPEG"),
        ):
            with self.subTest(mode=image.mode, format=file_format):
                options = {"exif": exif.tobytes()} if file_format == "JPEG" else {}
                data = encode(image, file_format, **options)
                expected = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR),
                    cv2.COLOR_BGR2RGB,
                )
                np.testing.assert_array_equal(image_tools.read_rgb_image(data), expected)
                if file_format == "JPEG":
                    self.assertEqual(expected.shape, (3, 7, 3))

    def test_rejects_invalid_inputs_before_decoding(self):
        valid = encode(Image.new("RGB", (12, 12)), "PNG")
        with patch.object(image_tools, "MAX_PIXELS", 32):
            with self.assertRaisesRegex(ValueError, "điểm ảnh"):
                image_tools.read_rgb_image(valid)
        for data in (b"not an image", valid[:20], encode(Image.new("RGB", (2, 2)), "GIF")):
            with self.subTest(data=data[:8]), self.assertRaises(ValueError):
                image_tools.read_rgb_image(data)

    def test_processing_views_and_descriptor_preserve_expected_shapes(self):
        gray = (np.indices((120, 101)).sum(axis=0) % 256).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        expected_keys = (
            "resize", "gray", "hue", "saturation", "value", "histogram", "clahe",
            "gaussian", "sobel", "canny", "fft", "hog",
        )
        views = image_tools.processing_views(rgb)
        self.assertEqual(tuple(views), expected_keys)
        self.assertEqual(views["resize"].shape, (224, 224, 3))
        self.assertEqual(views["clahe"].shape, views["resize"].shape)
        self.assertEqual(views["histogram"].shape, (256,))
        self.assertEqual(int(views["histogram"].sum()), 224 * 224)
        self.assertEqual(views["gray"].shape, (224, 224))
        self.assertEqual(views["hog"].shape, (128, 128))
        self.assertTrue(all(v.dtype == np.uint8 for k, v in views.items() if k != "histogram"))
        self.assertEqual(int(views["fft"][112, 112]), 255)
        self.assertEqual({name: a.size for name, a in extract_rgb(rgb).items()},
                         {"hsv": 32, "hog": 1764, "fft": 16})

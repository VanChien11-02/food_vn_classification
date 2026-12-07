"""Decode user-supplied images and prepare the processing tab."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .pipeline import (
    GRAY_SIZE, HSV_SIZE, canny, enhance_value, fft_spectrum, hog_descriptor,
    resize_rgb, rgb_to_hsv, smooth, sobel, to_gray,
)

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def read_rgb_image(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Ảnh phải lớn hơn 0 byte và không vượt quá 10 MB.")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Ảnh vượt quá 20 triệu điểm ảnh.")
            image.verify()
    except Image.DecompressionBombError as error:
        raise ValueError("Ảnh vượt quá 20 triệu điểm ảnh.") from error
    except (OSError, SyntaxError) as error:
        raise ValueError("Không đọc được ảnh. Hãy chọn một ảnh JPG hoặc PNG hợp lệ.") from error

    # Use the same color and orientation flags as the Task 2 file decoder.
    try:
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("Không giải mã được ảnh JPG hoặc PNG.") from error
    if bgr is None:
        raise ValueError("Không giải mã được ảnh JPG hoặc PNG.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def processing_views(rgb: np.ndarray) -> dict[str, np.ndarray]:
    resized = resize_rgb(rgb, HSV_SIZE)
    gray = to_gray(resized)
    hue, saturation, value = cv2.split(rgb_to_hsv(resized))
    _, _, gradient, _ = sobel(gray)
    _, spectrum, _ = fft_spectrum(gray)
    _, hog_image = hog_descriptor(to_gray(resize_rgb(rgb, GRAY_SIZE)), visualize=True)

    return {
        "resize": resized,
        "gray": gray,
        "hue": cv2.convertScaleAbs(hue, alpha=255 / 179),
        "saturation": saturation,
        "value": value,
        "histogram": np.bincount(gray.ravel(), minlength=256),
        "clahe": enhance_value(resized, "clahe"),
        "gaussian": smooth(gray, "gaussian"),
        "sobel": cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
        "canny": canny(gray),
        "fft": cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
        "hog": cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
    }

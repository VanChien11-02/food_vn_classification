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


def task4b_image(rgb224: np.ndarray, method: str) -> np.ndarray:
    """Apply one Task 4B transform to the resized RGB baseline, before normalization."""
    if rgb224.shape != (224, 224, 3) or rgb224.dtype != np.uint8:
        raise ValueError("Task 4B cần ảnh RGB uint8 224 × 224.")
    if method == "clahe":
        return enhance_value(rgb224, "clahe")
    if method == "canny":
        return cv2.cvtColor(canny(to_gray(rgb224)), cv2.COLOR_GRAY2RGB)
    if method == "gamma":
        return enhance_value(rgb224, "gamma", gamma=0.8)
    if method == "unsharp":
        hsv = rgb_to_hsv(rgb224)
        value = hsv[:, :, 2].astype(np.float64)
        padded = np.pad(value, 16, mode="reflect")
        # Unshifted FFT grid, Gaussian cutoff D0 = 40 bins, gain k = 1.
        freq = np.fft.fftfreq(256) * 256
        distance_sq = freq[:, None] ** 2 + freq[None, :] ** 2
        low_pass = np.exp(-distance_sq / (2 * 40.0 ** 2))
        blurred = np.fft.ifft2(low_pass * np.fft.fft2(padded)).real[16:-16, 16:-16]
        sharp = value + (value - blurred)
        hsv[:, :, 2] = np.rint(np.clip(sharp, 0, 255)).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if method == "median":
        return cv2.medianBlur(rgb224, 3)
    raise ValueError("Phương pháp tiền xử lý không hợp lệ.")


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

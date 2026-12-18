"""OpenCV-backed preprocessing and augmentation helpers.

Keeping these operations in OpenCV (rather than torchvision.transforms) makes
the preprocessing pipeline identical in Python training and in any downstream
OpenCV-based deployment code.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def letterbox(
    image: np.ndarray,
    size: int,
    color: tuple = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize while preserving aspect ratio, then pad to a square canvas.

    Returns the padded image, the scale factor, and the (dx, dy) padding so
    callers can transform ground-truth boxes with the same parameters.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV is required for the data pipeline")
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((size, size, image.shape[2]), color, dtype=image.dtype)
    dx = (size - new_width) // 2
    dy = (size - new_height) // 2
    canvas[dy : dy + new_height, dx : dx + new_width] = resized
    return canvas, scale, (dx, dy)


def random_flip(
    image: np.ndarray,
    boxes: np.ndarray,
    probability: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally flip image and pixel-space xyxy boxes together."""
    generator = rng if rng is not None else np.random.default_rng()
    if generator.random() >= probability:
        return image, boxes.copy()
    flipped = np.ascontiguousarray(image[:, ::-1])
    width = image.shape[1]
    mirrored = boxes.copy()
    x1, x2 = mirrored[:, 0].copy(), mirrored[:, 2].copy()
    mirrored[:, 0] = width - x2
    mirrored[:, 2] = width - x1
    return flipped, mirrored


def color_jitter(
    image: np.ndarray,
    brightness: float = 0.25,
    contrast: float = 0.25,
    saturation: float = 0.25,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Random brightness/contrast in BGR and saturation in HSV."""
    generator = rng if rng is not None else np.random.default_rng()
    result = image.astype(np.float32)

    if brightness > 0:
        result *= generator.uniform(1 - brightness, 1 + brightness)
    if contrast > 0:
        mean = result.mean(axis=(0, 1), keepdims=True)
        result = (result - mean) * generator.uniform(
            1 - contrast, 1 + contrast
        ) + mean
    result = np.clip(result, 0, 255).astype(np.uint8)

    if saturation > 0 and cv2 is not None:
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= generator.uniform(1 - saturation, 1 + saturation)
        result = cv2.cvtColor(
            np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR
        )
    return result


def normalize_image(image: np.ndarray) -> np.ndarray:
    """HWC uint8 BGR -> CHW float32 scaled to [0, 1] in RGB order."""
    rgb = image[:, :, ::-1] if image.shape[2] >= 3 else image
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0

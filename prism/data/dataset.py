"""A self-contained synthetic detection dataset.

Random rectangles and ellipses are drawn on noisy backgrounds. This keeps the
project fully runnable without downloading external datasets while still
exercising the complete training loop, matching loss and inference path.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import color_jitter, letterbox, normalize_image, random_flip

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class SyntheticShapes(Dataset):
    """Generate coloured shapes with normalized ``(cx, cy, w, h)`` boxes."""

    def __init__(
        self,
        num_samples: int = 1500,
        image_size: int = 128,
        num_classes: int = 3,
        seed: int = 42,
        augment: bool = True,
    ) -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV is required for the synthetic dataset")
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.samples = [self._render_one() for _ in range(num_samples)]

    def _render_one(self):
        rng = self.rng
        height = int(rng.integers(96, 161))
        width = int(rng.integers(96, 161))
        image = rng.integers(30, 90, size=(height, width, 3), dtype=np.uint8)
        noise = rng.normal(0, 6, size=image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        boxes, labels = [], []
        for _ in range(int(rng.integers(1, 5))):
            label = int(rng.integers(0, self.num_classes))
            box_width = int(rng.integers(16, max(17, width // 2)))
            box_height = int(rng.integers(16, max(17, height // 2)))
            x1 = int(rng.integers(0, max(1, width - box_width)))
            y1 = int(rng.integers(0, max(1, height - box_height)))
            x2, y2 = x1 + box_width, y1 + box_height
            colour = tuple(int(v) for v in rng.integers(120, 255, size=3))
            if label % 3 == 0:
                cv2.rectangle(image, (x1, y1), (x2, y2), colour, -1)
            elif label % 3 == 1:
                cv2.circle(
                    image,
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    max(4, min(box_width, box_height) // 2),
                    colour,
                    -1,
                )
            else:
                cv2.ellipse(
                    image,
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    (max(4, box_width // 2), max(4, box_height // 2)),
                    float(rng.integers(0, 180)),
                    0,
                    360,
                    colour,
                    -1,
                )
            boxes.append([x1, y1, x2, y2])
            labels.append(label)
        return image, np.asarray(boxes, dtype=np.float32), np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        image, boxes, labels = self.samples[index]
        rng = np.random.default_rng(index * 7919 + 13)

        if self.augment:
            image, boxes = random_flip(image, boxes, rng=rng)
            image = color_jitter(image, rng=rng)

        padded, scale, (dx, dy) = letterbox(image, self.image_size)
        boxes = boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + dx
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + dy
        boxes /= self.image_size

        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        sizes = boxes[:, 2:] - boxes[:, :2]
        normalized = np.concatenate([centers, sizes], axis=1).astype(np.float32)

        tensor_image = torch.from_numpy(normalize_image(padded))
        target = {
            "boxes": torch.from_numpy(normalized),
            "labels": torch.from_numpy(labels.copy()),
        }
        return tensor_image, target


def collate_fn(batch):
    """Stack images while keeping variable-size target lists as a Python list."""
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets

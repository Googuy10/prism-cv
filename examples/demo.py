"""End-to-end demo: synthetic image -> detector -> OpenCV visualisation.

Runs without a checkpoint (random weights) so it always executes; pass
``--checkpoint`` from ``train_synthetic.py`` to see trained predictions.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from prism.data import SyntheticShapes, draw_detections
from prism.models import PrismDetector

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("OpenCV is required for the demo") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="demo_result.png")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    model = PrismDetector(num_classes=3, width_mult=0.25).eval()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])

    dataset = SyntheticShapes(num_samples=8, image_size=128, seed=5, augment=False)
    image, boxes, labels = dataset.samples[args.index]
    tensor = torch.from_numpy(
        dataset.__getitem__(args.index)[0].numpy()[None, ...]
    )

    with torch.no_grad():
        predictions = model.predict(tensor, threshold=0.5)

    height, width = image.shape[:2]
    normalized = predictions["boxes"].numpy()
    centers = normalized[:, :2] * np.array([width, height])
    sizes = normalized[:, 2:] * np.array([width, height])
    pixel_boxes = np.concatenate(
        [centers - sizes / 2, centers + sizes / 2], axis=1
    )

    annotated = draw_detections(
        image,
        pixel_boxes,
        predictions["scores"].numpy(),
        predictions["labels"].numpy(),
        class_names=["rectangle", "circle", "ellipse"],
    )
    cv2.imwrite(args.output, annotated)
    print(f"ground-truth objects : {len(boxes)}")
    print(f"detections           : {len(pixel_boxes)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

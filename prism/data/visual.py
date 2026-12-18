"""OpenCV visualisation utilities for detections and videos."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

_DEFAULT_COLORS = [
    (255, 0, 0),
    (0, 200, 0),
    (0, 0, 255),
    (255, 165, 0),
    (200, 0, 200),
    (0, 200, 200),
]


def draw_detections(
    image: np.ndarray,
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float] | None = None,
    labels: Sequence[int] | None = None,
    class_names: Sequence[str] | None = None,
    threshold: float = 0.3,
) -> np.ndarray:
    """Draw pixel-space xyxy boxes with labels and confidence scores."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required for visualisation")
    canvas = image.copy()
    for index, box in enumerate(boxes):
        score = float(scores[index]) if scores is not None else 1.0
        if score < threshold:
            continue
        label = int(labels[index]) if labels is not None else 0
        color = _DEFAULT_COLORS[label % len(_DEFAULT_COLORS)]
        x1, y1, x2, y2 = (int(round(float(value))) for value in box[:4])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        name = class_names[label] if class_names else str(label)
        caption = f"{name} {score:.2f}" if scores is not None else name
        cv2.putText(
            canvas,
            caption,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def overlay_video(
    video_path: str,
    detect: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    output_path: str,
    frame_stride: int = 2,
) -> int:
    """Run ``detect(frame) -> (boxes_xyxy, scores, labels)`` over a video and
    write the annotated result. Returns the number of processed frames."""
    if cv2 is None:
        raise RuntimeError("OpenCV is required for video processing")
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {video_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            boxes, scores, labels = detect(frame)
            writer.write(draw_detections(frame, boxes, scores, labels))
            count += 1
            for _ in range(frame_stride - 1):
                if not capture.grab():
                    break
    finally:
        capture.release()
        writer.release()
    return count

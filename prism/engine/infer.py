"""Python wrapper around the dependency-free C++ inference engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import _C
from ..data.augment import normalize_image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class NativeTinyEngine:
    """Load exported weights and run the native engine on images/tensors."""

    def __init__(self, weight_path: str | Path) -> None:
        if _C is None:
            raise RuntimeError("prism._C is required for native inference")
        self._weight_path = str(weight_path)
        self._engine = _C.Engine()
        if not self._engine.load(self._weight_path):
            raise RuntimeError(
                f"failed to load {self._weight_path}: {self._engine.last_error()}"
            )

    @property
    def loaded(self) -> bool:
        return self._engine.loaded()

    def parameter_names(self) -> list[str]:
        return self._engine.parameter_names()

    def predict_chw(self, tensor: np.ndarray) -> np.ndarray:
        """Run on a flat or CHW float32 array and return class logits."""
        array = np.ascontiguousarray(tensor, dtype=np.float32).reshape(-1)
        return np.asarray(self._engine.predict(array))

    def predict_image(self, image_bgr: np.ndarray, size: int = 32) -> np.ndarray:
        """Resize with OpenCV, normalize to RGB/CHW, then run inference."""
        if cv2 is None:
            raise RuntimeError("OpenCV is required for image inference")
        resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
        return self.predict_chw(normalize_image(resized))

    def describe(self) -> str:
        return _C.describe_weights(self._weight_path)

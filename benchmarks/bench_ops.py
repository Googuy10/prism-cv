"""Micro-benchmarks: native SIMD kernels versus a NumPy implementation.

Run with::

    python benchmarks/bench_ops.py
"""

from __future__ import annotations

import timeit

import numpy as np

from prism import _C


def numpy_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised baseline written in NumPy, used only as a reference."""
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    area_a = np.maximum(0, a[:, 2] - a[:, 0]) * np.maximum(0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def measure(function, repeats: int) -> float:
    return timeit.timeit(function, number=repeats) / repeats * 1e6


def main() -> None:
    if _C is None:
        raise SystemExit("prism._C is required to run benchmarks")
    rng = np.random.default_rng(0)
    anchors = rng.uniform(0, 60, size=(64, 4)).astype(np.float32)
    anchors[:, 2:] += rng.uniform(2, 12, size=(64, 2)).astype(np.float32)
    candidates = rng.uniform(0, 60, size=(256, 4)).astype(np.float32)
    candidates[:, 2:] += rng.uniform(2, 12, size=(256, 2)).astype(np.float32)

    repeats = 300
    native = measure(lambda: _C.iou_matrix(anchors, candidates), repeats)
    baseline = measure(lambda: numpy_iou_matrix(anchors, candidates), repeats)

    reference = numpy_iou_matrix(anchors, candidates)
    actual = _C.iou_matrix(anchors, candidates)
    np.testing.assert_allclose(actual, reference, atol=1e-5)

    print(f"backend           : {_C.simd_backend()}")
    print(f"matrix size       : {anchors.shape[0]} x {candidates.shape[0]}")
    print(f"native  (AVX C++) : {native:8.1f} us/call")
    print(f"baseline (NumPy)  : {baseline:8.1f} us/call")
    print(f"speedup           : {baseline / native:8.2f}x")
    print(f"numerical error   : {np.max(np.abs(actual - reference)):.2e}")


if __name__ == "__main__":
    main()

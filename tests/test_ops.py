"""Tests for the SIMD post-processing kernels."""

from __future__ import annotations

import numpy as np
import pytest

from prism import _C

pytestmark = pytest.mark.skipif(_C is None, reason="native extension not built")


def test_iou_and_giou():
    a = np.array([0, 0, 2, 2], dtype=np.float32)
    b = np.array([1, 1, 3, 3], dtype=np.float32)
    disjoint = np.array([10, 10, 12, 12], dtype=np.float32)
    assert _C.iou(a, a) == pytest.approx(1.0, abs=1e-6)
    assert _C.iou(a, b) == pytest.approx(1 / 7, abs=1e-6)
    assert _C.iou(a, disjoint) == pytest.approx(0.0, abs=1e-6)
    assert _C.giou(a, disjoint) < 0


def test_iou_matrix_matches_pairwise():
    rng = np.random.default_rng(3)
    boxes = rng.uniform(0, 20, size=(17, 4)).astype(np.float32)
    boxes[:, 2:] += rng.uniform(1, 5, size=(17, 2))
    for generalized in (False, True):
        matrix = _C.iou_matrix(boxes[:5], boxes, generalized)
        assert matrix.shape == (5, 17)
        function = _C.giou if generalized else _C.iou
        for i in range(5):
            for j in range(17):
                assert matrix[i, j] == pytest.approx(
                    function(boxes[i], boxes[j]), abs=1e-5
                )


def test_topk_and_softmax():
    values = np.array([0.1, 0.9, 0.3, 0.7, 0.5], dtype=np.float32)
    assert _C.topk(values, 3) == [1, 3, 4]
    logits = np.array([[1, 2, 3], [3, 2, 1]], dtype=np.float32)
    probabilities = _C.softmax_rows(logits)
    np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1], atol=1e-6)
    assert probabilities[0, 2] > probabilities[0, 1] > probabilities[0, 0]


def test_nms():
    boxes = np.array(
        [[0, 0, 2, 2], [1, 1, 3, 3], [10, 10, 12, 12]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.1], dtype=np.float32)
    assert _C.nms(boxes, scores, 0.1) == [0, 2]


def test_backend_name():
    assert _C.simd_backend() in {"AVX2", "scalar"}

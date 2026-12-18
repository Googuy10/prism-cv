"""End-to-end tests: dataset, weight format and native engine parity."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from prism import _C
from prism.data import SyntheticShapes, collate_fn, letterbox
from prism.data.augment import normalize_image
from prism.engine import NativeTinyEngine, export_tinynet
from prism.models import TinyNet


def test_letterbox_preserves_aspect_ratio():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    padded, scale, (dx, dy) = letterbox(image, 128)
    assert padded.shape == (128, 128, 3)
    assert scale == pytest.approx(1.28)
    assert dy > dx


def test_synthetic_dataset_shapes():
    data = SyntheticShapes(num_samples=4, image_size=128, num_classes=3, seed=7)
    loader = DataLoader(data, batch_size=2, collate_fn=collate_fn)
    images, targets = next(iter(loader))
    assert tuple(images.shape) == (2, 3, 128, 128)
    assert len(targets) == 2
    for target in targets:
        assert target["boxes"].shape[1] == 4
        assert torch.all(target["boxes"][:, :2] >= 0)
        assert torch.all(target["boxes"][:, :2] <= 1)


def test_weight_round_trip(tmp_path):
    if _C is None:
        pytest.skip("native extension not built")
    path = tmp_path / "weights.prism"
    original = {"a": np.arange(6, dtype=np.float32).reshape(2, 3)}
    _C.save_weights(str(path), original)
    loaded = _C.load_weights(str(path))
    np.testing.assert_allclose(loaded["a"], original["a"])
    assert "a" in _C.describe_weights(str(path))


def test_native_engine_matches_pytorch(tmp_path):
    if _C is None:
        pytest.skip("native extension not built")
    torch.manual_seed(0)
    model = TinyNet().eval()
    path = tmp_path / "tinynet.prism"
    export_tinynet(model, path)

    engine = NativeTinyEngine(path)
    assert engine.loaded
    assert len(engine.parameter_names()) == 8

    sample = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = model(sample).numpy()[0]
    actual = engine.predict_chw(sample[0].numpy())
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_normalize_image_channel_order():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # BGR blue
    normalized = normalize_image(image)
    assert normalized.shape == (3, 4, 4)
    assert normalized[2].max() == pytest.approx(1.0)  # blue becomes red channel

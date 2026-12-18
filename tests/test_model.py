"""Model architecture and set-prediction loss tests."""

from __future__ import annotations

import torch

from prism.models import PrismDetector, SetCriterion, build_2d_sincos


def make_batch(batch_size=2, num_objects=2, num_classes=3):
    images = torch.randn(batch_size, 3, 128, 128)
    targets = []
    for _ in range(batch_size):
        boxes = torch.rand(num_objects, 4) * 0.3 + 0.1
        boxes[:, 2:] += boxes[:, :2] * 0
        boxes[:, 2:] = torch.clamp(boxes[:, 2:], 0.01, 0.9)
        labels = torch.randint(0, num_classes, (num_objects,))
        targets.append({"boxes": boxes, "labels": labels})
    return images, targets


def test_positional_encoding_shape():
    encoding = build_2d_sincos(7, 9, 32)
    assert tuple(encoding.shape) == (7, 9, 32)


def test_detector_forward_shapes():
    model = PrismDetector(num_classes=3, width_mult=0.25).eval()
    images, _ = make_batch()
    with torch.no_grad():
        outputs = model(images)
    assert tuple(outputs["pred_logits"].shape) == (2, 64, 4)
    assert tuple(outputs["pred_boxes"].shape) == (2, 64, 4)
    assert torch.all(outputs["pred_boxes"] >= 0)
    assert torch.all(outputs["pred_boxes"] <= 1)


def test_loss_is_differentiable():
    torch.manual_seed(0)
    model = PrismDetector(num_classes=3, width_mult=0.25).train()
    criterion = SetCriterion(num_classes=3)
    images, targets = make_batch()
    losses = criterion(model(images), targets)
    assert set(losses) == {"loss_ce", "loss_bbox", "loss_giou"}
    assert all(torch.isfinite(value) for value in losses.values())
    assert losses["loss_bbox"].item() > 0
    sum(losses.values()).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_nms_free_prediction():
    model = PrismDetector(num_classes=3, width_mult=0.25).eval()
    images, _ = make_batch(batch_size=1)
    with torch.no_grad():
        predictions = model.predict(images, threshold=0.5)
    assert predictions["boxes"].shape[1] == 4
    assert predictions["boxes"].shape[0] == predictions["scores"].shape[0]

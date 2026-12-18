"""Set-based loss with bipartite matching.

This is the training counterpart of the anchor-free detector: each ground
truth object is assigned to exactly one query by solving a minimum-cost
assignment problem, and only those matched queries regress boxes. All other
queries are trained to predict the "no object" class.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import _C


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1
    )


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-6):
    """Pairwise IoU and union area, fully differentiable."""
    area1 = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=0) * (
        boxes1[..., 3] - boxes1[..., 1]
    ).clamp(min=0)
    area2 = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=0) * (
        boxes2[..., 3] - boxes2[..., 1]
    ).clamp(min=0)
    top_left = torch.max(boxes1[..., None, :2], boxes2[..., :2])
    bottom_right = torch.min(boxes1[..., None, 2:], boxes2[..., 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]
    union = area1[..., None] + area2 - intersection
    return intersection / (union + eps), union


def generalized_box_iou(
    boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Differentiable GIoU used both as a matching cost and as a loss term."""
    overlap, union = box_iou(boxes1, boxes2, eps)
    top_left = torch.min(boxes1[..., None, :2], boxes2[..., :2])
    bottom_right = torch.max(boxes1[..., None, 2:], boxes2[..., 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    enclosing = wh[..., 0] * wh[..., 1]
    return overlap - (enclosing - union) / (enclosing + eps)


def _hungarian_python(cost: np.ndarray) -> List[tuple]:
    """Pure-Python Kuhn-Munkres fallback, used when ``prism._C`` is absent."""
    transposed = cost.shape[0] > cost.shape[1]
    matrix = cost.T if transposed else cost
    n, m = matrix.shape
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = float(matrix[i0 - 1, j - 1]) - u[i0] - v[j]
                if current < minv[j]:
                    minv[j], way[j] = current, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:  # reached a free column
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    matches = []
    for column in range(1, m + 1):
        if p[column] == 0:
            continue
        if transposed:
            matches.append((column - 1, p[column] - 1))
        else:
            matches.append((p[column] - 1, column - 1))
    return sorted(matches)


def _solve_assignment(cost: np.ndarray) -> List[tuple]:
    cost = np.ascontiguousarray(cost, dtype=np.float64)
    if _C is not None:
        return [(int(r), int(c)) for r, c, _ in _C.hungarian_match(cost)]
    return _hungarian_python(cost)


class HungarianMatcher(nn.Module):
    """Compute query-to-target assignments from classification and box costs."""

    def __init__(
        self, cost_class: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs, targets: List[dict]) -> List[tuple]:
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]
        batch_size, num_queries = logits.shape[:2]

        probabilities = logits.flatten(0, 1).softmax(-1)
        predicted_boxes = boxes.flatten(0, 1)
        target_ids = torch.cat([item["labels"] for item in targets])
        target_boxes = torch.cat([item["boxes"] for item in targets])

        cost_class = -probabilities[:, target_ids]
        cost_bbox = torch.cdist(predicted_boxes, target_boxes, p=1)
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(predicted_boxes),
            box_cxcywh_to_xyxy(target_boxes),
        )
        total = (
            self.cost_class * cost_class
            + self.cost_bbox * cost_bbox
            + self.cost_giou * cost_giou
        )
        matrix = total.cpu().numpy()

        indices = []
        row_offset = col_offset = 0
        for item in targets:
            count = item["labels"].numel()
            if count == 0:
                indices.append(([], []))
            else:
                submatrix = matrix[row_offset : row_offset + num_queries,
                                   col_offset : col_offset + count]
                matches = _solve_assignment(submatrix)
                indices.append(
                    ([m[0] for m in matches], [m[1] for m in matches])
                )
            row_offset += num_queries
            col_offset += count
        return indices


class SetCriterion(nn.Module):
    """Classification plus L1/GIoU box loss over matched queries."""

    def __init__(
        self,
        num_classes: int,
        matcher: Optional[HungarianMatcher] = None,
        weights: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher or HungarianMatcher()
        self.weights = weights or {"ce": 1.0, "bbox": 5.0, "giou": 2.0}

    def forward(self, outputs, targets: List[dict]) -> dict:
        indices = self.matcher(outputs, targets)
        logits = outputs["pred_logits"]
        device = logits.device
        batch_size = logits.shape[0]
        accumulated = {"ce": 0.0, "bbox": 0.0, "giou": 0.0}

        for batch_index, (source, target) in enumerate(indices):
            batch_logits = logits[batch_index]
            batch_boxes = outputs["pred_boxes"][batch_index]
            labels = targets[batch_index]["labels"].to(device)
            gt_boxes = targets[batch_index]["boxes"].to(device)

            cls_target = torch.full(
                (batch_logits.shape[0],), self.num_classes, dtype=torch.long, device=device
            )
            if source:
                src = torch.as_tensor(source, dtype=torch.long, device=device)
                tgt = torch.as_tensor(target, dtype=torch.long, device=device)
                cls_target[src] = labels[tgt]
            accumulated["ce"] = accumulated["ce"] + F.cross_entropy(
                batch_logits, cls_target
            )

            if source:
                predicted = box_cxcywh_to_xyxy(batch_boxes[src])
                reference = box_cxcywh_to_xyxy(gt_boxes[tgt])
                accumulated["bbox"] = accumulated["bbox"] + F.l1_loss(
                    predicted, reference
                )
                overlap = generalized_box_iou(predicted, reference).diag().mean()
                accumulated["giou"] = accumulated["giou"] + (1.0 - overlap)

        return {
            f"loss_{key}": value / max(batch_size, 1) * self.weights[key]
            for key, value in accumulated.items()
        }

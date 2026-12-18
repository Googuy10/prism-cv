"""Anchor-free set-prediction detection head.

Instead of dense anchors plus non-maximum suppression (the YOLO family), the
model emits a fixed set of ``num_queries`` predictions and is trained with a
bipartite matching loss. Inference is therefore NMS-free: the decoder simply
thresholds the "no-object" probability.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ResNetTiny


def build_2d_sincos(
    height: int,
    width: int,
    dim: int,
    *,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Build a ``(height, width, dim)`` sinusoidal position encoding."""
    if dim % 4 != 0:
        raise ValueError("dim must be divisible by 4")
    y = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
    x = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    half = dim // 2
    freq = torch.pow(
        10000.0,
        -torch.arange(0, half, 2, device=device, dtype=dtype) / half,
    )
    angle_x = xx[..., None] * freq[None, None, :] * (2.0 * math.pi)
    angle_y = yy[..., None] * freq[None, None, :] * (2.0 * math.pi)
    x_encoding = torch.stack([angle_x.sin(), angle_x.cos()], dim=-1).flatten(-2)
    y_encoding = torch.stack([angle_y.sin(), angle_y.cos()], dim=-1).flatten(-2)
    return torch.cat([x_encoding, y_encoding], dim=-1)


class PositionAwareDecoderLayer(nn.Module):
    """A decoder layer written from scratch.

    PyTorch's stock ``TransformerDecoderLayer`` does not expose positional
    arguments, so we implement self-attention, cross-attention and the FFN
    explicitly. Positions are added to queries/keys only, as in DETR.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_self = nn.LayerNorm(hidden_dim)
        self.norm_cross = nn.LayerNorm(hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, hidden_dim),
        )

    def forward(self, query, memory, query_pos, memory_pos):
        q_with_pos = query + query_pos
        k_with_pos = memory + memory_pos

        attended = self.self_attn(
            q_with_pos, q_with_pos, query, need_weights=False
        )[0]
        query = self.norm_self(query + attended)

        q_with_pos = query + query_pos
        attended = self.cross_attn(
            q_with_pos, k_with_pos, memory, need_weights=False
        )[0]
        query = self.norm_cross(query + attended)
        return self.norm_ffn(query + self.ffn(query))


class SetPredictionHead(nn.Module):
    """Transformer decoder over the finest feature map, with learned queries."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 256,
        num_queries: int = 64,
        num_classes: int = 20,
        num_heads: int = 8,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_classes = num_classes

        self.query = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.query_pos = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.layers = nn.ModuleList(
            PositionAwareDecoderLayer(hidden_dim, num_heads, hidden_dim * 2)
            for _ in range(num_layers)
        )
        self.classifier = nn.Linear(hidden_dim, num_classes + 1)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )
        # Start with a strong prior towards "no object" for stable early training.
        nn.init.constant_(self.classifier.bias, -4.0)

    def forward(self, features):
        batch_size, _, height, width = features[-1].shape
        memory = features[-1].flatten(2).transpose(1, 2)
        memory = self.input_proj(memory)

        memory_pos = (
            build_2d_sincos(
                height, width, self.hidden_dim, device=memory.device, dtype=memory.dtype
            )
            .flatten(0, 1)
            .unsqueeze(0)
        )
        query = self.query.unsqueeze(0).expand(batch_size, -1, -1)
        query_pos = self.query_pos.unsqueeze(0).expand(batch_size, -1, -1)

        decoded = query
        for layer in self.layers:
            decoded = layer(decoded, memory, query_pos, memory_pos)

        logits = self.classifier(decoded)
        boxes = self.regressor(decoded).sigmoid()  # normalized (cx, cy, w, h)
        return {"pred_logits": logits, "pred_boxes": boxes}


class PrismDetector(nn.Module):
    """Full detector: residual backbone plus set-prediction head."""

    def __init__(self, num_classes: int = 20, width_mult: float = 1.0) -> None:
        super().__init__()
        self.backbone = ResNetTiny(width_mult=width_mult)
        self.head = SetPredictionHead(
            self.backbone.out_channels[-1], num_classes=num_classes
        )
        self.num_classes = num_classes

    def forward(self, images):
        return self.head(self.backbone(images))

    @torch.no_grad()
    def predict(self, images, threshold: float = 0.5):
        """NMS-free inference: keep queries whose object probability exceeds
        ``threshold``. Returns boxes in normalized ``(cx, cy, w, h)`` form."""
        self.eval()
        outputs = self(images)
        probabilities = F.softmax(outputs["pred_logits"], dim=-1)
        scores, labels = probabilities[..., : self.num_classes].max(dim=-1)
        keep = scores > threshold
        return {
            "boxes": outputs["pred_boxes"][keep],
            "scores": scores[keep],
            "labels": labels[keep],
        }

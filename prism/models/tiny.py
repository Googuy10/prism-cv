"""Small classification network mirroring the C++ ``Engine`` architecture.

Keeping the Python and C++ definitions in lockstep lets us verify that the
native inference engine produces (numerically) the same logits as PyTorch after
weights are exported to the custom binary format.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class TinyNet(nn.Module):
    """Conv(3->16) -> Pool -> Conv(16->32) -> Pool -> FC(2048->64) -> FC(64->10).

    Expects 3 x 32 x 32 inputs, exactly like ``prism::Engine``.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

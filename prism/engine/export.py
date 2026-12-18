"""Export PyTorch parameters to the native Prism binary weight format."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import _C


def export_state_dict(model, path: str | Path, prefix: str = "") -> int:
    """Write a model's state dict via the C++ weight writer.

    Returns the number of exported tensors. ``prefix`` lets callers strip a
    wrapper prefix so names match what the C++ engine expects.
    """
    if _C is None:
        raise RuntimeError("prism._C is required to export weights")
    tensors = {}
    for name, parameter in model.state_dict().items():
        if prefix and not name.startswith(prefix):
            continue
        key = name[len(prefix) :] if prefix else name
        tensors[key] = np.ascontiguousarray(
            parameter.detach().cpu().numpy(), dtype=np.float32
        )
    _C.save_weights(str(path), tensors)
    return len(tensors)


def export_tinynet(model, path: str | Path) -> int:
    """Convenience wrapper for the network mirrored by ``prism::Engine``."""
    return export_state_dict(model, path)

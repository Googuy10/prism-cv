"""Prism: an anchor-free set-prediction detection framework.

The package is split into three layers:

* :mod:`prism.models` -- PyTorch model, matching and loss functions.
* :mod:`prism.data`   -- OpenCV-backed augmentation and visualization.
* :mod:`prism.engine` -- export to the native weight format and inference.

The optional native extension ``prism._C`` provides the Hungarian matcher and
SIMD kernels. When it is not compiled, the pure-Python fallbacks are used.
"""

__version__ = "0.1.0"

try:  # pragma: no cover - depends on how the package was installed
    from . import _C

    NATIVE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _C = None
    NATIVE_AVAILABLE = False

from .models import PrismDetector  # noqa: E402

__all__ = ["PrismDetector", "NATIVE_AVAILABLE", "__version__"]

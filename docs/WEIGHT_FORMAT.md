# Prism weight format (`.prism`)

A small, self-describing, little-endian binary format used to move trained
parameters from PyTorch into the C++ inference engine. It is intentionally
limited to float32 tensors and fixed architectures.

## Layout

| Field | Type | Notes |
| --- | --- | --- |
| `magic` | 8 bytes | ASCII `PRISMWT\0` |
| `version` | uint32 | currently `1` |
| `tensor_count` | uint32 | number of named tensors |
| per tensor `name_length` | uint32 | bytes in the name, 1..4096 |
| per tensor `name` | bytes | UTF-8 tensor name |
| per tensor `rank` | uint32 | number of dimensions, 1..8 |
| per tensor `shape` | uint32[rank] | dimension sizes |
| per tensor `length` | uint32 | number of float32 values |
| per tensor `data` | float32[length] | row-major payload |
| `checksum` | uint32 | sum of all float bit patterns, wrapping |

Every integer and float is emitted byte-by-byte in little-endian order, so a
file written on x86 can be read on a big-endian host. The checksum catches
truncated or corrupted files but is not a cryptographic hash.

## Writer / reader

```python
from prism import _C
import numpy as np

_C.save_weights("model.prism", {"conv1.weight": np.zeros((16, 3, 3, 3), dtype=np.float32)})
tensors = _C.load_weights("model.prism")
print(_C.describe_weights("model.prism"))
```

```python
from prism.engine import export_tinynet
export_tinynet(model, "tinynet.prism")
```

## Expected names for the bundled network

`prism::Engine` mirrors `prism.models.TinyNet` and requires exactly these
eight tensors:

| Name | Shape |
| --- | --- |
| `conv1.weight` | `(16, 3, 3, 3)` |
| `conv1.bias` | `(16,)` |
| `conv2.weight` | `(32, 16, 3, 3)` |
| `conv2.bias` | `(32,)` |
| `fc1.weight` | `(64, 2048)` |
| `fc1.bias` | `(64,)` |
| `fc2.weight` | `(10, 64)` |
| `fc2.bias` | `(10,)` |

`prism.cli verify` checks that exported weights reproduce PyTorch logits with
a maximum absolute error below `1e-4`.

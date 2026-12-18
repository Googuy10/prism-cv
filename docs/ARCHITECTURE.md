# Architecture

Prism is layered so that each technology has a clear responsibility and can
be tested independently.

```mermaid
flowchart TB
    subgraph Python["Python / PyTorch / OpenCV"]
        A[SyntheticShapes + augment] --> B[ResNetTiny backbone]
        B --> C[SetPredictionHead]
        C --> D[SetCriterion]
        D --> E[HungarianMatcher]
        E -->|cost matrix| F[prism._C]
        F -->|matches| D
        G[export_state_dict] --> H[.prism weights]
    end

    subgraph Native["C++17 native core"]
        F --> I[Kuhn-Munkres matcher]
        J[Tensor / weights I/O] --> H
        K[iou / giou / topk / softmax / nms] --> F
        L[Engine] --> J
        L --> M[conv / pool / gemv]
    end

    H --> L
    L --> N[Native logits]
    C --> O[NMS-free predictions]
```

## Data flow

1. **Training.** `SyntheticShapes` renders images with OpenCV and produces
   normalized `(cx, cy, w, h)` targets. `ResNetTiny` extracts stride-4/8/16
   features; only the finest map feeds the set-prediction head.
2. **Matching.** `HungarianMatcher` builds a combined classification, L1 and
   GIoU cost matrix and calls the native solver once per image. The C++
   result is converted back to torch indices under `no_grad`.
3. **Loss.** Matched queries receive their target class and box; unmatched
   queries are pushed to the "no object" class.
4. **Export.** `prism.cli export` writes parameter tensors into the custom
   binary format via the C++ writer.
5. **Native inference.** `prism::Engine` loads the file and runs a fixed
   conv/pool/FC network using plain C++ loops. `prism.cli verify` checks that
   its logits match PyTorch.

## Module map

| Layer | Module | Responsibility |
| --- | --- | --- |
| Model | `prism/models/backbone.py` | Residual CNN built from primitive layers |
| Model | `prism/models/detector.py` | Position-aware decoder, prediction heads, NMS-free inference |
| Model | `prism/models/loss.py` | Matching cost, differentiable GIoU, set loss |
| Data | `prism/data/augment.py` | Letterbox, flip, colour jitter, normalization |
| Data | `prism/data/dataset.py` | Self-contained synthetic shape generator |
| Data | `prism/data/visual.py` | OpenCV drawing and video overlay |
| Native | `csrc/include/prism/matcher.h` | Assignment solver interface |
| Native | `csrc/include/prism/ops.h` | SIMD post-processing kernels |
| Native | `csrc/include/prism/weights.h` | Binary serialization |
| Native | `csrc/include/prism/engine.h` | Dependency-free inference engine |
| Bridge | `csrc/src/bindings.cpp` | pybind11 bindings for all native APIs |

## Build paths

* `pip install -e .` — compiles `prism._C` through setuptools/pybind11.
* `cmake -S . -B build -DPRISM_BUILD_PYBIND11=ON` — canonical native build,
  also produces CTest targets.
* `make build` — both targets plus the C++ micro-benchmark.

See [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) for the reasoning behind the
boundaries above.

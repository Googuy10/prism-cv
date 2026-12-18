# Prism

**An anchor-free set-prediction detector with a from-scratch C++ inference core.**

Prism is a complete research-to-deployment project built with Python, PyTorch,
OpenCV and C++17. Instead of cloning another YOLO implementation, it uses
DETR-style set prediction, a hand-written Kuhn–Munkres matcher, AVX2-accelerated
post-processing kernels, a custom binary weight format and a dependency-free
native inference engine.

[![CI](https://github.com/Googuy10/prism-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/Googuy10/prism-cv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Highlights

- **No anchors, no NMS.** Training uses one-to-one bipartite matching;
  inference is just a probability threshold.
- **Assignment solver written from scratch.** Kuhn–Munkres in both C++ and
  pure Python, cross-checked against brute-force optima in unit tests.
- **Real SIMD kernels.** AVX2 IoU/GIoU matrix, top-k, row-wise softmax and
  NMS, with a scalar fallback for non-x86 builds.
- **Custom serialization.** A self-describing little-endian weight format with
  a checksum, written and read by C++.
- **Native inference engine.** Plain C++ convolutions, pooling and GEMV. No
  ONNX Runtime, no TensorRT, no third-party inference library.
- **Measured parity and speed.** PyTorch vs C++ logits differ by `~1e-7`;
  the SIMD IoU kernel is `7.1x` faster than a NumPy baseline.
- **Full engineering toolchain.** CMake, CTest, pytest, pybind11, GitHub
  Actions, pre-commit, clang-format, clang-format CI and micro-benchmarks.

## Repository layout

```text
prism-cv/
├── csrc/                   # C++17 core (matcher, SIMD ops, weights, engine)
│   ├── include/prism/
│   ├── src/                # + pybind11 bindings
│   └── tests/              # CTest unit tests
├── prism/                  # Python package
│   ├── models/             # backbone, detector, set loss, TinyNet
│   ├── data/               # OpenCV augmentation, dataset, visualization
│   └── engine/             # export + native inference wrapper
├── tests/                  # pytest suite
├── benchmarks/             # Python and C++ micro-benchmarks
├── examples/               # training script and inference demo
├── docs/                   # architecture and design decisions
└── .github/workflows/ci.yml
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map and data
flow, and [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) for why each
choice was made.

## Quick start

```bash
git clone https://github.com/Googuy10/prism-cv.git
cd prism-cv

# Python package + native extension
pip install -e ".[dev]"

# Native build with C++ tests
make build && make test-cpp
```

### Run the tests

```bash
python -m pytest -q       # 18 Python tests
ctest --test-dir build --output-on-failure
```

### Verify the C++ engine against PyTorch

```bash
python -m prism.cli verify
```

```text
exported tensors : 8
native backend   : AVX2
max |logit diff| : 1.341e-07
status           : PASS
```

### Train on the built-in synthetic dataset

```bash
python examples/train_synthetic.py --epochs 20 --batch-size 8 --save runs/prism.pt
python examples/demo.py --checkpoint runs/prism.pt --output demo_result.png
```

No data download is required: rectangles, circles and ellipses are generated
on the fly with OpenCV.

### Benchmark the SIMD kernels

```bash
python benchmarks/bench_ops.py
```

```text
backend           : AVX2
matrix size       : 64 x 256
native  (AVX C++) :     10.2 us/call
baseline (NumPy)  :     72.5 us/call
speedup           :     7.14x
numerical error   : 0.00e+00
```

## The model in one paragraph

A residual CNN produces a stride-16 feature map. Learned queries attend to it
through a position-aware decoder layer written from scratch, then two heads
predict class logits and normalized `(cx, cy, w, h)` boxes. During training a
Hungarian matcher assigns each ground-truth object to one query using a
combined classification, L1 and GIoU cost; every other query is supervised as
"no object". At inference the class probability is thresholded directly —
there is no duplicate-removal stage.

## Toolchain

| Concern | Tool |
| --- | --- |
| Build | CMake 3.16+, setuptools |
| Native bridge | pybind11 |
| Testing | CTest + pytest (18 tests, C++ brute-force oracles) |
| CI | GitHub Actions: C++ on Ubuntu/macOS, Python 3.10–3.12 |
| Formatting | black, isort, clang-format, pre-commit |
| Profiling | `timeit` micro-benchmarks + C++ `chrono` benchmark |
| Serialization | Custom little-endian `.prism` format |

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Design decisions](docs/DESIGN_DECISIONS.md)
- [Weight format specification](docs/WEIGHT_FORMAT.md)

## License

MIT — see [LICENSE](LICENSE).

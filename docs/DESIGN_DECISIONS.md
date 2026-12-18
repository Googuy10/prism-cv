# Design decisions

This document records the non-obvious choices in Prism, why they were made,
and what they cost. It is meant to be read alongside the code.

---

## 1. Why not implement another YOLO?

A YOLO clone mostly demonstrates the ability to follow a paper and glue
together existing layers. I wanted a project that forces decisions about
algorithms, numerical behaviour, memory layout and deployment — the parts
that usually get hidden by a high-level framework.

Prism therefore uses **set prediction**: the model emits a fixed number of
candidate boxes and is trained with a bipartite matching loss. There is no
anchor grid, no assignment heuristic tuned by hand, and no NMS at inference.
That choice propagates through the whole stack: it requires an assignment
solver, a matching cost, and an NMS-free inference path.

## 2. Hand-written Hungarian matcher, native and Python

The matcher is the algorithmic heart of training. I implemented the
Kuhn–Munkres (Jonker–Volgenant) algorithm twice:

* `csrc/src/matcher.cpp` — O(n³) primal-dual solver with rectangular matrix
  support, exposed to Python through pybind11.
* `prism/models/loss.py` — a pure-Python fallback so the package remains
  importable and testable without a compiled extension.

Both are checked against an independent brute-force optimum in
`tests/test_matcher.py`. A subtle detail worth noting: the solver requires
`n <= m`, so rectangular inputs are transposed and the resulting assignment
is interpreted in the transposed coordinate system. Getting that mapping
right is exactly the kind of bug that unit tests with asymmetric matrices
catch.

## 3. AVX2 kernels with a scalar fallback

`iou_matrix` computes 8 candidate boxes per iteration using AVX2 intrinsics:
box coordinates are deinterleaved from AoS into four 8-wide lanes, and
intersection, union and the GIoU penalty are evaluated as vector operations.

The scalar path is compiled when `__AVX2__` is unavailable, so the project
builds on ARM and older x86 machines. Tests compare SIMD results against the
scalar implementations to ensure the two paths agree bit-for-bit within
floating-point tolerance. The benchmark shows a **7.1x** speedup over NumPy
for a 64x256 IoU matrix.

Trade-off: `-mavx2` is enabled based on compiler support and host CPU flags at
install time. A universally portable wheel would use runtime dispatch
(`__builtin_cpu_supports`) instead; that is documented as future work.

## 4. A custom binary weight format instead of ONNX

Exporting to ONNX would delegate serialization to another library and hide
most of the interesting work. Prism defines a small, self-describing,
little-endian format:

```
magic("PRISMWT\0") | version | tensor_count | [name, rank, shape, payload]* | checksum
```

Integers and floats are written byte-by-byte, so files are portable across
architectures with different endianness. The trailing checksum detects
truncated files. `prism.cli verify` exports PyTorch parameters, loads them in
the C++ engine and compares logits — the current maximum difference is about
`1e-7`, which is the practical proof that the serialization and the numeric
kernels are correct.

Trade-off: the format supports only fixed architectures and float32 tensors.
That is intentional; it is a teaching/demo format, not a production one.

## 5. Zero-dependency C++ core, OpenCV stays in Python

The native library links against nothing beyond the C++ standard library.
Image loading, colour conversion and video I/O are done with OpenCV on the
Python side, then tensors are passed across the pybind11 boundary.

Benefits: CMake configuration is tiny, CI works on multiple operating systems
without system packages, and the C++ code can be compiled on a bare machine.
The cost is one extra copy in the demo path — acceptable because the goal is
readability and portability rather than maximum throughput.

## 6. Hand-written position-aware decoder layer

PyTorch's `TransformerDecoderLayer` does not expose positional arguments, so
using it would either drop the spatial encoding or require awkward hacking.
I wrote the self-attention / cross-attention / FFN stack explicitly following
DETR's convention: positions are added to queries and keys, never to values.
This makes the information flow visible and easy to change.

## 7. NMS-free inference

Because training uses one-to-one matching, duplicated detections are
discouraged by the loss itself. `predict()` simply thresholds the class
probability. Removing NMS removes a hyperparameter and an entire source of
deployment inconsistencies between frameworks.

## 8. Synthetic data as the default demo

The default dataset draws rectangles, circles and ellipses on noisy
backgrounds. No download, no licence issues, no broken links: a reviewer can
run `python examples/train_synthetic.py` immediately and see the loss fall.
The synthetic task is still rich enough to exercise augmentation, box
normalisation, matching and visualisation.

## 9. Known limitations and next steps

* The native engine implements a fixed small network; a general graph runner
  would require an operator registry and shape inference.
* SIMD dispatch is compile-time. Runtime feature detection would widen wheel
  compatibility.
* Training on synthetic shapes demonstrates mechanics, not accuracy on a
  real benchmark. Adding a Pascal VOC adapter would be the natural next step.
* Mixed precision and INT8 quantisation are not implemented; the hand-written
  kernels would need an integer path.

These are deliberate scope boundaries, not oversights: each one is a self
contained extension point rather than a redesign.

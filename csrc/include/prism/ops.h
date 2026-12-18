#pragma once

#include <cstddef>
#include <vector>

namespace prism {

/// Element-wise logistic sigmoid: dst[i] = 1 / (1 + exp(-src[i])).
void sigmoid(const float* src, float* dst, std::size_t n);

/// Row-wise softmax of a row-major (rows x cols) matrix. Subtracting the row
/// maximum keeps the operation numerically stable for large logits.
void softmax_rows(const float* src, float* dst, std::size_t rows,
                  std::size_t cols);

/// Indices of the `k` largest entries, in descending value order. Implemented
/// with a bounded min-heap: O(n log k) time and O(k) extra memory.
std::vector<std::size_t> topk(const float* src, std::size_t n, std::size_t k);

/// Intersection-over-Union of two boxes stored as (x1, y1, x2, y2).
float iou(const float* a, const float* b);

/// Generalized IoU, which adds a penalty for non-overlapping boxes and thus
/// provides a useful gradient even when two boxes do not intersect.
float giou(const float* a, const float* b);

/// Pairwise IoU matrix between `na` boxes in `a` and `nb` boxes in `b`.
/// `out` must hold na*nb floats. AVX2 is used when available at build time.
void iou_matrix(const float* a, std::size_t na, const float* b,
                std::size_t nb, float* out, bool generalized = false);

/// Greedy non-maximum suppression. Returns kept indices in descending score
/// order. Boxes are (x1, y1, x2, y2); the input order is irrelevant.
std::vector<std::size_t> nms(const float* boxes, const float* scores,
                             std::size_t n, float threshold);

/// Human-readable name of the SIMD backend selected at compile time.
const char* simd_backend();

}  // namespace prism

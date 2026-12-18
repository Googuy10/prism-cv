#include "prism/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace prism {
namespace {

constexpr float kEps = 1e-12f;

inline float area_of(const float* box) {
    const float w = std::max(0.0f, box[2] - box[0]);
    const float h = std::max(0.0f, box[3] - box[1]);
    return w * h;
}

}  // namespace

const char* simd_backend() {
#if defined(__AVX2__)
    return "AVX2";
#else
    return "scalar";
#endif
}

void sigmoid(const float* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = 1.0f / (1.0f + std::exp(-src[i]));
    }
}

void softmax_rows(const float* src, float* dst, std::size_t rows,
                  std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* s = src + r * cols;
        float* d = dst + r * cols;

        float max_v = s[0];
        for (std::size_t c = 1; c < cols; ++c) max_v = std::max(max_v, s[c]);

        float sum = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
            d[c] = std::exp(s[c] - max_v);
            sum += d[c];
        }
        const float inv_sum = 1.0f / (sum > 0.0f ? sum : 1.0f);
        for (std::size_t c = 0; c < cols; ++c) d[c] *= inv_sum;
    }
}

std::vector<std::size_t> topk(const float* src, std::size_t n, std::size_t k) {
    using Entry = std::pair<float, std::size_t>;
    k = std::min(k, n);

    // `greater` comparator yields a min-heap, so the worst retained element
    // is always at the front and can be replaced in O(log k).
    const auto cmp = [](const Entry& x, const Entry& y) {
        return x.first > y.first;
    };
    std::vector<Entry> heap;
    heap.reserve(k + 1);

    for (std::size_t i = 0; i < n; ++i) {
        const Entry candidate{src[i], i};
        if (heap.size() < k) {
            heap.push_back(candidate);
            std::push_heap(heap.begin(), heap.end(), cmp);
        } else if (k > 0 && candidate.first > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = candidate;
            std::push_heap(heap.begin(), heap.end(), cmp);
        }
    }

    std::sort(heap.begin(), heap.end(), [](const Entry& x, const Entry& y) {
        return x.first > y.first;
    });
    std::vector<std::size_t> indices;
    indices.reserve(heap.size());
    for (const auto& e : heap) indices.push_back(e.second);
    return indices;
}

float iou(const float* a, const float* b) {
    const float ix1 = std::max(a[0], b[0]);
    const float iy1 = std::max(a[1], b[1]);
    const float ix2 = std::min(a[2], b[2]);
    const float iy2 = std::min(a[3], b[3]);
    const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    const float denom = area_of(a) + area_of(b) - inter;
    return denom > kEps ? inter / denom : 0.0f;
}

float giou(const float* a, const float* b) {
    const float ix1 = std::max(a[0], b[0]);
    const float iy1 = std::max(a[1], b[1]);
    const float ix2 = std::min(a[2], b[2]);
    const float iy2 = std::min(a[3], b[3]);
    const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    const float denom = area_of(a) + area_of(b) - inter;
    const float overlap = denom > kEps ? inter / denom : 0.0f;

    const float cx1 = std::min(a[0], b[0]);
    const float cy1 = std::min(a[1], b[1]);
    const float cx2 = std::max(a[2], b[2]);
    const float cy2 = std::max(a[3], b[3]);
    const float c_area = std::max(0.0f, cx2 - cx1) * std::max(0.0f, cy2 - cy1);
    if (c_area <= kEps) return overlap;
    return overlap - (c_area - (denom > 0.0f ? denom : 0.0f)) / c_area;
}

void iou_matrix(const float* a, std::size_t na, const float* b,
                std::size_t nb, float* out, bool generalized) {
    for (std::size_t i = 0; i < na; ++i) {
        const float* abox = a + i * 4;
        float* out_row = out + i * nb;

#if defined(__AVX2__)
        const __m256 zero = _mm256_setzero_ps();
        const __m256 eps = _mm256_set1_ps(kEps);
        const __m256 ax1 = _mm256_set1_ps(abox[0]);
        const __m256 ay1 = _mm256_set1_ps(abox[1]);
        const __m256 ax2 = _mm256_set1_ps(abox[2]);
        const __m256 ay2 = _mm256_set1_ps(abox[3]);
        const __m256 area_a = _mm256_set1_ps(area_of(abox));
        const std::size_t simd_end = nb & ~std::size_t(7);
        std::size_t j = 0;

        for (; j < simd_end; j += 8) {
            const float* bb = b + j * 4;
            // Boxes are stored as AoS (x1,y1,x2,y2); deinterleave 8 boxes
            // into four 8-wide SIMD lanes, one per coordinate.
            const __m256 bx1 = _mm256_setr_ps(
                bb[0], bb[4], bb[8], bb[12], bb[16], bb[20], bb[24], bb[28]);
            const __m256 by1 = _mm256_setr_ps(
                bb[1], bb[5], bb[9], bb[13], bb[17], bb[21], bb[25], bb[29]);
            const __m256 bx2 = _mm256_setr_ps(
                bb[2], bb[6], bb[10], bb[14], bb[18], bb[22], bb[26], bb[30]);
            const __m256 by2 = _mm256_setr_ps(
                bb[3], bb[7], bb[11], bb[15], bb[19], bb[23], bb[27], bb[31]);

            const __m256 iw = _mm256_max_ps(
                zero, _mm256_sub_ps(_mm256_min_ps(ax2, bx2),
                                    _mm256_max_ps(ax1, bx1)));
            const __m256 ih = _mm256_max_ps(
                zero, _mm256_sub_ps(_mm256_min_ps(ay2, by2),
                                    _mm256_max_ps(ay1, by1)));
            const __m256 inter = _mm256_mul_ps(iw, ih);
            const __m256 bw = _mm256_max_ps(zero, _mm256_sub_ps(bx2, bx1));
            const __m256 bh = _mm256_max_ps(zero, _mm256_sub_ps(by2, by1));
            const __m256 area_b = _mm256_mul_ps(bw, bh);
            const __m256 denom = _mm256_sub_ps(
                _mm256_add_ps(area_a, area_b), inter);
            const __m256 valid = _mm256_cmp_ps(denom, eps, _CMP_GT_OQ);
            __m256 value = _mm256_and_ps(
                _mm256_div_ps(inter, _mm256_max_ps(denom, eps)), valid);

            if (generalized) {
                const __m256 cx1 = _mm256_min_ps(ax1, bx1);
                const __m256 cy1 = _mm256_min_ps(ay1, by1);
                const __m256 cx2 = _mm256_max_ps(ax2, bx2);
                const __m256 cy2 = _mm256_max_ps(ay2, by2);
                const __m256 c_area = _mm256_mul_ps(
                    _mm256_max_ps(zero, _mm256_sub_ps(cx2, cx1)),
                    _mm256_max_ps(zero, _mm256_sub_ps(cy2, cy1)));
                const __m256 penalty = _mm256_div_ps(
                    _mm256_sub_ps(c_area, denom),
                    _mm256_max_ps(c_area, eps));
                const __m256 gvalue = _mm256_sub_ps(value, penalty);
                const __m256 cvalid = _mm256_cmp_ps(c_area, eps, _CMP_GT_OQ);
                value = _mm256_blendv_ps(value, gvalue, cvalid);
            }
            _mm256_storeu_ps(out_row + j, value);
        }
        for (; j < nb; ++j) {
            out_row[j] = generalized ? giou(abox, b + j * 4)
                                     : iou(abox, b + j * 4);
        }
#else
        for (std::size_t j = 0; j < nb; ++j) {
            out_row[j] = generalized ? giou(abox, b + j * 4)
                                     : iou(abox, b + j * 4);
        }
#endif
    }
}

std::vector<std::size_t> nms(const float* boxes, const float* scores,
                             std::size_t n, float threshold) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        return scores[x] > scores[y];
    });

    std::vector<std::size_t> keep;
    keep.reserve(n);
    for (const std::size_t idx : order) {
        bool suppressed = false;
        for (const std::size_t prev : keep) {
            if (iou(boxes + idx * 4, boxes + prev * 4) > threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) keep.push_back(idx);
    }
    return keep;
}

}  // namespace prism

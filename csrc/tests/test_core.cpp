#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "prism/engine.h"
#include "prism/matcher.h"
#include "prism/ops.h"
#include "prism/tensor.h"
#include "prism/weights.h"

namespace {

int failures = 0;

std::size_t tensor_size(const std::vector<std::size_t>& shape);

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " << #condition << '\n'; \
            ++failures;                                                                        \
        }                                                                                      \
    } while (false)

#define CHECK_NEAR(a, b, eps)                                                                \
    do {                                                                                     \
        const double va = static_cast<double>(a);                                            \
        const double vb = static_cast<double>(b);                                            \
        if (std::abs(va - vb) > (eps)) {                                                     \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " << #a << " = " << va \
                      << " but " << #b << " = " << vb << '\n';                               \
            ++failures;                                                                      \
        }                                                                                    \
    } while (false)

double brute_force_min(const std::vector<double>& costs, std::size_t n) {
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    double best = std::numeric_limits<double>::infinity();
    do {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) sum += costs[i * n + perm[i]];
        best = std::min(best, sum);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return best;
}

void test_matcher() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(0.0, 10.0);

    for (int trial = 0; trial < 20; ++trial) {
        constexpr std::size_t n = 5;
        std::vector<double> costs(n * n);
        for (auto& value : costs) value = dist(rng);

        const auto matches = prism::hungarian_match(costs, n, n);
        CHECK(matches.size() == n);
        double total = 0.0;
        std::vector<bool> seen_row(n, false), seen_col(n, false);
        for (const auto& m : matches) {
            CHECK(!seen_row[m.row]);
            CHECK(!seen_col[m.col]);
            seen_row[m.row] = true;
            seen_col[m.col] = true;
            CHECK_NEAR(m.cost, costs[m.row * n + m.col], 1e-12);
            total += m.cost;
        }
        CHECK_NEAR(total, brute_force_min(costs, n), 1e-9);
    }

    // Rectangular: more proposals than targets -> only `cols` assignments.
    const std::vector<double> wide = {4, 1, 3, 2, 5, 6};
    const auto wide_match = prism::hungarian_match(wide, 3, 2);
    CHECK(wide_match.size() == 2);
    // Optimal assignment: row0->col1 (1) + row1->col0 (3) = 4.
    CHECK_NEAR(wide_match[0].cost + wide_match[1].cost, 4.0, 1e-12);

    // Transposed case: more targets than proposals -> only `rows` assignments.
    const auto tall_match = prism::hungarian_match(wide, 2, 3);
    CHECK(tall_match.size() == 2);
}

void test_ops() {
    const float box_a[4] = {0.0f, 0.0f, 2.0f, 2.0f};
    const float box_b[4] = {1.0f, 1.0f, 3.0f, 3.0f};
    const float box_c[4] = {10.0f, 10.0f, 12.0f, 12.0f};
    CHECK_NEAR(prism::iou(box_a, box_a), 1.0f, 1e-6f);
    CHECK_NEAR(prism::iou(box_a, box_b), 1.0f / 7.0f, 1e-6f);
    CHECK_NEAR(prism::iou(box_a, box_c), 0.0f, 1e-6f);
    CHECK(prism::giou(box_a, box_c) < 0.0f);

    const float boxes[12] = {0, 0, 2, 2, 1, 1, 3, 3, 10, 10, 12, 12};
    const std::vector<float> a(boxes, boxes + 4);
    const std::vector<float> b(boxes, boxes + 12);
    std::vector<float> matrix(3, 0.0f);
    prism::iou_matrix(a.data(), 1, b.data(), 3, matrix.data());
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK_NEAR(matrix[j], prism::iou(box_a, boxes + j * 4), 1e-6f);
    }

    std::vector<float> gmatrix(3, 0.0f);
    prism::iou_matrix(a.data(), 1, b.data(), 3, gmatrix.data(), true);
    for (std::size_t j = 0; j < 3; ++j) {
        CHECK_NEAR(gmatrix[j], prism::giou(box_a, boxes + j * 4), 1e-5f);
    }

    const std::vector<float> values = {0.1f, 0.9f, 0.3f, 0.7f, 0.5f};
    const auto indices = prism::topk(values.data(), values.size(), 3);
    CHECK(indices.size() == 3);
    CHECK(indices[0] == 1 && indices[1] == 3 && indices[2] == 4);

    const std::vector<float> logits = {1, 2, 3, 3, 2, 1};
    std::vector<float> probs(6);
    prism::softmax_rows(logits.data(), probs.data(), 2, 3);
    CHECK_NEAR(probs[0] + probs[1] + probs[2], 1.0f, 1e-6f);
    CHECK_NEAR(probs[3] + probs[4] + probs[5], 1.0f, 1e-6f);
    CHECK(probs[2] > probs[1] && probs[1] > probs[0]);

    const std::vector<float> scores = {0.9f, 0.8f, 0.1f};
    // Box 0 and box 1 overlap by IoU = 1/7; box 2 is disjoint.
    const auto kept = prism::nms(boxes, scores.data(), 3, 0.1f);
    CHECK(kept.size() == 2);
    CHECK(kept[0] == 0 && kept[1] == 2);
}

void test_weights_and_engine() {
    prism::Tensor tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    CHECK(tensor.valid());
    CHECK_NEAR(tensor.at({1, 2}), 6.0f, 1e-6f);

    const std::string path = "/tmp/prism_core_test_weights.bin";
    std::vector<prism::NamedTensor> tensors;
    tensors.push_back({"alpha", tensor});
    tensors.push_back({"beta", prism::Tensor({2, 2}, {7, 8, 9, 10})});
    prism::save_weights(path, tensors);
    try {
        const auto loaded = prism::load_weights(path);
        CHECK(loaded.size() == 2);
        CHECK(loaded[0].name == "alpha");
        CHECK(loaded[0].tensor.data() == tensor.data());
        CHECK(prism::describe_weights(path).find("alpha") != std::string::npos);
    } catch (const std::exception& e) {
        std::cerr << "FAIL weights round trip: " << e.what() << '\n';
        ++failures;
    }

    prism::Engine engine;
    CHECK(!engine.load("/tmp/definitely_missing_weights.bin"));
    CHECK(!engine.loaded());
    CHECK(!engine.last_error().empty());

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    auto random_tensor = [&](std::vector<std::size_t> shape) {
        std::vector<float> data;
        for (std::size_t i = 0; i < tensor_size(shape); ++i) data.push_back(dist(rng));
        return prism::Tensor(shape, data);
    };
    std::vector<prism::NamedTensor> model = {
        {"conv1.weight", random_tensor({16, 3, 3, 3})},  {"conv1.bias", random_tensor({16})},
        {"conv2.weight", random_tensor({32, 16, 3, 3})}, {"conv2.bias", random_tensor({32})},
        {"fc1.weight", random_tensor({64, 2048})},       {"fc1.bias", random_tensor({64})},
        {"fc2.weight", random_tensor({10, 64})},         {"fc2.bias", random_tensor({10})},
    };
    prism::save_weights(path, model);
    CHECK(engine.load(path));
    CHECK(engine.loaded());
    const std::vector<float> input(3 * 32 * 32, 0.5f);
    CHECK(engine.predict(input).size() == 10);
    std::remove(path.c_str());
}

std::size_t tensor_size(const std::vector<std::size_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                           std::multiplies<std::size_t>{});
}

}  // namespace

int main() {
    test_matcher();
    test_ops();
    test_weights_and_engine();
    if (failures == 0) {
        std::cout << "prism core: all tests passed (backend=" << prism::simd_backend() << ")\n";
        return 0;
    }
    std::cerr << "prism core: " << failures << " failure(s)\n";
    return 1;
}

#include "prism/engine.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>

#include "prism/weights.h"

namespace prism {
namespace {

void relu_inplace(Tensor& x) {
    for (float& v : x.data()) v = std::max(v, 0.0f);
}

// Naive but correct 2D convolution with zero padding. Written out explicitly
// to make the data layout (CHW weights as [out, in, kh, kw]) unambiguous.
Tensor conv2d(const Tensor& x, const Tensor& w, const Tensor& b, int stride,
              int pad) {
    const int c = static_cast<int>(x.shape()[0]);
    const int h = static_cast<int>(x.shape()[1]);
    const int width = static_cast<int>(x.shape()[2]);
    const int out_c = static_cast<int>(w.shape()[0]);
    const int kh = static_cast<int>(w.shape()[2]);
    const int kw = static_cast<int>(w.shape()[3]);
    const int out_h = (h + 2 * pad - kh) / stride + 1;
    const int out_w = (width + 2 * pad - kw) / stride + 1;

    Tensor y({static_cast<std::size_t>(out_c), static_cast<std::size_t>(out_h),
              static_cast<std::size_t>(out_w)});
    for (int o = 0; o < out_c; ++o) {
        for (int oy = 0; oy < out_h; ++oy) {
            for (int ox = 0; ox < out_w; ++ox) {
                float sum = b[static_cast<std::size_t>(o)];
                for (int ic = 0; ic < c; ++ic) {
                    for (int ky = 0; ky < kh; ++ky) {
                        const int iy = oy * stride + ky - pad;
                        if (iy < 0 || iy >= h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            const int ix = ox * stride + kx - pad;
                            if (ix < 0 || ix >= width) continue;
                            const std::size_t wi =
                                (static_cast<std::size_t>(o) * c + ic) * kh * kw +
                                ky * kw + kx;
                            const std::size_t xi =
                                static_cast<std::size_t>(ic) * h * width +
                                iy * width + ix;
                            sum += w[wi] * x[xi];
                        }
                    }
                }
                y[static_cast<std::size_t>(o) * out_h * out_w +
                  oy * out_w + ox] = sum;
            }
        }
    }
    return y;
}

Tensor maxpool2d(const Tensor& x, int k) {
    const int c = static_cast<int>(x.shape()[0]);
    const int h = static_cast<int>(x.shape()[1]);
    const int width = static_cast<int>(x.shape()[2]);
    const int out_h = h / k;
    const int out_w = width / k;
    Tensor y({static_cast<std::size_t>(c), static_cast<std::size_t>(out_h),
              static_cast<std::size_t>(out_w)});
    for (int ic = 0; ic < c; ++ic) {
        for (int oy = 0; oy < out_h; ++oy) {
            for (int ox = 0; ox < out_w; ++ox) {
                float best = -std::numeric_limits<float>::infinity();
                for (int ky = 0; ky < k; ++ky) {
                    for (int kx = 0; kx < k; ++kx) {
                        const std::size_t xi =
                            static_cast<std::size_t>(ic) * h * width +
                            (oy * k + ky) * width + (ox * k + kx);
                        best = std::max(best, x[xi]);
                    }
                }
                y[static_cast<std::size_t>(ic) * out_h * out_w +
                  oy * out_w + ox] = best;
            }
        }
    }
    return y;
}

std::vector<float> gemv(const Tensor& w, const Tensor& b,
                        const std::vector<float>& x) {
    const std::size_t out = w.shape()[0];
    const std::size_t in = w.shape()[1];
    if (x.size() != in) throw std::runtime_error("engine: linear shape mismatch");
    std::vector<float> y(out);
    for (std::size_t o = 0; o < out; ++o) {
        float sum = b[o];
        const float* row = w.data().data() + o * in;
        for (std::size_t i = 0; i < in; ++i) sum += row[i] * x[i];
        y[o] = sum;
    }
    return y;
}

}  // namespace

bool Engine::load(const std::string& path) {
    try {
        const auto tensors = load_weights(path);
        std::unordered_map<std::string, Tensor> params;
        for (const auto& named : tensors) params[named.name] = named.tensor;

        const std::set<std::string> required = {
            "conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias",
            "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"};
        for (const auto& key : required) {
            if (params.find(key) == params.end()) {
                throw std::runtime_error("engine: missing parameter " + key);
            }
        }
        params_ = std::move(params);
        loaded_ = true;
        error_.clear();
        return true;
    } catch (const std::exception& e) {
        error_ = e.what();
        loaded_ = false;
        return false;
    }
}

std::vector<float> Engine::predict(const std::vector<float>& chw) const {
    if (!loaded_) throw std::runtime_error("engine: not loaded");
    if (chw.size() != 3 * 32 * 32) {
        throw std::runtime_error("engine: input must be 3x32x32 CHW");
    }

    Tensor x({3, 32, 32}, chw);
    Tensor h = conv2d(x, params_.at("conv1.weight"), params_.at("conv1.bias"), 1, 1);
    relu_inplace(h);
    h = maxpool2d(h, 2);  // -> 16 x 16 x 16

    h = conv2d(h, params_.at("conv2.weight"), params_.at("conv2.bias"), 1, 1);
    relu_inplace(h);
    h = maxpool2d(h, 2);  // -> 32 x 8 x 8

    auto flat = gemv(params_.at("fc1.weight"), params_.at("fc1.bias"), h.data());
    for (float& v : flat) v = std::max(v, 0.0f);
    return gemv(params_.at("fc2.weight"), params_.at("fc2.bias"), flat);
}

std::vector<std::string> Engine::parameter_names() const {
    std::vector<std::string> names;
    names.reserve(params_.size());
    for (const auto& entry : params_) names.push_back(entry.first);
    std::sort(names.begin(), names.end());
    return names;
}

}  // namespace prism

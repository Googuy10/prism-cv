#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace prism {

/// A minimal row-major float tensor.
///
/// This type deliberately stays small: it only describes layer parameters and
/// activations for the standalone C++ engine. Depending on a full tensor
/// library here would defeat the purpose of a from-scratch inference core.
class Tensor {
   public:
    Tensor() = default;
    explicit Tensor(std::vector<std::size_t> shape);
    Tensor(std::vector<std::size_t> shape, std::vector<float> data);

    float& operator[](std::size_t i) {
        return data_[i];
    }
    const float& operator[](std::size_t i) const {
        return data_[i];
    }

    /// Element access with bounds checking on both indices and dimensionality.
    float& at(std::initializer_list<std::size_t> indices);
    const float& at(std::initializer_list<std::size_t> indices) const;

    std::size_t size() const noexcept {
        return data_.size();
    }
    std::size_t ndim() const noexcept {
        return shape_.size();
    }
    bool empty() const noexcept {
        return data_.empty();
    }

    const std::vector<std::size_t>& shape() const noexcept {
        return shape_;
    }
    const std::vector<float>& data() const noexcept {
        return data_;
    }
    std::vector<float>& data() noexcept {
        return data_;
    }

    /// Validate that the payload length matches the product of the dimensions.
    bool valid() const noexcept;

   private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
};

}  // namespace prism

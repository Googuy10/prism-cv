#include "prism/tensor.h"

#include <numeric>
#include <stdexcept>
#include <utility>

namespace prism {

Tensor::Tensor(std::vector<std::size_t> shape) : shape_(std::move(shape)) {
    const std::size_t count = std::accumulate(shape_.begin(), shape_.end(), std::size_t{1},
                                              std::multiplies<std::size_t>{});
    data_.resize(count, 0.0f);
}

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
    if (!valid()) {
        throw std::invalid_argument("Tensor: data size does not match shape");
    }
}

float& Tensor::at(std::initializer_list<std::size_t> indices) {
    return const_cast<float&>(std::as_const(*this).at(indices));
}

const float& Tensor::at(std::initializer_list<std::size_t> indices) const {
    if (indices.size() != shape_.size()) {
        throw std::out_of_range("Tensor::at: wrong number of indices");
    }
    std::size_t offset = 0;
    std::size_t axis = 0;
    for (const std::size_t index : indices) {
        if (index >= shape_[axis]) {
            throw std::out_of_range("Tensor::at: index out of range");
        }
        offset = offset * shape_[axis] + index;
        ++axis;
    }
    return data_[offset];
}

bool Tensor::valid() const noexcept {
    const std::size_t count = std::accumulate(shape_.begin(), shape_.end(), std::size_t{1},
                                              std::multiplies<std::size_t>{});
    return count == data_.size();
}

}  // namespace prism

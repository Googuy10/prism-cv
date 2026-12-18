#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "prism/tensor.h"

namespace prism {

/// A dependency-free inference engine for the small demonstration network.
///
/// The architecture (two conv/pool blocks followed by two linear layers) is
/// fixed in code, mirroring `prism.models.tiny.TinyNet` on the Python side.
/// Only the parameters are loaded from disk, which keeps the weight format
/// simple while still exercising real serialization and numeric kernels.
class Engine {
   public:
    /// Load parameters from a Prism weight file. On failure returns false and
    /// stores a diagnostic message in last_error().
    bool load(const std::string& path);

    /// Run a forward pass on an input laid out as CHW floats (3 x 32 x 32).
    /// Throws std::runtime_error if the engine is not loaded or shape is wrong.
    std::vector<float> predict(const std::vector<float>& chw) const;

    const std::string& last_error() const noexcept {
        return error_;
    }
    bool loaded() const noexcept {
        return loaded_;
    }
    std::vector<std::string> parameter_names() const;

   private:
    std::unordered_map<std::string, Tensor> params_;
    std::string error_;
    bool loaded_ = false;
};

}  // namespace prism

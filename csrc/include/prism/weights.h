#pragma once

#include <string>
#include <vector>

#include "prism/tensor.h"

namespace prism {

struct NamedTensor {
    std::string name;
    Tensor tensor;
};

/// Serialize named tensors to the Prism weight format.
///
/// The format is little-endian and self-describing: 8-byte magic, a version
/// field, the tensor count, and for every tensor its name, rank, shape and
/// payload. A trailing checksum detects truncated or corrupted files.
void save_weights(const std::string& path,
                  const std::vector<NamedTensor>& tensors);

/// Load a weight file. Throws std::runtime_error on malformed input.
std::vector<NamedTensor> load_weights(const std::string& path);

/// A short human-readable summary, used by the command-line tools.
std::string describe_weights(const std::string& path);

}  // namespace prism

#include "prism/weights.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace prism {
namespace {

constexpr std::array<char, 8> kMagic = {'P', 'R', 'I', 'S', 'M', 'W', 'T', '\0'};
constexpr std::uint32_t kVersion = 1;

// All integers and floats are written byte-by-byte in little-endian order so
// the produced file is portable across architectures with different endianness.
void write_u32(std::ostream& os, std::uint32_t value) {
    const std::array<unsigned char, 4> bytes = {
        static_cast<unsigned char>(value & 0xFF),
        static_cast<unsigned char>((value >> 8) & 0xFF),
        static_cast<unsigned char>((value >> 16) & 0xFF),
        static_cast<unsigned char>((value >> 24) & 0xFF),
    };
    os.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::uint32_t read_u32(std::istream& is) {
    std::array<unsigned char, 4> bytes{};
    is.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    if (!is) throw std::runtime_error("weights: unexpected end of file");
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

void write_f32(std::ostream& os, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u32(os, bits);
}

float read_f32(std::istream& is) {
    const std::uint32_t bits = read_u32(is);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::uint32_t checksum_of(const std::vector<NamedTensor>& tensors) {
    std::uint32_t sum = 0;
    for (const auto& named : tensors) {
        for (const float value : named.tensor.data()) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            sum += bits;
        }
    }
    return sum;
}

}  // namespace

void save_weights(const std::string& path,
                  const std::vector<NamedTensor>& tensors) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("weights: cannot open file for writing: " + path);

    os.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    write_u32(os, kVersion);
    write_u32(os, static_cast<std::uint32_t>(tensors.size()));

    for (const auto& named : tensors) {
        write_u32(os, static_cast<std::uint32_t>(named.name.size()));
        os.write(named.name.data(),
                 static_cast<std::streamsize>(named.name.size()));
        write_u32(os, static_cast<std::uint32_t>(named.tensor.ndim()));
        for (const std::size_t dim : named.tensor.shape()) {
            write_u32(os, static_cast<std::uint32_t>(dim));
        }
        write_u32(os, static_cast<std::uint32_t>(named.tensor.size()));
        for (const float value : named.tensor.data()) write_f32(os, value);
    }
    write_u32(os, checksum_of(tensors));
    if (!os) throw std::runtime_error("weights: failed while writing " + path);
}

std::vector<NamedTensor> load_weights(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("weights: cannot open file: " + path);

    std::array<char, 8> magic{};
    is.read(magic.data(), magic.size());
    if (!is || magic != kMagic) {
        throw std::runtime_error("weights: bad magic header");
    }
    const std::uint32_t version = read_u32(is);
    if (version != kVersion) {
        throw std::runtime_error("weights: unsupported version");
    }
    const std::uint32_t count = read_u32(is);

    std::vector<NamedTensor> tensors;
    tensors.reserve(count);
    for (std::uint32_t t = 0; t < count; ++t) {
        const std::uint32_t name_len = read_u32(is);
        if (name_len == 0 || name_len > 4096) {
            throw std::runtime_error("weights: invalid tensor name length");
        }
        std::string name(name_len, '\0');
        is.read(&name[0], static_cast<std::streamsize>(name_len));

        const std::uint32_t ndim = read_u32(is);
        if (ndim == 0 || ndim > 8) {
            throw std::runtime_error("weights: invalid tensor rank");
        }
        std::vector<std::size_t> shape(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) shape[d] = read_u32(is);

        const std::uint32_t length = read_u32(is);
        std::vector<float> data(length);
        for (std::uint32_t i = 0; i < length; ++i) data[i] = read_f32(is);
        if (!is) throw std::runtime_error("weights: truncated tensor payload");

        tensors.push_back({std::move(name), Tensor(std::move(shape), std::move(data))});
    }

    const std::uint32_t stored_checksum = read_u32(is);
    if (stored_checksum != checksum_of(tensors)) {
        throw std::runtime_error("weights: checksum mismatch");
    }
    return tensors;
}

std::string describe_weights(const std::string& path) {
    const auto tensors = load_weights(path);
    std::ostringstream ss;
    ss << "weight file: " << path << " (" << tensors.size() << " tensors)\n";
    for (const auto& named : tensors) {
        ss << "  " << named.name << "  [";
        for (std::size_t i = 0; i < named.tensor.ndim(); ++i) {
            if (i) ss << 'x';
            ss << named.tensor.shape()[i];
        }
        ss << "]  " << named.tensor.size() << " floats\n";
    }
    return ss.str();
}

}  // namespace prism

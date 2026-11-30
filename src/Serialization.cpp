#include "neuro/Serialization.hpp"

#include "neuro/nn/Module.hpp"

#include <af/dim4.hpp>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

namespace neuro {

namespace {

constexpr std::string_view MAGIC = "NEURO";
constexpr std::uint32_t FORMAT_VERSION = 1;

enum class SerializedDtype : std::uint32_t {
    Float32 = 1,
    Float64 = 2,
    Int32 = 3,
    UInt32 = 4,
    Int64 = 5,
    UInt64 = 6,
    Int16 = 7,
    UInt16 = 8,
    UInt8 = 9,
    Bool = 10
};

SerializedDtype encodeDtype(af::dtype dtype) {
    switch (dtype) {
    case f32:
        return SerializedDtype::Float32;
    case f64:
        return SerializedDtype::Float64;
    case s32:
        return SerializedDtype::Int32;
    case u32:
        return SerializedDtype::UInt32;
    case s64:
        return SerializedDtype::Int64;
    case u64:
        return SerializedDtype::UInt64;
    case s16:
        return SerializedDtype::Int16;
    case u16:
        return SerializedDtype::UInt16;
    case u8:
        return SerializedDtype::UInt8;
    case b8:
        return SerializedDtype::Bool;
    default:
        throw std::runtime_error("Unsupported tensor dtype");
    }
}

af::dtype decodeDtype(SerializedDtype dtype) {
    switch (dtype) {
    case SerializedDtype::Float32:
        return f32;
    case SerializedDtype::Float64:
        return f64;
    case SerializedDtype::Int32:
        return s32;
    case SerializedDtype::UInt32:
        return u32;
    case SerializedDtype::Int64:
        return s64;
    case SerializedDtype::UInt64:
        return u64;
    case SerializedDtype::Int16:
        return s16;
    case SerializedDtype::UInt16:
        return u16;
    case SerializedDtype::UInt8:
        return u8;
    case SerializedDtype::Bool:
        return b8;
    default:
        throw std::runtime_error("Unknown serialized dtype");
    }
}

template <std::unsigned_integral T> void writeBinary(std::ostream& stream, T value) {
    std::array<unsigned char, sizeof(T)> bytes{};

    for (std::size_t i = 0; i < sizeof(T); ++i) {
        bytes[i] = static_cast<unsigned char>(value & 0xFF);
        value >>= 8;
    }

    stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());

    if (!stream) {
        throw std::runtime_error("Failed to write binary data");
    }
}

template <std::unsigned_integral T> T readBinary(std::istream& stream) {
    std::array<unsigned char, sizeof(T)> bytes{};

    stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size());

    if (!stream) {
        throw std::runtime_error("Failed to read binary data");
    }

    T value = 0;

    for (std::size_t i = 0; i < sizeof(T); ++i) {
        value |= static_cast<T>(bytes[i]) << (8 * i);
    }

    return value;
}

void validateRemainingBytes(std::istream& stream, std::uint64_t required) {
    const auto current = stream.tellg();

    if (current == std::streampos(-1)) {
        throw std::runtime_error("Failed to determine stream position");
    }

    stream.seekg(0, std::ios::end);

    if (!stream) {
        throw std::runtime_error("Failed to seek to end of stream");
    }

    const auto end = stream.tellg();

    if (end == std::streampos(-1) || end < current) {
        throw std::runtime_error("Invalid stream size");
    }

    stream.seekg(current);

    if (!stream) {
        throw std::runtime_error("Failed to restore stream position");
    }

    const auto remaining = end - current;

    if (std::cmp_less(remaining, required)) {
        throw std::runtime_error("Unexpected end of state file");
    }
}

std::pair<std::string, Tensor> readTensor(std::istream& stream) {
    const auto name_size = readBinary<std::uint32_t>(stream);

    if (name_size == 0 || !std::in_range<std::size_t>(name_size) ||
        !std::in_range<std::streamsize>(name_size)) {
        throw std::runtime_error("Invalid tensor name length");
    }

    validateRemainingBytes(stream, name_size);

    std::string name(name_size, '\0');
    stream.read(name.data(), name.size());

    if (!stream) {
        throw std::runtime_error("Failed to read tensor name");
    }

    const auto dtype = decodeDtype(static_cast<SerializedDtype>(readBinary<std::uint32_t>(stream)));

    af::dim4 shape;
    std::uint64_t elements = 1;

    for (int i = 0; i < 4; ++i) {
        const auto dim = readBinary<std::uint64_t>(stream);

        if (dim == 0 || !std::in_range<dim_t>(dim)) {
            throw std::runtime_error("Invalid tensor dimension: " + name);
        }

        if (elements > std::numeric_limits<std::uint64_t>::max() / dim) {
            throw std::runtime_error("Tensor element count overflow: " + name);
        }

        elements *= dim;
        shape[i] = static_cast<dim_t>(dim);
    }

    if (!std::in_range<dim_t>(elements)) {
        throw std::runtime_error("Tensor element count exceeds limit: " + name);
    }

    const auto dtype_size = af::getSizeOf(dtype);

    if (elements > std::numeric_limits<std::uint64_t>::max() / dtype_size) {
        throw std::runtime_error("Tensor payload size overflow: " + name);
    }

    const auto expected_size = elements * dtype_size;
    const auto payload_size = readBinary<std::uint64_t>(stream);

    if (payload_size != expected_size) {
        throw std::runtime_error("Tensor payload size mismatch: " + name);
    }

    if (!std::in_range<std::size_t>(payload_size) ||
        !std::in_range<std::streamsize>(payload_size)) {
        throw std::runtime_error("Tensor payload exceeds size limit: " + name);
    }

    validateRemainingBytes(stream, payload_size);

    std::vector<char> data(static_cast<std::size_t>(payload_size));

    stream.read(data.data(), data.size());

    if (!stream) {
        throw std::runtime_error("Failed to read tensor payload: " + name);
    }

    af::array array(shape, dtype);
    array.write(data.data(), data.size(), afHost);

    return {std::move(name), Tensor(array)};
}

void writeTensor(std::ostream& stream, const std::string& name, const Tensor& tensor) {
    if (name.empty() || tensor.data().elements() == 0) {
        throw std::invalid_argument("Name and tensor cannot be empty");
    }

    if (!std::in_range<std::uint32_t>(name.size())) {
        throw std::out_of_range("Name doesn't fit in uint32");
    }

    const auto dtype = encodeDtype(tensor.data().type());
    const auto shape = tensor.shape();
    const auto size = tensor.data().bytes();

    if (!std::in_range<std::streamsize>(size) || !std::in_range<std::streamsize>(name.size())) {
        throw std::out_of_range("Tensor record exceeds stream size limit");
    }

    writeBinary<std::uint32_t>(stream, name.size());

    stream.write(name.data(), name.size());

    if (!stream) {
        throw std::runtime_error("Failed to write tensor name");
    }

    writeBinary<std::uint32_t>(stream, static_cast<std::uint32_t>(dtype));

    for (int i = 0; i < 4; ++i) {
        writeBinary<std::uint64_t>(stream, shape[i]);
    }

    std::vector<char> data(size);
    tensor.data().host(static_cast<void*>(data.data()));

    writeBinary<std::uint64_t>(stream, data.size());

    stream.write(data.data(), data.size());

    if (!stream) {
        throw std::runtime_error("Failed to write tensor payload");
    }
}

void writeHeader(std::ostream& stream, std::string_view magic, std::uint32_t version) {
    stream.write(magic.data(), magic.size());
    writeBinary<std::uint32_t>(stream, version);
}

void readHeader(std::istream& stream, std::string_view expected_magic,
                std::uint32_t expected_version) {
    std::string magic(expected_magic.size(), '\0');
    stream.read(magic.data(), magic.size());

    if (!stream || magic != expected_magic) {
        throw std::runtime_error("Invalid state file magic");
    }

    const auto version = readBinary<std::uint32_t>(stream);

    if (version != expected_version) {
        throw std::runtime_error("Unsupported state file version");
    }
}

void writeTensorMap(std::ostream& stream, const nn::StateDict& state) {
    writeBinary<std::uint64_t>(stream, state.size());

    for (const auto& [name, tensor] : state) {
        writeTensor(stream, name, tensor);
    }
}

nn::StateDict readTensorMap(std::istream& stream) {
    const auto tensor_count = readBinary<std::uint64_t>(stream);

    nn::StateDict state;

    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        auto [name, tensor] = readTensor(stream);

        auto [it, inserted] = state.emplace(std::move(name), std::move(tensor));

        if (!inserted) {
            throw std::runtime_error("Duplicate tensor name: " + it->first);
        }
    }

    return state;
}

void validateEndOfFile(std::istream& stream) {
    if (stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected trailing data");
    }

    if (stream.bad() || !stream.eof()) {
        throw std::runtime_error("Failed to read state file");
    }
}

void writeStateFile(const nn::StateDict& state, const std::filesystem::path& path) {
    if (std::endian::native != std::endian::little) {
        throw std::runtime_error("Neuro requires little-endian");
    }

    std::ofstream stream(path, std::ios::binary);

    if (!stream) {
        throw std::runtime_error("Failed to open state file: " + path.string());
    }

    writeHeader(stream, MAGIC, FORMAT_VERSION);
    writeTensorMap(stream, state);

    stream.close();

    if (!stream) {
        throw std::runtime_error("Failed to finalize state file: " + path.string());
    }
}

std::filesystem::path createTemporaryFile(const std::filesystem::path& destination) {
#ifdef __linux__
    std::string path = destination.string() + ".tmp.XXXXXX";

    int fd = mkstemp(path.data());

    if (fd == -1) {
        throw std::runtime_error("Failed to create temporary file");
    }

    if (close(fd) == -1) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw std::runtime_error("Failed to close temporary file");
    }

    return path;
#else
    throw std::runtime_error("Atomic saving is only supported on Linux");
#endif
}

template <typename Writer> void atomicSave(const std::filesystem::path& path, Writer&& writer) {
    const auto temporary = createTemporaryFile(path);

    try {
        std::forward<Writer>(writer)(temporary);
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
}

} // namespace

void save(const nn::StateDict& state, const std::filesystem::path& path) {
    atomicSave(path, [&](const auto& temporary) { writeStateFile(state, temporary); });
}

nn::StateDict load(const std::filesystem::path& path) {
    if (std::endian::native != std::endian::little) {
        throw std::runtime_error("Neuro requires little-endian");
    }

    std::ifstream stream(path, std::ios::binary);

    if (!stream) {
        throw std::runtime_error("Failed to open state file: " + path.string());
    }

    readHeader(stream, MAGIC, FORMAT_VERSION);
    auto state = readTensorMap(stream);
    validateEndOfFile(stream);

    return state;
}

} // namespace neuro
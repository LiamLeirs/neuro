#include "neuro/GradMode.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/nn/Linear.hpp"

#include <af/algorithm.h>
#include <af/arith.h>
#include <af/data.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <stdexcept>
#include <vector>

using namespace neuro;
using namespace neuro::nn;

class SerializationTest : public testing::Test {
protected:
    std::filesystem::path directory;
    std::filesystem::path path;

    void SetUp() override {
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();

        directory =
            std::filesystem::temp_directory_path() / ("neuro_test_" + std::to_string(timestamp));

        std::filesystem::create_directory(directory);
        path = directory / "state.neuro";
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
    }

    std::vector<unsigned char> readFile() {
        std::ifstream stream(path, std::ios::binary);

        return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    }

    void writeFile(const std::vector<unsigned char>& bytes) {
        std::ofstream stream(path, std::ios::binary);

        stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }

    void saveSample() {
        save(StateDict{{"weight", Tensor({1.0f, 2.0f, 3.0f})}}, path);
    }
};

TEST_F(SerializationTest, RoundTripPreservesTensorValues) {
    StateDict state{{"layer.weight", Tensor({1.5f, -2.0f, 3.25f}, true)},
                    {"layer.bias", Tensor({0.5f, -0.5f})}};

    save(state, path);
    auto restored = load(path);

    ASSERT_EQ(restored.size(), state.size());

    for (const auto& [name, tensor] : state) {
        ASSERT_TRUE(restored.contains(name));

        const auto& result = restored.at(name);

        EXPECT_EQ(result.shape(), tensor.shape());
        EXPECT_EQ(result.data().type(), tensor.data().type());
        EXPECT_FALSE(result.requires_grad());

        EXPECT_EQ(af::max<float>(af::abs(result.data() - tensor.data())), 0.0f);
    }
}

TEST_F(SerializationTest, RoundTripPreservesShapesAndDtypes) {
    StateDict state;

    const std::vector<af::dtype> dtypes{f32, f64, s32, u32, s64, u64, s16, u16, u8, b8};

    for (std::size_t i = 0; i < dtypes.size(); ++i) {
        state.emplace(std::to_string(i), Tensor(af::constant(1, af::dim4(2, 3, 4, 2), dtypes[i])));
    }

    save(state, path);
    auto restored = load(path);

    ASSERT_EQ(restored.size(), state.size());

    for (const auto& [name, tensor] : state) {
        SCOPED_TRACE(name);

        const auto& result = restored.at(name);

        EXPECT_EQ(result.shape(), tensor.shape());
        EXPECT_EQ(result.data().type(), tensor.data().type());

        std::vector<char> expected(tensor.data().bytes());
        std::vector<char> actual(result.data().bytes());

        tensor.data().host(static_cast<void*>(expected.data()));
        result.data().host(static_cast<void*>(actual.data()));

        EXPECT_EQ(actual, expected);
    }
}

TEST_F(SerializationTest, SupportsEmptyState) {
    save(StateDict{}, path);

    EXPECT_TRUE(load(path).empty());
}

TEST_F(SerializationTest, OverwritesExistingFile) {
    saveSample();

    save(StateDict{{"bias", Tensor({5.0f})}}, path);

    auto restored = load(path);

    ASSERT_EQ(restored.size(), 1u);
    EXPECT_TRUE(restored.contains("bias"));
    EXPECT_FALSE(restored.contains("weight"));
}

TEST_F(SerializationTest, WritesExpectedBinaryFormat) {
    save(StateDict{{"x", Tensor({1.0f})}}, path);

    const std::vector<unsigned char> expected{// Magic
                                              'N', 'E', 'U', 'R', 'O',

                                              // Format version: 1
                                              1, 0, 0, 0,

                                              // Tensor count: 1
                                              1, 0, 0, 0, 0, 0, 0, 0,

                                              // Name length: 1
                                              1, 0, 0, 0,

                                              // Name
                                              'x',

                                              // Float32 dtype identifier: 1
                                              1, 0, 0, 0,

                                              // Shape: (1, 1, 1, 1)
                                              1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
                                              0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,

                                              // Payload size: 4
                                              4, 0, 0, 0, 0, 0, 0, 0,

                                              // Float32 value: 1.0
                                              0x00, 0x00, 0x80, 0x3F};

    EXPECT_EQ(readFile(), expected);
}

TEST_F(SerializationTest, RejectsInvalidMetadata) {
    saveSample();
    const auto original = readFile();

    auto expectRejected = [&](std::size_t offset, unsigned char value) {
        auto bytes = original;
        bytes.at(offset) = value;

        writeFile(bytes);

        EXPECT_THROW(load(path), std::runtime_error);
    };

    {
        SCOPED_TRACE("Invalid magic");
        expectRejected(0, 'X');
    }

    {
        SCOPED_TRACE("Unsupported version");
        expectRejected(5, 99);
    }

    {
        SCOPED_TRACE("Invalid tensor count");
        expectRejected(9, 2);
    }

    {
        SCOPED_TRACE("Empty name");
        expectRejected(17, 0);
    }

    {
        SCOPED_TRACE("Unknown dtype");
        expectRejected(27, 255);
    }

    {
        SCOPED_TRACE("Zero dimension");
        expectRejected(31, 0);
    }

    {
        SCOPED_TRACE("Payload size mismatch");
        expectRejected(63, 99);
    }
}

TEST_F(SerializationTest, RejectsTruncatedFiles) {
    saveSample();
    const auto original = readFile();

    const std::vector<std::size_t> lengths{0, 3, 7, 15, 19, 24, 29, 40, 67, 75};

    for (auto length : lengths) {
        SCOPED_TRACE(length);

        auto bytes = original;
        bytes.resize(length);

        writeFile(bytes);

        EXPECT_THROW(load(path), std::runtime_error);
    }
}

TEST_F(SerializationTest, RejectsTrailingBytes) {
    saveSample();

    auto bytes = readFile();
    bytes.push_back(0xFF);

    writeFile(bytes);

    EXPECT_THROW(load(path), std::runtime_error);
}

TEST_F(SerializationTest, RejectsDuplicateTensorNames) {
    saveSample();

    auto bytes = readFile();

    // Copy the entire tensor record, excluding the file header.
    const std::vector<unsigned char> record(bytes.begin() + 17, bytes.end());

    bytes.insert(bytes.end(), record.begin(), record.end());

    // Declare two tensors instead of one.
    bytes.at(9) = 2;

    writeFile(bytes);

    EXPECT_THROW(load(path), std::runtime_error);
}

TEST_F(SerializationTest, RejectsOversizedNameBeforeAllocation) {
    saveSample();

    auto bytes = readFile();

    // Declare a name length of UINT32_MAX.
    for (std::size_t i = 17; i < 21; ++i) {
        bytes.at(i) = 0xFF;
    }

    writeFile(bytes);

    EXPECT_THROW(load(path), std::runtime_error);
}

TEST_F(SerializationTest, RejectsOversizedPayloadBeforeAllocation) {
    saveSample();

    auto bytes = readFile();

    // Declare 2^30 float32 elements.
    // First dimension: 1,073,741,824.
    for (std::size_t i = 31; i < 39; ++i) {
        bytes.at(i) = 0;
    }

    bytes.at(34) = 0x40;

    // Corresponding payload: 2^32 bytes (4 GiB).
    for (std::size_t i = 63; i < 71; ++i) {
        bytes.at(i) = 0;
    }

    bytes.at(67) = 1;

    writeFile(bytes);

    EXPECT_THROW(load(path), std::runtime_error);
}

TEST_F(SerializationTest, RejectsNonexistentFile) {
    EXPECT_THROW(load(path), std::runtime_error);
}

TEST_F(SerializationTest, RejectsInvalidSavePath) {
    EXPECT_THROW(save(StateDict{}, directory / "missing" / "state.neuro"), std::runtime_error);
}

TEST_F(SerializationTest, RejectsInvalidStateEntries) {
    EXPECT_THROW(save(StateDict{{"", Tensor({1.0f})}}, path), std::invalid_argument);

    EXPECT_THROW(save(StateDict{{"weight", Tensor()}}, path), std::invalid_argument);
}

TEST_F(SerializationTest, RestoresModelPredictions) {
    Linear original(3, 2);

    Tensor input(af::constant(2.0, af::dim4(4, 3), f32));

    NoGradGuard guard;

    Tensor expected = original(input);

    save(original.stateDict(), path);

    Linear restored(3, 2);
    restored.loadStateDict(load(path));

    Tensor actual = restored(input);

    EXPECT_EQ(actual.shape(), expected.shape());

    EXPECT_LT(af::max<float>(af::abs(actual.data() - expected.data())), 1e-6f);
}

TEST_F(SerializationTest, FailedSavePreservesExistingFile) {
    saveSample();
    const auto original = readFile();

    StateDict invalid{{"bias", Tensor({5.0f})}, {"weight", Tensor()}};

    EXPECT_THROW(save(invalid, path), std::invalid_argument);

    EXPECT_EQ(readFile(), original);
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory),
                            std::filesystem::directory_iterator{}),
              1);
}

TEST_F(SerializationTest, FailedInitialSaveLeavesNoFiles) {
    StateDict invalid{{"bias", Tensor({5.0f})}, {"weight", Tensor()}};

    EXPECT_THROW(save(invalid, path), std::invalid_argument);

    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_TRUE(std::filesystem::is_empty(directory));
}

TEST_F(SerializationTest, FailedRenameRemovesTemporaryFile) {
    std::filesystem::create_directory(path);

    EXPECT_THROW(save(StateDict{{"weight", Tensor({1.0f})}}, path),
                 std::filesystem::filesystem_error);

    EXPECT_TRUE(std::filesystem::is_directory(path));
    EXPECT_TRUE(std::filesystem::is_empty(path));

    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory),
                            std::filesystem::directory_iterator{}),
              1);
}

TEST_F(SerializationTest, SuccessfulSaveLeavesNoTemporaryFiles) {
    saveSample();
    save(StateDict{{"weight", Tensor({5.0f})}}, path);

    EXPECT_TRUE(std::filesystem::is_regular_file(path));

    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory),
                            std::filesystem::directory_iterator{}),
              1);
}
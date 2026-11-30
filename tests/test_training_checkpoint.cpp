#include "fixtures/TemporaryDirectory.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/optim/AdamW.hpp"
#include "neuro/optim/ReduceLROnPlateau.hpp"
#include "neuro/optim/SGD.hpp"
#include "neuro/optim/StepLR.hpp"

#include <arrayfire.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace neuro;
namespace {
class TrainingCheckpointTest : public ::testing::Test {
protected:
    test::TemporaryDirectory directory;
    std::filesystem::path path = directory.path / "checkpoint.neuro";
    Tensor parameter{af::constant(2.0f, 1), true};
    AdamW optimizer{{parameter}, 0.01};
    StepLR scheduler{optimizer, 2, 0.5};

    void step() {
        optimizer.zeroGrad();
        (parameter * parameter).sum().backward();
        optimizer.step();
        scheduler.step();
    }
    TrainingCheckpoint snapshot() {
        return {{{"weight", Tensor(parameter.data().copy())}},
                optimizer.stateDict(),
                scheduler.stateDict(),
                3};
    }
    std::vector<char> bytes() {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }
    void write(const std::vector<char>& data) {
        std::ofstream out(path, std::ios::binary);
        out.write(data.data(), data.size());
    }
};
void expectTensor(const Tensor& a, const Tensor& b) {
    ASSERT_EQ(a.shape(), b.shape());
    ASSERT_EQ(a.data().type(), b.data().type());
    EXPECT_EQ(af::max<float>(af::abs(a.data() - b.data())), 0.0f);
}
void expectCheckpoint(const TrainingCheckpoint& a, const TrainingCheckpoint& b) {
    EXPECT_EQ(a.epoch, b.epoch);
    ASSERT_EQ(a.model.size(), b.model.size());
    for (const auto& [key, tensor] : b.model)
        expectTensor(a.model.at(key), tensor);
    EXPECT_EQ(a.optimizer.type, b.optimizer.type);
    EXPECT_EQ(a.optimizer.scalars, b.optimizer.scalars);
    EXPECT_EQ(a.optimizer.integers, b.optimizer.integers);
    ASSERT_EQ(a.optimizer.parameters.size(), b.optimizer.parameters.size());
    for (std::size_t i = 0; i < b.optimizer.parameters.size(); ++i) {
        EXPECT_EQ(a.optimizer.parameters[i].shape, b.optimizer.parameters[i].shape);
        EXPECT_EQ(a.optimizer.parameters[i].type, b.optimizer.parameters[i].type);
    }
    ASSERT_EQ(a.optimizer.tensors.size(), b.optimizer.tensors.size());
    for (const auto& [key, tensor] : b.optimizer.tensors)
        expectTensor(a.optimizer.tensors.at(key), tensor);
    ASSERT_EQ(a.scheduler.has_value(), b.scheduler.has_value());
    if (b.scheduler) {
        EXPECT_EQ(a.scheduler->type, b.scheduler->type);
        EXPECT_EQ(a.scheduler->scalars, b.scheduler->scalars);
        EXPECT_EQ(a.scheduler->integers, b.scheduler->integers);
    }
}
} // namespace

TEST_F(TrainingCheckpointTest, RoundTripTrainedAdamWAndStepLR) {
    for (int i = 0; i < 3; ++i)
        step();
    auto state = snapshot();
    saveCheckpoint(state, path);
    expectCheckpoint(loadCheckpoint(path), state);
}
TEST_F(TrainingCheckpointTest, RoundTripWithoutScheduler) {
    SGD sgd({parameter}, 0.1);
    auto state = snapshot();
    state.optimizer = sgd.stateDict();
    state.scheduler.reset();
    state.epoch = std::numeric_limits<std::uint64_t>::max();
    saveCheckpoint(state, path);
    expectCheckpoint(loadCheckpoint(path), state);
}
TEST_F(TrainingCheckpointTest, RoundTripPlateauBeforeAndAfterObservation) {
    ReduceLROnPlateau plateau(optimizer, PlateauMode::Max, 0.5, 2);
    for (int i = 0; i < 2; ++i) {
        auto state = snapshot();
        state.scheduler = plateau.stateDict();
        saveCheckpoint(state, path);
        expectCheckpoint(loadCheckpoint(path), state);
        plateau.step(0.8);
        plateau.step(0.7);
    }
}
TEST_F(TrainingCheckpointTest, ResumesIdenticalParameterUpdates) {
    for (int i = 0; i < 3; ++i)
        step();
    saveCheckpoint(snapshot(), path);
    auto state = loadCheckpoint(path);
    Tensor restored(af::constant(0.0f, 1), true);
    AdamW restored_optimizer({restored}, 0.2);
    StepLR restored_scheduler(restored_optimizer, 7, 0.8);
    restored.copyFrom(state.model.at("weight"));
    restored_optimizer.loadStateDict(state.optimizer);
    restored_scheduler.loadStateDict(*state.scheduler);
    for (int i = 0; i < 8; ++i) {
        step();
        restored_optimizer.zeroGrad();
        (restored * restored).sum().backward();
        restored_optimizer.step();
        restored_scheduler.step();
        expectTensor(restored, parameter);
        EXPECT_DOUBLE_EQ(restored_optimizer.learningRate(), optimizer.learningRate());
    }
}
TEST_F(TrainingCheckpointTest, RejectsWrongFileKind) {
    auto state = snapshot();
    save(state.model, path);
    EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
    saveCheckpoint(state, path);
    EXPECT_THROW(load(path), std::runtime_error);
}
TEST_F(TrainingCheckpointTest, RejectsUnsupportedVersion) {
    saveCheckpoint(snapshot(), path);
    auto data = bytes();
    ASSERT_GT(data.size(), 10u);
    data[6] = 2;
    write(data);
    EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
}
TEST_F(TrainingCheckpointTest, RejectsTruncationAndTrailingData) {
    saveCheckpoint(snapshot(), path);
    const auto data = bytes();
    for (auto size : {std::size_t{0}, std::size_t{9}, data.size() / 2, data.size() - 1}) {
        SCOPED_TRACE(size);
        write(std::vector<char>(data.begin(), data.begin() + size));
        EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
    }
    auto extra = data;
    extra.push_back(0);
    write(extra);
    EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
}
TEST_F(TrainingCheckpointTest, RejectsInvalidSchedulerFlag) {
    auto state = snapshot();
    state.scheduler.reset();
    saveCheckpoint(state, path);
    auto data = bytes();
    ASSERT_FALSE(data.empty());
    data.back() = 2;
    write(data);
    EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
}
TEST_F(TrainingCheckpointTest, FailedReplacementPreservesOriginal) {
    auto state = snapshot();
    saveCheckpoint(state, path);
    const auto original = bytes();
    state.optimizer.type.clear();
    EXPECT_THROW(saveCheckpoint(state, path), std::invalid_argument);
    EXPECT_EQ(bytes(), original);
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory.path),
                            std::filesystem::directory_iterator{}),
              1);
}
TEST_F(TrainingCheckpointTest, RejectsOversizedStringBeforeAllocation) {
    TrainingCheckpoint state;
    state.optimizer.type = "SGD";
    saveCheckpoint(state, path);
    auto data = bytes();
    // magic (6), version (4), epoch (8), empty model count (8)
    ASSERT_GE(data.size(), 30u);
    for (int i = 26; i < 30; ++i)
        data[i] = static_cast<char>(0xff);
    write(data);
    EXPECT_THROW(loadCheckpoint(path), std::runtime_error);
}

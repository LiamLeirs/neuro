#include "fixtures/TemporaryDirectory.hpp"
#include "neuro/Serialization.hpp"
#include "neuro/Trainer.hpp"
#include "neuro/data/TensorDataset.hpp"
#include "neuro/nn/Linear.hpp"
#include "neuro/nn/loss/MSELoss.hpp"
#include "neuro/optim/AdamW.hpp"
#include "neuro/optim/ExponentialLR.hpp"
#include "neuro/optim/StepLR.hpp"

#include <arrayfire.h>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace neuro;
namespace {
void expectTensors(const nn::StateDict& actual, const nn::StateDict& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (const auto& [key, tensor] : expected) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(actual.contains(key));
        const auto& value = actual.at(key);
        ASSERT_EQ(value.shape(), tensor.shape());
        ASSERT_EQ(value.data().type(), tensor.data().type());
        EXPECT_LE(af::max<float>(af::abs(value.data() - tensor.data())), 1e-6f);
    }
}
void expectState(const TrainingCheckpoint& a, const TrainingCheckpoint& b) {
    EXPECT_EQ(a.epoch, b.epoch);
    expectTensors(a.model, b.model);
    EXPECT_EQ(a.optimizer.type, b.optimizer.type);
    EXPECT_EQ(a.optimizer.scalars, b.optimizer.scalars);
    EXPECT_EQ(a.optimizer.integers, b.optimizer.integers);
    expectTensors(a.optimizer.tensors, b.optimizer.tensors);
    ASSERT_EQ(a.optimizer.parameters.size(), b.optimizer.parameters.size());
    for (std::size_t i = 0; i < b.optimizer.parameters.size(); ++i) {
        EXPECT_EQ(a.optimizer.parameters[i].shape, b.optimizer.parameters[i].shape);
        EXPECT_EQ(a.optimizer.parameters[i].type, b.optimizer.parameters[i].type);
    }
    ASSERT_EQ(a.scheduler.has_value(), b.scheduler.has_value());
    if (b.scheduler) {
        EXPECT_EQ(a.scheduler->type, b.scheduler->type);
        EXPECT_EQ(a.scheduler->scalars, b.scheduler->scalars);
        EXPECT_EQ(a.scheduler->integers, b.scheduler->integers);
    }
}
class TrainerCheckpointIntegration : public ::testing::Test {
protected:
    TensorDataset dataset{
        std::vector<Tensor>{Tensor{0.f}, Tensor{1.f}, Tensor{2.f}, Tensor{3.f}, Tensor{4.f}},
        std::vector<Tensor>{Tensor{1.f}, Tensor{3.f}, Tensor{5.f}, Tensor{7.f}, Tensor{9.f}}};
    DataLoader loader{dataset, 2, false};
    nn::Linear model{1, 1};
    nn::MSELoss criterion;
    AdamW optim{model.parameters(), 0.01};
    Trainer trainer{model, optim, criterion, TrainerConfig{.verbosity = Verbosity::Silent}};
};
class ConstantMetric : public metrics::Metric {
public:
    void update(const Tensor&, const Tensor&) override {}
    double compute() const override {
        return 1.0;
    }
    void reset() override {}
};
} // namespace

TEST_F(TrainerCheckpointIntegration, CountsEpochsAcrossFitsOnly) {
    EXPECT_EQ(trainer.completedEpochs(), 0u);
    trainer.fit(loader, 2);
    trainer.evaluate(loader);
    trainer.fit(loader, 0);
    EXPECT_EQ(trainer.completedEpochs(), 2u);
    trainer.fit(loader, loader, 3);
    EXPECT_EQ(trainer.completedEpochs(), 5u);
    EXPECT_EQ(trainer.stateDict().epoch, 5u);
}
TEST_F(TrainerCheckpointIntegration, CountsEarlyStoppedEpoch) {
    EarlyStopping stop(PlateauMode::Min, 1);
    trainer.addMetric<ConstantMetric>("constant");
    trainer.setEarlyStopping(stop, "constant");
    auto history = trainer.fit(loader, 10);
    ASSERT_EQ(history.size(), 2u);
    EXPECT_EQ(trainer.completedEpochs(), 2u);
    EXPECT_TRUE(trainer.fit(loader, 2).empty());
    EXPECT_EQ(trainer.completedEpochs(), 2u);
}
TEST_F(TrainerCheckpointIntegration, RejectsOverflowBeforeTraining) {
    auto state = trainer.stateDict();
    state.epoch = std::numeric_limits<std::uint64_t>::max() - 1;
    trainer.loadStateDict(state);
    trainer.fit(loader, 1);
    auto before = trainer.stateDict();
    EXPECT_EQ(before.epoch, std::numeric_limits<std::uint64_t>::max());
    EXPECT_THROW(trainer.fit(loader, 1), std::overflow_error);
    expectState(trainer.stateDict(), before);
}
TEST_F(TrainerCheckpointIntegration, RestoresWithoutScheduler) {
    trainer.fit(loader, 2);
    auto saved = trainer.stateDict();
    ASSERT_FALSE(saved.scheduler);
    trainer.fit(loader, 2);
    trainer.loadStateDict(saved);
    expectState(trainer.stateDict(), saved);
    trainer.fit(loader, 1);
    EXPECT_EQ(trainer.completedEpochs(), 3u);
}
TEST_F(TrainerCheckpointIntegration, RestoresStepScheduler) {
    StepLR scheduler(optim, 2, 0.5);
    trainer.setScheduler(scheduler);
    trainer.fit(loader, 3);
    auto saved = trainer.stateDict();
    ASSERT_TRUE(saved.scheduler);
    EXPECT_EQ(saved.scheduler->type, "StepLR");
    trainer.fit(loader, 2);
    trainer.loadStateDict(saved);
    expectState(trainer.stateDict(), saved);
    trainer.fit(loader, 1);
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.0025);
}
TEST_F(TrainerCheckpointIntegration, RestoresPlateauSchedulerMidPatience) {
    ReduceLROnPlateau scheduler(optim, PlateauMode::Min, 0.5, 2);
    trainer.addMetric<ConstantMetric>("constant");
    trainer.setScheduler(scheduler, "constant");
    trainer.fit(loader, 3);
    auto saved = trainer.stateDict();
    ASSERT_TRUE(saved.scheduler);
    EXPECT_EQ(saved.scheduler->type, "ReduceLROnPlateau");
    EXPECT_EQ(saved.scheduler->integers.at("bad_epochs"), 2u);
    trainer.fit(loader, 2);
    trainer.loadStateDict(saved);
    expectState(trainer.stateDict(), saved);
    trainer.fit(loader, 1);
    EXPECT_DOUBLE_EQ(optim.learningRate(), 0.005);
}
TEST_F(TrainerCheckpointIntegration, RejectsMissingSchedulerBeforeMutation) {
    auto saved = trainer.stateDict();
    StepLR scheduler(optim, 2, 0.5);
    trainer.setScheduler(scheduler);
    trainer.fit(loader, 2);
    auto before = trainer.stateDict();
    EXPECT_THROW(trainer.loadStateDict(saved), std::invalid_argument);
    expectState(trainer.stateDict(), before);
}
TEST_F(TrainerCheckpointIntegration, RejectsUnexpectedSchedulerBeforeMutation) {
    ReduceLROnPlateau scheduler(optim);
    trainer.setScheduler(scheduler, "loss");
    auto saved = trainer.stateDict();
    trainer.clearScheduler();
    trainer.fit(loader, 2);
    auto before = trainer.stateDict();
    EXPECT_THROW(trainer.loadStateDict(saved), std::invalid_argument);
    expectState(trainer.stateDict(), before);
}
TEST_F(TrainerCheckpointIntegration, RejectsDifferentSchedulerTypesBeforeMutation) {
    StepLR step(optim, 2, 0.5);
    trainer.setScheduler(step);
    auto saved = trainer.stateDict();
    ExponentialLR exponential(optim, 0.9);
    trainer.setScheduler(exponential);
    trainer.fit(loader, 2);
    auto before = trainer.stateDict();
    EXPECT_THROW(trainer.loadStateDict(saved), std::invalid_argument);
    expectState(trainer.stateDict(), before);
    ReduceLROnPlateau plateau(optim);
    trainer.setScheduler(plateau, "loss");
    before = trainer.stateDict();
    EXPECT_THROW(trainer.loadStateDict(saved), std::invalid_argument);
    expectState(trainer.stateDict(), before);
}
TEST_F(TrainerCheckpointIntegration, SnapshotRemainsIndependentOfTraining) {
    trainer.fit(loader, 2);
    auto saved = trainer.stateDict();
    auto reference = trainer.stateDict();
    trainer.fit(loader, 3);
    expectState(saved, reference);
    trainer.loadStateDict(saved);
    trainer.fit(loader, 1);
    expectState(saved, reference);
}
TEST_F(TrainerCheckpointIntegration, ResumesDeterministicTrainingFromFile) {
    StepLR scheduler(optim, 2, 0.5);
    trainer.setScheduler(scheduler);
    trainer.fit(loader, 3);
    test::TemporaryDirectory directory;
    auto path = directory.path / "training.neuro";
    saveCheckpoint(trainer.stateDict(), path);
    nn::Linear resumed_model(1, 1);
    AdamW resumed_optim(resumed_model.parameters(), 0.1);
    StepLR resumed_scheduler(resumed_optim, 7, 0.9);
    Trainer resumed(resumed_model, resumed_optim, criterion,
                    TrainerConfig{.verbosity = Verbosity::Silent});
    resumed.setScheduler(resumed_scheduler);
    resumed.loadStateDict(loadCheckpoint(path));
    expectState(resumed.stateDict(), trainer.stateDict());
    DataLoader resumed_loader(dataset, 2, false);
    for (int i = 0; i < 4; ++i) {
        auto expected = trainer.fit(loader, 1);
        auto actual = resumed.fit(resumed_loader, 1);
        EXPECT_NEAR(actual.at(0).at("loss"), expected.at(0).at("loss"), 1e-6);
        expectState(resumed.stateDict(), trainer.stateDict());
    }
    EXPECT_EQ(resumed.completedEpochs(), 7u);
}

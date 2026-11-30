#include "neuro/optim/CosineAnnealingLR.hpp"
#include "neuro/optim/ExponentialLR.hpp"
#include "neuro/optim/ReduceLROnPlateau.hpp"
#include "neuro/optim/SGD.hpp"
#include "neuro/optim/SchedulerState.hpp"
#include "neuro/optim/StepLR.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace neuro;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

void expectStateEqual(const SchedulerState& actual, const SchedulerState& expected) {
    EXPECT_EQ(actual.type, expected.type);
    EXPECT_EQ(actual.scalars, expected.scalars);
    EXPECT_EQ(actual.integers, expected.integers);
}

template <typename Scheduler> Scheduler makeScheduler(Optimizer& optimizer) {
    if constexpr (std::is_same_v<Scheduler, StepLR>) {
        return StepLR(optimizer, 3, 0.5);
    } else if constexpr (std::is_same_v<Scheduler, ExponentialLR>) {
        return ExponentialLR(optimizer, 0.9);
    } else if constexpr (std::is_same_v<Scheduler, CosineAnnealingLR>) {
        return CosineAnnealingLR(optimizer, 12, 0.001);
    }
}

template <typename Scheduler> Scheduler makeDifferentScheduler(Optimizer& optimizer) {
    if constexpr (std::is_same_v<Scheduler, StepLR>) {
        return StepLR(optimizer, 7, 0.8);
    } else if constexpr (std::is_same_v<Scheduler, ExponentialLR>) {
        return ExponentialLR(optimizer, 0.5);
    } else if constexpr (std::is_same_v<Scheduler, CosineAnnealingLR>) {
        return CosineAnnealingLR(optimizer, 30, 0.0001);
    }
}

template <typename Scheduler>
void expectRejectedState(Scheduler& scheduler, const SchedulerState& invalid_state) {
    const auto before = scheduler.stateDict();
    const double lr = scheduler.optimizer().learningRate();

    EXPECT_THROW(scheduler.loadStateDict(invalid_state), std::invalid_argument);

    expectStateEqual(scheduler.stateDict(), before);
    EXPECT_DOUBLE_EQ(scheduler.optimizer().learningRate(), lr);
}

} // namespace

// ============================================================
// Shared epoch-based scheduler state tests
// ============================================================

template <typename T> class EpochSchedulerStateTest : public ::testing::Test {};

using EpochSchedulers = ::testing::Types<StepLR, ExponentialLR, CosineAnnealingLR>;

TYPED_TEST_SUITE(EpochSchedulerStateTest, EpochSchedulers);

TYPED_TEST(EpochSchedulerStateTest, CapturesCommonInitialState) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    const auto state = scheduler.stateDict();

    EXPECT_DOUBLE_EQ(state.scalars.at("base_lr"), 0.01);
    EXPECT_EQ(state.integers.at("last_epoch"), 0u);
}

TYPED_TEST(EpochSchedulerStateTest, CapturesUpdatedEpochCounter) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    for (int i = 0; i < 5; ++i) {
        scheduler.step();
    }

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.integers.at("last_epoch"), 5u);
    EXPECT_DOUBLE_EQ(state.scalars.at("base_lr"), 0.01);
}

TYPED_TEST(EpochSchedulerStateTest, RestoresCompleteState) {
    SGD original_optimizer({}, 0.01);
    auto original = makeScheduler<TypeParam>(original_optimizer);

    for (int i = 0; i < 5; ++i) {
        original.step();
    }

    const auto state = original.stateDict();

    SGD restored_optimizer({}, 0.2);
    auto restored = makeDifferentScheduler<TypeParam>(restored_optimizer);

    restored.loadStateDict(state);

    expectStateEqual(restored.stateDict(), state);
}

TYPED_TEST(EpochSchedulerStateTest, ContinuesIdenticalLearningRateSchedule) {
    SGD original_optimizer({}, 0.01);
    auto original = makeScheduler<TypeParam>(original_optimizer);

    for (int i = 0; i < 5; ++i) {
        original.step();
    }

    const auto optimizer_state = original_optimizer.stateDict();
    const auto scheduler_state = original.stateDict();

    SGD restored_optimizer({}, 0.2);
    auto restored = makeDifferentScheduler<TypeParam>(restored_optimizer);

    restored_optimizer.loadStateDict(optimizer_state);
    restored.loadStateDict(scheduler_state);

    EXPECT_DOUBLE_EQ(original_optimizer.learningRate(), restored_optimizer.learningRate());

    for (int i = 0; i < 20; ++i) {
        original.step();
        restored.step();

        EXPECT_DOUBLE_EQ(original_optimizer.learningRate(), restored_optimizer.learningRate())
            << "Resumed epoch " << i + 1;
    }

    expectStateEqual(restored.stateDict(), original.stateDict());
}

TYPED_TEST(EpochSchedulerStateTest, SnapshotRemainsIndependent) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    scheduler.step();

    auto snapshot = scheduler.stateDict();

    scheduler.step();

    EXPECT_EQ(snapshot.integers.at("last_epoch"), 1u);
    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), 2u);

    snapshot.scalars["base_lr"] = 100.0;
    snapshot.integers["last_epoch"] = 100;

    EXPECT_DOUBLE_EQ(scheduler.stateDict().scalars.at("base_lr"), 0.01);
    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), 2u);
}

TYPED_TEST(EpochSchedulerStateTest, RestoredStateRemainsIndependent) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();

    state.integers["last_epoch"] = 5;
    scheduler.loadStateDict(state);

    const auto expected = scheduler.stateDict();

    state.scalars["base_lr"] = 100.0;
    state.integers["last_epoch"] = 100;

    expectStateEqual(scheduler.stateDict(), expected);
}

TYPED_TEST(EpochSchedulerStateTest, RestorationDoesNotModifyOptimizer) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();

    state.scalars["base_lr"] = 0.2;
    state.integers["last_epoch"] = 5;

    optimizer.setLearningRate(0.005);

    const auto optimizer_before = optimizer.stateDict();

    scheduler.loadStateDict(state);

    const auto optimizer_after = optimizer.stateDict();

    EXPECT_DOUBLE_EQ(optimizer.learningRate(), 0.005);
    EXPECT_EQ(optimizer_before.type, optimizer_after.type);
    EXPECT_EQ(optimizer_before.scalars, optimizer_after.scalars);
    EXPECT_EQ(optimizer_before.integers, optimizer_after.integers);
}

TYPED_TEST(EpochSchedulerStateTest, RejectsIncompatibleSchedulerType) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();
    state.type = "UnknownScheduler";

    expectRejectedState(scheduler, state);
}

TYPED_TEST(EpochSchedulerStateTest, RejectsMissingStateKeys) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    scheduler.step();

    const auto valid = scheduler.stateDict();

    for (const auto& entry : valid.scalars) {
        SCOPED_TRACE(entry.first);

        auto invalid = valid;
        invalid.scalars.erase(entry.first);

        expectRejectedState(scheduler, invalid);
    }

    for (const auto& entry : valid.integers) {
        SCOPED_TRACE(entry.first);

        auto invalid = valid;
        invalid.integers.erase(entry.first);

        expectRejectedState(scheduler, invalid);
    }
}

TYPED_TEST(EpochSchedulerStateTest, RejectsUnexpectedStateKeys) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();
    state.scalars["unexpected"] = 1.0;

    expectRejectedState(scheduler, state);

    state = scheduler.stateDict();
    state.integers["unexpected"] = 1;

    expectRejectedState(scheduler, state);
}

TYPED_TEST(EpochSchedulerStateTest, RejectsInvalidBaseLearningRate) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    scheduler.step();

    for (double lr : {-0.1, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["base_lr"] = lr;

        expectRejectedState(scheduler, state);
    }
}

TYPED_TEST(EpochSchedulerStateTest, SupportsZeroBaseLearningRate) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();

    state.scalars["base_lr"] = 0.0;

    if constexpr (std::is_same_v<TypeParam, CosineAnnealingLR>) {
        state.scalars["eta_min"] = 0.0;
    }

    scheduler.loadStateDict(state);

    expectStateEqual(scheduler.stateDict(), state);
}

TYPED_TEST(EpochSchedulerStateTest, SupportsLargeEpochCounters) {
    constexpr std::uint64_t epoch = std::uint64_t{1} << 40;

    if (epoch >= std::numeric_limits<std::size_t>::max()) {
        GTEST_SKIP() << "Requires a sufficiently wide size_t";
    }

    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();
    state.integers["last_epoch"] = epoch;

    scheduler.loadStateDict(state);

    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), epoch);

    scheduler.step();

    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), epoch + 1);
}

TYPED_TEST(EpochSchedulerStateTest, RejectsEpochCounterOverflow) {
    SGD optimizer({}, 0.01);
    auto scheduler = makeScheduler<TypeParam>(optimizer);

    auto state = scheduler.stateDict();

    state.integers["last_epoch"] = std::numeric_limits<std::size_t>::max();

    scheduler.loadStateDict(state);

    const double lr = optimizer.learningRate();

    EXPECT_THROW(scheduler.step(), std::overflow_error);

    expectStateEqual(scheduler.stateDict(), state);
    EXPECT_DOUBLE_EQ(optimizer.learningRate(), lr);
}

// ============================================================
// StepLR state tests
// ============================================================

TEST(StepLRStateTest, CapturesConfiguration) {
    SGD optimizer({}, 0.01);
    StepLR scheduler(optimizer, 3, 0.5);

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.type, "StepLR");
    EXPECT_EQ(state.scalars.size(), 2u);
    EXPECT_EQ(state.integers.size(), 2u);
    EXPECT_DOUBLE_EQ(state.scalars.at("gamma"), 0.5);
    EXPECT_EQ(state.integers.at("step_size"), 3u);
}

TEST(StepLRStateTest, RejectsInvalidGamma) {
    SGD optimizer({}, 0.01);
    StepLR scheduler(optimizer, 3, 0.5);

    scheduler.step();

    for (double gamma : {0.0, -0.5, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["gamma"] = gamma;

        expectRejectedState(scheduler, state);
    }
}

TEST(StepLRStateTest, RejectsZeroStepSize) {
    SGD optimizer({}, 0.01);
    StepLR scheduler(optimizer, 3, 0.5);

    auto state = scheduler.stateDict();
    state.integers["step_size"] = 0;

    expectRejectedState(scheduler, state);
}

TEST(StepLRStateTest, RestoresPositionWithinDecayInterval) {
    SGD optimizer({}, 0.01);
    StepLR scheduler(optimizer, 3, 0.5);

    auto state = scheduler.stateDict();
    state.integers["last_epoch"] = 2;

    scheduler.loadStateDict(state);
    scheduler.step();

    EXPECT_DOUBLE_EQ(optimizer.learningRate(), 0.005);
}

// ============================================================
// ExponentialLR state tests
// ============================================================

TEST(ExponentialLRStateTest, CapturesConfiguration) {
    SGD optimizer({}, 0.01);
    ExponentialLR scheduler(optimizer, 0.9);

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.type, "ExponentialLR");
    EXPECT_EQ(state.scalars.size(), 2u);
    EXPECT_EQ(state.integers.size(), 1u);
    EXPECT_DOUBLE_EQ(state.scalars.at("gamma"), 0.9);
}

TEST(ExponentialLRStateTest, RejectsInvalidGamma) {
    SGD optimizer({}, 0.01);
    ExponentialLR scheduler(optimizer, 0.9);

    scheduler.step();

    for (double gamma : {0.0, -0.5, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["gamma"] = gamma;

        expectRejectedState(scheduler, state);
    }
}

// ============================================================
// CosineAnnealingLR state tests
// ============================================================

TEST(CosineAnnealingLRStateTest, CapturesConfiguration) {
    SGD optimizer({}, 0.01);
    CosineAnnealingLR scheduler(optimizer, 20, 0.001);

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.type, "CosineAnnealingLR");
    EXPECT_EQ(state.scalars.size(), 2u);
    EXPECT_EQ(state.integers.size(), 2u);
    EXPECT_DOUBLE_EQ(state.scalars.at("eta_min"), 0.001);
    EXPECT_EQ(state.integers.at("t_max"), 20u);
}

TEST(CosineAnnealingLRStateTest, RejectsInvalidMinimumLearningRate) {
    SGD optimizer({}, 0.01);
    CosineAnnealingLR scheduler(optimizer, 20, 0.001);

    scheduler.step();

    for (double eta_min : {-0.1, 0.02, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["eta_min"] = eta_min;

        expectRejectedState(scheduler, state);
    }
}

TEST(CosineAnnealingLRStateTest, RejectsZeroTMax) {
    SGD optimizer({}, 0.01);
    CosineAnnealingLR scheduler(optimizer, 20, 0.001);

    auto state = scheduler.stateDict();
    state.integers["t_max"] = 0;

    expectRejectedState(scheduler, state);
}

TEST(CosineAnnealingLRStateTest, ValidatesAgainstSavedBaseLearningRate) {
    SGD optimizer({}, 0.01);
    CosineAnnealingLR scheduler(optimizer, 20, 0.001);

    auto state = scheduler.stateDict();

    state.scalars["base_lr"] = 0.1;
    state.scalars["eta_min"] = 0.02;

    scheduler.loadStateDict(state);

    expectStateEqual(scheduler.stateDict(), state);
    EXPECT_DOUBLE_EQ(optimizer.learningRate(), 0.01);
}

TEST(CosineAnnealingLRStateTest, RejectsMinimumAboveSavedBaseLearningRate) {
    SGD optimizer({}, 0.1);
    CosineAnnealingLR scheduler(optimizer, 20, 0.001);

    auto state = scheduler.stateDict();

    state.scalars["base_lr"] = 0.005;
    state.scalars["eta_min"] = 0.01;

    expectRejectedState(scheduler, state);
}

TEST(CosineAnnealingLRStateTest, RestoresCompletedSchedule) {
    SGD optimizer({}, 0.01);
    CosineAnnealingLR scheduler(optimizer, 10, 0.001);

    auto state = scheduler.stateDict();
    state.integers["last_epoch"] = 15;

    scheduler.loadStateDict(state);
    scheduler.step();

    EXPECT_DOUBLE_EQ(optimizer.learningRate(), 0.001);
    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), 16u);
}

// ============================================================
// ReduceLROnPlateau state tests
// ============================================================

TEST(ReduceLROnPlateauStateTest, CapturesInitialState) {
    SGD optimizer({}, 0.01);

    ReduceLROnPlateau scheduler(optimizer, PlateauMode::Min, 0.5, 3, 0.001, 0.0001);

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.type, "ReduceLROnPlateau");
    EXPECT_EQ(state.scalars.size(), 3u);
    EXPECT_EQ(state.integers.size(), 4u);

    EXPECT_DOUBLE_EQ(state.scalars.at("factor"), 0.5);
    EXPECT_DOUBLE_EQ(state.scalars.at("threshold"), 0.001);
    EXPECT_DOUBLE_EQ(state.scalars.at("min_lr"), 0.0001);

    EXPECT_EQ(state.integers.at("mode"), 0u);
    EXPECT_EQ(state.integers.at("patience"), 3u);
    EXPECT_EQ(state.integers.at("bad_epochs"), 0u);
    EXPECT_EQ(state.integers.at("last_epoch"), 0u);

    EXPECT_FALSE(state.scalars.contains("best"));
}

TEST(ReduceLROnPlateauStateTest, CapturesObservedMetrics) {
    SGD optimizer({}, 0.01);

    ReduceLROnPlateau scheduler(optimizer, PlateauMode::Min, 0.5, 3);

    scheduler.step(1.0);
    scheduler.step(0.8);
    scheduler.step(0.9);
    scheduler.step(1.0);

    const auto state = scheduler.stateDict();

    EXPECT_DOUBLE_EQ(state.scalars.at("best"), 0.8);
    EXPECT_EQ(state.integers.at("last_epoch"), 4u);
    EXPECT_EQ(state.integers.at("bad_epochs"), 2u);
}

TEST(ReduceLROnPlateauStateTest, CapturesMaxMode) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer, PlateauMode::Max);

    scheduler.step(0.5);
    scheduler.step(0.8);
    scheduler.step(0.7);

    const auto state = scheduler.stateDict();

    EXPECT_EQ(state.integers.at("mode"), 1u);
    EXPECT_DOUBLE_EQ(state.scalars.at("best"), 0.8);
    EXPECT_EQ(state.integers.at("bad_epochs"), 1u);
}

TEST(ReduceLROnPlateauStateTest, RestoresUninitializedState) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    const auto initial = scheduler.stateDict();

    scheduler.step(1.0);
    scheduler.step(2.0);

    scheduler.loadStateDict(initial);

    expectStateEqual(scheduler.stateDict(), initial);

    scheduler.step(10.0);

    EXPECT_DOUBLE_EQ(scheduler.stateDict().scalars.at("best"), 10.0);
    EXPECT_EQ(scheduler.stateDict().integers.at("bad_epochs"), 0u);
}

TEST(ReduceLROnPlateauStateTest, RestoresCompleteState) {
    SGD original_optimizer({}, 0.01);

    ReduceLROnPlateau original(original_optimizer, PlateauMode::Max, 0.5, 3, 0.001, 0.0001);

    original.step(0.8);
    original.step(0.7);
    original.step(0.6);

    const auto state = original.stateDict();

    SGD restored_optimizer({}, 0.2);

    ReduceLROnPlateau restored(restored_optimizer, PlateauMode::Min, 0.8, 10, 0.01, 0.001);

    restored.loadStateDict(state);

    expectStateEqual(restored.stateDict(), state);
}

TEST(ReduceLROnPlateauStateTest, ContinuesIdenticalLearningRateSchedule) {
    for (auto mode : {PlateauMode::Min, PlateauMode::Max}) {
        SCOPED_TRACE(static_cast<int>(mode));

        SGD original_optimizer({}, 0.01);

        ReduceLROnPlateau original(original_optimizer, mode, 0.5, 2, 0.01, 0.001);

        const double sign = mode == PlateauMode::Min ? 1.0 : -1.0;

        original.step(sign * 1.0);
        original.step(sign * 0.8);
        original.step(sign * 0.9);
        original.step(sign * 1.0);

        const auto optimizer_state = original_optimizer.stateDict();
        const auto scheduler_state = original.stateDict();

        SGD restored_optimizer({}, 0.2);

        ReduceLROnPlateau restored(restored_optimizer, PlateauMode::Min, 0.8, 10, 0.1, 0.0);

        restored_optimizer.loadStateDict(optimizer_state);
        restored.loadStateDict(scheduler_state);

        const std::vector<double> metrics{1.1,  0.7,  0.71, 0.72, 0.73, 0.6,  0.61, 0.62,
                                          0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69};

        for (double metric : metrics) {
            original.step(sign * metric);
            restored.step(sign * metric);

            EXPECT_DOUBLE_EQ(original_optimizer.learningRate(), restored_optimizer.learningRate());

            expectStateEqual(restored.stateDict(), original.stateDict());
        }

        EXPECT_DOUBLE_EQ(original_optimizer.learningRate(), 0.001);
    }
}

TEST(ReduceLROnPlateauStateTest, SnapshotRemainsIndependent) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    auto snapshot = scheduler.stateDict();

    scheduler.step(0.5);

    EXPECT_DOUBLE_EQ(snapshot.scalars.at("best"), 1.0);

    snapshot.scalars["best"] = 100.0;

    EXPECT_DOUBLE_EQ(scheduler.stateDict().scalars.at("best"), 0.5);
}

TEST(ReduceLROnPlateauStateTest, RestoredStateRemainsIndependent) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    auto state = scheduler.stateDict();
    scheduler.loadStateDict(state);

    const auto expected = scheduler.stateDict();

    state.scalars["best"] = 100.0;
    state.integers["last_epoch"] = 100;

    expectStateEqual(scheduler.stateDict(), expected);
}

TEST(ReduceLROnPlateauStateTest, RestorationDoesNotModifyOptimizer) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    auto state = scheduler.stateDict();
    state.scalars["min_lr"] = 0.005;

    optimizer.setLearningRate(0.001);

    const auto optimizer_before = optimizer.stateDict();

    scheduler.loadStateDict(state);

    expectStateEqual(scheduler.stateDict(), state);

    EXPECT_DOUBLE_EQ(optimizer.learningRate(), 0.001);
    EXPECT_EQ(optimizer.stateDict().scalars, optimizer_before.scalars);
}

TEST(ReduceLROnPlateauStateTest, RejectsIncompatibleSchedulerType) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    StepLR other(optimizer, 3);

    expectRejectedState(scheduler, other.stateDict());
}

TEST(ReduceLROnPlateauStateTest, RejectsMissingStateKeys) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    const auto valid = scheduler.stateDict();

    for (const auto& entry : valid.scalars) {
        SCOPED_TRACE(entry.first);

        auto invalid = valid;
        invalid.scalars.erase(entry.first);

        expectRejectedState(scheduler, invalid);
    }

    for (const auto& entry : valid.integers) {
        SCOPED_TRACE(entry.first);

        auto invalid = valid;
        invalid.integers.erase(entry.first);

        expectRejectedState(scheduler, invalid);
    }
}

TEST(ReduceLROnPlateauStateTest, RejectsUnexpectedStateKeys) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    auto state = scheduler.stateDict();
    state.scalars["unexpected"] = 1.0;

    expectRejectedState(scheduler, state);

    state = scheduler.stateDict();
    state.integers["unexpected"] = 1;

    expectRejectedState(scheduler, state);
}

TEST(ReduceLROnPlateauStateTest, RejectsInvalidMode) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    auto state = scheduler.stateDict();
    state.integers["mode"] = 2;

    expectRejectedState(scheduler, state);
}

TEST(ReduceLROnPlateauStateTest, RejectsInvalidFactor) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    for (double factor : {0.0, -0.1, 1.0, 2.0, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["factor"] = factor;

        expectRejectedState(scheduler, state);
    }
}

TEST(ReduceLROnPlateauStateTest, RejectsInvalidThreshold) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    for (double threshold : {-0.1, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["threshold"] = threshold;

        expectRejectedState(scheduler, state);
    }
}

TEST(ReduceLROnPlateauStateTest, RejectsInvalidMinimumLearningRate) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    for (double min_lr : {-0.1, kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["min_lr"] = min_lr;

        expectRejectedState(scheduler, state);
    }
}

TEST(ReduceLROnPlateauStateTest, RejectsNonFiniteBestMetric) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    for (double best : {kInf, -kInf, kNaN}) {
        auto state = scheduler.stateDict();
        state.scalars["best"] = best;

        expectRejectedState(scheduler, state);
    }
}

TEST(ReduceLROnPlateauStateTest, RejectsInconsistentBestMetric) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    auto state = scheduler.stateDict();
    state.scalars["best"] = 1.0;

    expectRejectedState(scheduler, state);

    state = scheduler.stateDict();
    state.integers["last_epoch"] = 1;

    expectRejectedState(scheduler, state);
}

TEST(ReduceLROnPlateauStateTest, RejectsInconsistentBadEpochCounter) {
    SGD optimizer({}, 0.01);

    ReduceLROnPlateau scheduler(optimizer, PlateauMode::Min, 0.5, 2);

    auto state = scheduler.stateDict();
    state.integers["bad_epochs"] = 1;

    expectRejectedState(scheduler, state);

    scheduler.step(1.0);

    state = scheduler.stateDict();
    state.integers["bad_epochs"] = 1;

    expectRejectedState(scheduler, state);

    state = scheduler.stateDict();
    state.integers["last_epoch"] = 10;
    state.integers["bad_epochs"] = 3;

    expectRejectedState(scheduler, state);
}

TEST(ReduceLROnPlateauStateTest, SupportsLargeEpochCounters) {
    constexpr std::uint64_t epoch = std::uint64_t{1} << 40;

    if (epoch >= std::numeric_limits<std::size_t>::max()) {
        GTEST_SKIP() << "Requires a sufficiently wide size_t";
    }

    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    auto state = scheduler.stateDict();
    state.integers["last_epoch"] = epoch;

    scheduler.loadStateDict(state);
    scheduler.step(0.5);

    EXPECT_EQ(scheduler.stateDict().integers.at("last_epoch"), epoch + 1);
}

TEST(ReduceLROnPlateauStateTest, RejectsEpochCounterOverflow) {
    SGD optimizer({}, 0.01);
    ReduceLROnPlateau scheduler(optimizer);

    scheduler.step(1.0);

    auto state = scheduler.stateDict();

    state.integers["last_epoch"] = std::numeric_limits<std::size_t>::max();

    scheduler.loadStateDict(state);

    const double lr = optimizer.learningRate();

    EXPECT_THROW(scheduler.step(0.5), std::overflow_error);

    expectStateEqual(scheduler.stateDict(), state);
    EXPECT_DOUBLE_EQ(optimizer.learningRate(), lr);
}
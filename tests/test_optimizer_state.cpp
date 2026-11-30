
#include "neuro/Tensor.hpp"
#include "neuro/optim/Adam.hpp"
#include "neuro/optim/AdamW.hpp"
#include "neuro/optim/OptimizerState.hpp"
#include "neuro/optim/SGD.hpp"

#include <arrayfire.h>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace neuro;

namespace {

constexpr double kTolerance = 1e-6;

template <typename O> O makeOptimizer(std::vector<Tensor> parameters) {
    if constexpr (std::is_same_v<O, SGD>) {
        return O(parameters, 0.05, 0.02);
    } else {
        return O(parameters, 0.05, 0.8, 0.95, 1e-7, 0.02);
    }
}

template <typename O> const char* optimizerName() {
    if constexpr (std::is_same_v<O, SGD>) {
        return "SGD";
    } else if constexpr (std::is_same_v<O, Adam>) {
        return "Adam";
    } else {
        return "AdamW";
    }
}

void expectTensorEqual(const Tensor& actual, const Tensor& expected) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.data().type(), expected.data().type());

    const double error = af::max<double>(af::abs(actual.data() - expected.data()));

    EXPECT_NEAR(error, 0.0, kTolerance);
}

void expectStateEqual(const OptimizerState& actual, const OptimizerState& expected) {
    EXPECT_EQ(actual.type, expected.type);
    EXPECT_EQ(actual.scalars, expected.scalars);
    EXPECT_EQ(actual.integers, expected.integers);

    ASSERT_EQ(actual.parameters.size(), expected.parameters.size());

    for (std::size_t i = 0; i < actual.parameters.size(); ++i) {
        EXPECT_EQ(actual.parameters[i].shape, expected.parameters[i].shape);
        EXPECT_EQ(actual.parameters[i].type, expected.parameters[i].type);
    }

    ASSERT_EQ(actual.tensors.size(), expected.tensors.size());

    for (const auto& [key, tensor] : expected.tensors) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(actual.tensors.contains(key));
        expectTensorEqual(actual.tensors.at(key), tensor);
    }
}

void trainStep(Optimizer& optimizer, Tensor& w, Tensor& b, double coefficient) {
    optimizer.zeroGrad();

    Tensor loss = (w * w).sum() * coefficient + (b * b).sum();

    loss.backward();
    optimizer.step();
}

void expectRejectedState(Optimizer& optimizer, const OptimizerState& invalid) {
    const auto before = optimizer.stateDict();

    EXPECT_THROW(optimizer.loadStateDict(invalid), std::invalid_argument);

    expectStateEqual(optimizer.stateDict(), before);
}

template <typename O> class OptimizerStateTest : public ::testing::Test {};

using OptimizerTypes = ::testing::Types<SGD, Adam, AdamW>;

TYPED_TEST_SUITE(OptimizerStateTest, OptimizerTypes);

template <typename O> class AdaptiveOptimizerStateTest : public ::testing::Test {};

using AdaptiveTypes = ::testing::Types<Adam, AdamW>;

TYPED_TEST_SUITE(AdaptiveOptimizerStateTest, AdaptiveTypes);

} // namespace

// ==================== Common optimizer state ====================

TYPED_TEST(OptimizerStateTest, CapturesTypeAndParameterMetadata) {
    Tensor w({1.0f, 2.0f, 3.0f}, true);
    Tensor b({2.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});
    const auto state = optimizer.stateDict();

    EXPECT_EQ(state.type, optimizerName<TypeParam>());
    EXPECT_DOUBLE_EQ(state.scalars.at("lr"), 0.05);
    EXPECT_DOUBLE_EQ(state.scalars.at("weight_decay"), 0.02);

    ASSERT_EQ(state.parameters.size(), 2);

    EXPECT_EQ(state.parameters[0].shape, w.shape());
    EXPECT_EQ(state.parameters[0].type, w.data().type());

    EXPECT_EQ(state.parameters[1].shape, b.shape());
    EXPECT_EQ(state.parameters[1].type, b.data().type());
}

TYPED_TEST(OptimizerStateTest, RestoresHyperparameters) {
    Tensor w({1.0f}, true);

    auto source = makeOptimizer<TypeParam>({w});
    TypeParam destination({w}, 0.9);

    const auto state = source.stateDict();

    destination.loadStateDict(state);

    expectStateEqual(destination.stateDict(), state);
    EXPECT_DOUBLE_EQ(destination.learningRate(), 0.05);
}

TYPED_TEST(OptimizerStateTest, RejectsIncompatibleOptimizerType) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    auto state = optimizer.stateDict();

    if constexpr (std::is_same_v<TypeParam, Adam>) {
        state.type = "AdamW";
    } else {
        state.type = "Adam";
    }

    expectRejectedState(optimizer, state);
}

TYPED_TEST(OptimizerStateTest, RejectsIncompatibleParameterMetadata) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});

    {
        auto state = optimizer.stateDict();
        state.parameters.pop_back();

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.parameters[0].shape = af::dim4(5);

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.parameters[0].type = f64;

        expectRejectedState(optimizer, state);
    }
}

TYPED_TEST(OptimizerStateTest, RejectsMissingAndUnexpectedKeys) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    {
        auto state = optimizer.stateDict();
        state.scalars.erase("lr");

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.scalars["unexpected"] = 1.0;

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.integers["unexpected"] = 1;

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.tensors.emplace("unexpected", Tensor({1.0f}));

        expectRejectedState(optimizer, state);
    }
}

TYPED_TEST(OptimizerStateTest, RejectsInvalidHyperparameters) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    const double invalidValues[] = {-0.1, std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN()};

    for (const char* key : {"lr", "weight_decay"}) {
        for (double value : invalidValues) {
            SCOPED_TRACE(key);

            auto state = optimizer.stateDict();
            state.scalars[key] = value;

            expectRejectedState(optimizer, state);
        }
    }
}

TYPED_TEST(OptimizerStateTest, FailedRestorationPreservesTrainedState) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});

    trainStep(optimizer, w, b, 0.5);
    trainStep(optimizer, w, b, 1.5);

    auto invalid = optimizer.stateDict();

    invalid.scalars["lr"] = 0.9;
    invalid.scalars["weight_decay"] = -1.0;

    expectRejectedState(optimizer, invalid);
}

TYPED_TEST(OptimizerStateTest, LoadingDoesNotModifyParametersOrGradients) {
    Tensor w({1.0f, 2.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w});

    (w * w).sum().backward();

    const Tensor beforeData(w.data().copy());
    const Tensor beforeGrad(w.grad().copy());

    auto state = optimizer.stateDict();
    state.scalars["lr"] = 0.2;

    optimizer.loadStateDict(state);

    expectTensorEqual(w, beforeData);
    expectTensorEqual(Tensor(w.grad()), beforeGrad);
}

TYPED_TEST(OptimizerStateTest, ResumedTrainingMatchesUninterruptedTraining) {
    Tensor w({1.0f, -2.0f, 3.0f}, true);
    Tensor b({0.5f}, true);

    auto original = makeOptimizer<TypeParam>({w, b});

    for (int i = 0; i < 5; ++i) {
        trainStep(original, w, b, 0.5 + 0.2 * i);
    }

    const auto checkpoint = original.stateDict();

    // Restore model parameters into independent tensors.
    Tensor restoredW(w.data().copy(), true);
    Tensor restoredB(b.data().copy(), true);

    // Deliberately use different initial hyperparameters.
    TypeParam restored({restoredW, restoredB}, 0.9);

    restored.loadStateDict(checkpoint);

    for (int i = 0; i < 5; ++i) {
        const double coefficient = 1.5 - 0.3 * i;

        trainStep(original, w, b, coefficient);
        trainStep(restored, restoredW, restoredB, coefficient);

        expectTensorEqual(restoredW, w);
        expectTensorEqual(restoredB, b);
    }

    expectStateEqual(restored.stateDict(), original.stateDict());
}

// ==================== SGD-specific state ====================

TEST(SGDStateTest, ContainsOnlyExpectedState) {
    Tensor w({1.0f}, true);
    SGD optimizer({w}, 0.1, 0.02);

    const auto state = optimizer.stateDict();

    EXPECT_EQ(state.scalars.size(), 2);
    EXPECT_TRUE(state.integers.empty());
    EXPECT_TRUE(state.tensors.empty());
}

// ==================== Adam and AdamW state ====================

TYPED_TEST(AdaptiveOptimizerStateTest, InitialStateContainsZeroMoments) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});

    const auto state = optimizer.stateDict();

    EXPECT_EQ(state.scalars.size(), 5);
    EXPECT_DOUBLE_EQ(state.scalars.at("beta1"), 0.8);
    EXPECT_DOUBLE_EQ(state.scalars.at("beta2"), 0.95);
    EXPECT_DOUBLE_EQ(state.scalars.at("eps"), 1e-7);

    ASSERT_EQ(state.integers.size(), 1);
    EXPECT_EQ(state.integers.at("step"), 0u);

    ASSERT_EQ(state.tensors.size(), 4);

    for (const auto& [key, tensor] : state.tensors) {
        SCOPED_TRACE(key);
        EXPECT_FALSE(tensor.requires_grad());
        EXPECT_DOUBLE_EQ(af::max<double>(af::abs(tensor.data())), 0.0);
    }
}

TYPED_TEST(AdaptiveOptimizerStateTest, CapturesCorrectMomentValues) {
    Tensor w({2.0f}, true);

    // Zero weight decay makes the expected moments identical
    // for Adam and AdamW.
    TypeParam optimizer({w}, 0.1, 0.5, 0.5, 1e-8, 0.0);

    (w * 3.0).sum().backward();
    optimizer.step();

    const OptimizerState state = optimizer.stateDict();

    // m = 0.5 * 0 + 0.5 * 3 = 1.5
    // v = 0.5 * 0 + 0.5 * 9 = 4.5
    EXPECT_NEAR(state.tensors.at("m.0").data().scalar<float>(), 1.5, kTolerance);

    EXPECT_NEAR(state.tensors.at("v.0").data().scalar<float>(), 4.5, kTolerance);

    EXPECT_EQ(state.integers.at("step"), 1u);
}

TYPED_TEST(AdaptiveOptimizerStateTest, SnapshotIsIndependentOfTraining) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});

    trainStep(optimizer, w, b, 0.5);

    const auto snapshot = optimizer.stateDict();
    const auto expected = optimizer.stateDict();

    trainStep(optimizer, w, b, 2.0);
    optimizer.setLearningRate(0.9);

    expectStateEqual(snapshot, expected);

    EXPECT_EQ(snapshot.integers.at("step"), 1u);
    EXPECT_EQ(optimizer.stateDict().integers.at("step"), 2u);
}

TYPED_TEST(AdaptiveOptimizerStateTest, SnapshotMutationDoesNotAffectOptimizer) {
    Tensor w({1.0f, 2.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w});

    const auto expected = optimizer.stateDict();
    auto snapshot = optimizer.stateDict();

    snapshot.tensors.at("m.0").copyFrom(Tensor({10.0f, 20.0f}));

    expectStateEqual(optimizer.stateDict(), expected);
}

TYPED_TEST(AdaptiveOptimizerStateTest, RestoredMomentsAreIndependentOfCheckpoint) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto source = makeOptimizer<TypeParam>({w, b});
    trainStep(source, w, b, 0.5);

    auto checkpoint = source.stateDict();

    Tensor restoredW(w.data().copy(), true);
    Tensor restoredB(b.data().copy(), true);

    TypeParam restored({restoredW, restoredB}, 0.9);
    restored.loadStateDict(checkpoint);

    const auto expected = restored.stateDict();

    checkpoint.tensors.at("m.0").copyFrom(Tensor({100.0f, 200.0f}));

    checkpoint.tensors.at("v.0").copyFrom(Tensor({300.0f, 400.0f}));

    expectStateEqual(restored.stateDict(), expected);
}

TYPED_TEST(AdaptiveOptimizerStateTest, RejectsInvalidAdaptiveHyperparameters) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    for (const char* key : {"beta1", "beta2"}) {
        for (double value : {-0.1, 1.0, nan, inf}) {
            SCOPED_TRACE(key);

            auto state = optimizer.stateDict();
            state.scalars[key] = value;

            expectRejectedState(optimizer, state);
        }
    }

    for (double value : {-1.0, 0.0, nan, inf}) {
        auto state = optimizer.stateDict();
        state.scalars["eps"] = value;

        expectRejectedState(optimizer, state);
    }
}

TYPED_TEST(AdaptiveOptimizerStateTest, RejectsMissingMomentAndStepKeys) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    {
        auto state = optimizer.stateDict();
        state.integers.erase("step");

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.tensors.erase("m.0");

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();
        state.tensors.erase("v.0");
        state.tensors.emplace("wrong_key", Tensor({0.0f}));

        expectRejectedState(optimizer, state);
    }
}

TYPED_TEST(AdaptiveOptimizerStateTest, RejectsInvalidMomentShapeAndDtype) {
    Tensor w({1.0f, 2.0f}, true);
    Tensor b({3.0f}, true);

    auto optimizer = makeOptimizer<TypeParam>({w, b});

    trainStep(optimizer, w, b, 0.5);

    {
        auto state = optimizer.stateDict();
        state.scalars["lr"] = 0.9;

        // Invalid last moment: earlier moments may already
        // have been copied into temporary storage.
        state.tensors.at("v.1") = Tensor({1.0f, 2.0f});

        expectRejectedState(optimizer, state);
    }

    {
        auto state = optimizer.stateDict();

        state.tensors.at("m.0") = Tensor(af::constant(0.0, w.shape(), f64));

        expectRejectedState(optimizer, state);
    }
}

TYPED_TEST(AdaptiveOptimizerStateTest, RestoresStepCounterWithoutNarrowing) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    constexpr std::uint64_t step = std::uint64_t{1} << 40;

    if constexpr (std::numeric_limits<std::size_t>::max() < step) {
        GTEST_SKIP() << "Requires a sufficiently wide size_t";
    }

    auto state = optimizer.stateDict();
    state.integers["step"] = step;

    optimizer.loadStateDict(state);

    EXPECT_EQ(optimizer.stateDict().integers.at("step"), step);

    (w * 2.0).sum().backward();
    optimizer.step();

    EXPECT_EQ(optimizer.stateDict().integers.at("step"), step + 1);
}

TYPED_TEST(AdaptiveOptimizerStateTest, RejectsStepCounterOverflow) {
    Tensor w({1.0f}, true);
    auto optimizer = makeOptimizer<TypeParam>({w});

    auto state = optimizer.stateDict();
    state.integers["step"] = std::numeric_limits<std::size_t>::max();

    optimizer.loadStateDict(state);

    const Tensor before(w.data().copy());

    EXPECT_THROW(optimizer.step(), std::overflow_error);

    expectTensorEqual(w, before);
    expectStateEqual(optimizer.stateDict(), state);
}

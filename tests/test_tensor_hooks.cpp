#include "TestUtils.hpp"
#include "neuro/HookHandle.hpp"
#include "neuro/Tensor.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace neuro;
using neuro::testing::expectArrayNear;

// ==================== Gradient Correctness ====================

TEST(TensorHookTest, IntermediateGradient) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    auto z = y * 4.0;

    int calls = 0;

    auto handle = y.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 4.0f);
    });

    z.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 12.0f);
}

TEST(TensorHookTest, LeafGradient) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 3.0f);
    });

    y.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);
}

TEST(TensorHookTest, OutputGradient) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    auto handle = y.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 1.0f);
    });

    y.backward();

    EXPECT_EQ(calls, 1);
}

TEST(TensorHookTest, NonScalarGradient) {
    Tensor x({1.0f, 2.0f, 3.0f}, true);

    auto y = x * x;
    auto loss = y.sum();

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor& gradient) {
        ++calls;

        expectArrayNear(gradient.data(), x.shape(), {2.0f, 4.0f, 6.0f});
    });

    loss.backward();

    EXPECT_EQ(calls, 1);
}

TEST(TensorHookTest, BranchedGraphReceivesCombinedGradient) {
    Tensor x({2.0f}, true);

    auto a = x * 2.0;
    auto b = a * 3.0;
    auto c = a * 4.0;
    auto loss = b + c;

    int calls = 0;

    auto handle = a.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 7.0f);
    });

    loss.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 14.0f);
}

TEST(TensorHookTest, GradientIsDetached) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FALSE(gradient.requires_grad());
    });

    y.backward();

    EXPECT_EQ(calls, 1);
}

// ==================== Gradient Accumulation ====================

TEST(TensorHookTest, LeafHookReceivesCurrentPassGradient) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    std::vector<float> received;

    auto handle = x.registerHook(
        [&](const Tensor& gradient) { received.push_back(gradient.data().scalar<float>()); });

    y.backward();
    y.backward();
    y.backward();

    EXPECT_EQ(received, (std::vector<float>{3.0f, 3.0f, 3.0f}));
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 9.0f);
}

TEST(TensorHookTest, IntermediateHookReceivesFreshGradient) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    auto z = y * 4.0;

    std::vector<float> received;

    auto handle = y.registerHook(
        [&](const Tensor& gradient) { received.push_back(gradient.data().scalar<float>()); });

    z.backward();
    z.backward();
    z.backward();

    EXPECT_EQ(received, (std::vector<float>{4.0f, 4.0f, 4.0f}));
    EXPECT_FLOAT_EQ(y.grad().scalar<float>(), 4.0f);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 36.0f);
}

TEST(TensorHookTest, ScalarLeafBackward) {
    Tensor x({2.0f}, true);

    std::vector<float> received;

    auto handle = x.registerHook(
        [&](const Tensor& gradient) { received.push_back(gradient.data().scalar<float>()); });

    x.backward();
    x.backward();

    EXPECT_EQ(received, (std::vector<float>{1.0f, 1.0f}));
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 2.0f);
}

TEST(TensorHookTest, ExistingGradientBeforeRegistration) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    y.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 4.0f);
    });

    auto z = x * 4.0;
    z.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 7.0f);
}

TEST(TensorHookTest, ZeroGradBetweenPasses) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    std::vector<float> received;

    auto handle = x.registerHook(
        [&](const Tensor& gradient) { received.push_back(gradient.data().scalar<float>()); });

    y.backward();
    x.zeroGrad();
    y.backward();

    EXPECT_EQ(received, (std::vector<float>{3.0f, 3.0f}));
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);
}

TEST(TensorHookTest, SmallGradientAgainstLargeAccumulatedGradient) {
    Tensor x({2.0f}, true);

    auto large = x * 1e20;
    large.backward();

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 1.0f);
    });

    auto small = x * 1.0;
    small.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 1e20f);
}

// ==================== Hook Lifecycle ====================

TEST(TensorHookTest, RegistrationOrder) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    std::vector<int> order;

    auto first = x.registerHook([&](const Tensor&) { order.push_back(1); });

    auto second = x.registerHook([&](const Tensor&) { order.push_back(2); });

    auto third = x.registerHook([&](const Tensor&) { order.push_back(3); });

    y.backward();

    EXPECT_EQ(order, (std::vector<int>{1, 2, 3}));
}

TEST(TensorHookTest, RemoveHook) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    auto handle = x.registerHook([&](const Tensor&) { ++calls; });

    y.backward();
    EXPECT_EQ(calls, 1);

    handle.remove();

    y.backward();
    EXPECT_EQ(calls, 1);

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 6.0f);
}

TEST(TensorHookTest, RemoveOnlySelectedHook) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int first_calls = 0;
    int second_calls = 0;

    auto first = x.registerHook([&](const Tensor&) { ++first_calls; });

    auto second = x.registerHook([&](const Tensor&) { ++second_calls; });

    first.remove();

    y.backward();

    EXPECT_EQ(first_calls, 0);
    EXPECT_EQ(second_calls, 1);
}

TEST(TensorHookTest, RepeatedRemovalAndRegistration) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    auto first = x.registerHook([&](const Tensor&) { ++calls; });

    first.remove();

    auto second = x.registerHook([&](const Tensor&) { ++calls; });

    first.remove();

    y.backward();

    EXPECT_EQ(calls, 1);
}

TEST(TensorHookTest, HandleDestructionDoesNotRemoveHook) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    int calls = 0;

    {
        auto handle = x.registerHook([&](const Tensor&) { ++calls; });
    }

    y.backward();

    EXPECT_EQ(calls, 1);
}

TEST(TensorHookTest, RemoveAfterTensorDestruction) {
    auto handle = []() {
        Tensor x({2.0f}, true);
        return x.registerHook([](const Tensor&) {});
    }();

    EXPECT_NO_THROW(handle.remove());
    EXPECT_NO_THROW(handle.remove());
}

// ==================== Shared Tensor Semantics ====================

TEST(TensorHookTest, TensorCopiesShareHooks) {
    Tensor x({2.0f}, true);
    Tensor copy = x;

    int calls = 0;

    auto handle = copy.registerHook([&](const Tensor& gradient) {
        ++calls;
        EXPECT_FLOAT_EQ(gradient.data().scalar<float>(), 3.0f);
    });

    auto y = x * 3.0;
    y.backward();

    EXPECT_EQ(calls, 1);

    handle.remove();

    y.backward();

    EXPECT_EQ(calls, 1);
    EXPECT_FLOAT_EQ(copy.grad().scalar<float>(), 6.0f);
}

// ==================== Validation ====================

TEST(TensorHookTest, RejectsEmptyCallback) {
    Tensor x({2.0f}, true);

    EXPECT_THROW(x.registerHook(GradientHook{}), std::invalid_argument);
}

TEST(TensorHookTest, RejectsTensorWithoutGradients) {
    Tensor x({2.0f}, false);

    EXPECT_THROW(x.registerHook([](const Tensor&) {}), std::invalid_argument);
}

// ==================== Exception Safety ====================

TEST(TensorHookTest, HookExceptionPreservesPreviousLeafGradient) {
    Tensor x({2.0f}, true);
    auto y = x * 3.0;

    y.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);

    auto handle = x.registerHook([](const Tensor&) { throw std::runtime_error("Hook failed"); });

    EXPECT_THROW(y.backward(), std::runtime_error);

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);

    handle.remove();

    EXPECT_NO_THROW(y.backward());
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 6.0f);
}
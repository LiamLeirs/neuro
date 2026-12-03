#include "TestUtils.hpp"
#include "neuro/GradMode.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/interpret/ActivationCapture.hpp"
#include "neuro/nn/Module.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>

using namespace neuro;
using namespace neuro::nn;
using namespace neuro::interpret;
using neuro::testing::expectArrayNear;

namespace {

class ScaleModule : public Module {
public:
    explicit ScaleModule(double scale = 2.0) : scale_(scale) {}

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input * scale_;
    }

private:
    double scale_;
};

} // namespace

// ==================== Initial State ====================

TEST(ActivationCaptureTest, InitiallyEmpty) {
    ScaleModule module;
    ActivationCapture capture(module);

    EXPECT_FALSE(capture.hasActivations());
    EXPECT_FALSE(capture.hasGradients());
}

TEST(ActivationCaptureTest, MissingValuesThrow) {
    ScaleModule module;
    ActivationCapture capture(module);

    EXPECT_THROW(capture.activations(), std::logic_error);
    EXPECT_THROW(capture.gradients(), std::logic_error);
}

// ==================== Forward Capture ====================

TEST(ActivationCaptureTest, CapturesForwardActivations) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({1.0f, 2.0f, 3.0f}, true);
    auto output = module(x);

    ASSERT_TRUE(capture.hasActivations());
    EXPECT_FALSE(capture.hasGradients());

    expectArrayNear(capture.activations().data(), x.shape(), {3.0f, 6.0f, 9.0f});
}

TEST(ActivationCaptureTest, ActivationsAreDetached) {
    ScaleModule module;
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    auto output = module(x);

    ASSERT_TRUE(capture.hasActivations());
    EXPECT_TRUE(output.requires_grad());
    EXPECT_FALSE(capture.activations().requires_grad());
}

TEST(ActivationCaptureTest, ActivationsAreIndependentOfOutput) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    auto output = module(x);

    output.copyFrom(Tensor({100.0f}));

    EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 6.0f);
}

TEST(ActivationCaptureTest, CapturesNonGradientOutput) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, false);
    auto output = module(x);

    ASSERT_TRUE(capture.hasActivations());
    EXPECT_FALSE(capture.hasGradients());

    EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 6.0f);
}

TEST(ActivationCaptureTest, DirectForwardTriggersCapture) {
    ScaleModule module;
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    auto output = module.forward(x);

    EXPECT_TRUE(capture.hasActivations());
    EXPECT_FALSE(capture.hasGradients());
}

// ==================== Backward Capture ====================

TEST(ActivationCaptureTest, CapturesOutputGradient) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);

    auto output = module(x);
    auto loss = output * 4.0;

    loss.backward();

    ASSERT_TRUE(capture.hasGradients());

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 4.0f);

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 12.0f);
}

TEST(ActivationCaptureTest, CapturesNonScalarGradient) {
    ScaleModule module(2.0);
    ActivationCapture capture(module);

    Tensor x({1.0f, 2.0f, 3.0f}, true);

    auto output = module(x);
    auto loss = (output * output).sum();

    loss.backward();

    ASSERT_TRUE(capture.hasGradients());

    expectArrayNear(capture.gradients().data(), output.shape(), {4.0f, 8.0f, 12.0f});
}

TEST(ActivationCaptureTest, GradientsAreDetached) {
    ScaleModule module;
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    auto output = module(x);

    output.backward();

    ASSERT_TRUE(capture.hasGradients());
    EXPECT_FALSE(capture.gradients().requires_grad());
}

TEST(ActivationCaptureTest, CapturesCombinedGradient) {
    ScaleModule module(2.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);

    auto output = module(x);
    auto a = output * 3.0;
    auto b = output * 4.0;
    auto loss = a + b;

    loss.backward();

    ASSERT_TRUE(capture.hasGradients());

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 7.0f);

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 14.0f);
}

// ==================== Repeated Passes ====================

TEST(ActivationCaptureTest, NewForwardReplacesActivations) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    Tensor y({5.0f}, true);

    auto first = module(x);

    EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 6.0f);

    auto second = module(y);

    EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 15.0f);
}

TEST(ActivationCaptureTest, NewForwardInvalidatesGradients) {
    ScaleModule module;
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);

    auto first = module(x);
    first.backward();

    ASSERT_TRUE(capture.hasGradients());

    auto second = module(x);

    EXPECT_TRUE(capture.hasActivations());
    EXPECT_FALSE(capture.hasGradients());
    EXPECT_THROW(capture.gradients(), std::logic_error);

    second.backward();

    EXPECT_TRUE(capture.hasGradients());
}

TEST(ActivationCaptureTest, OldGraphCannotOverwriteCapture) {
    ScaleModule module(2.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);
    Tensor y({5.0f}, true);

    auto first = module(x);
    auto first_loss = first * 3.0;

    auto second = module(y);
    auto second_loss = second * 7.0;

    // The old graph should no longer have a capture hook.
    first_loss.backward();

    EXPECT_FALSE(capture.hasGradients());

    second_loss.backward();

    ASSERT_TRUE(capture.hasGradients());

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 7.0f);

    // Even after the latest capture, the old graph
    // must not overwrite it.
    first_loss.backward();

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 7.0f);

    EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 10.0f);
}

TEST(ActivationCaptureTest, RepeatedBackwardUpdatesGradients) {
    ScaleModule module(2.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);

    auto output = module(x);

    auto first_loss = output * 3.0;
    auto second_loss = output * 7.0;

    first_loss.backward();

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 3.0f);

    second_loss.backward();

    EXPECT_FLOAT_EQ(capture.gradients().data().scalar<float>(), 7.0f);

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 20.0f);
}

// ==================== Lifecycle ====================

TEST(ActivationCaptureTest, DestructionRemovesHooks) {
    ScaleModule module(2.0);

    Tensor x({2.0f}, true);
    Tensor first;
    Tensor second;

    {
        ActivationCapture capture(module);

        first = module(x);
        second = module(x);

        ASSERT_TRUE(capture.hasActivations());
    }

    // Neither graph should retain a callback referring
    // to the destroyed capture object.
    EXPECT_NO_THROW(first.backward());
    EXPECT_NO_THROW(second.backward());

    // The module's forward hook must also be removed.
    EXPECT_NO_THROW({
        auto output = module(x);
        output.backward();
    });

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 6.0f);
}

TEST(ActivationCaptureTest, MultipleCapturesAreIndependent) {
    ScaleModule first_module(2.0);
    ScaleModule second_module(3.0);

    ActivationCapture first_capture(first_module);
    ActivationCapture second_capture(second_module);

    Tensor x({2.0f}, true);

    auto first = first_module(x);
    auto second = second_module(first);
    auto loss = second * 4.0;

    loss.backward();

    ASSERT_TRUE(first_capture.hasActivations());
    ASSERT_TRUE(first_capture.hasGradients());
    ASSERT_TRUE(second_capture.hasActivations());
    ASSERT_TRUE(second_capture.hasGradients());

    EXPECT_FLOAT_EQ(first_capture.activations().data().scalar<float>(), 4.0f);

    EXPECT_FLOAT_EQ(second_capture.activations().data().scalar<float>(), 12.0f);

    EXPECT_FLOAT_EQ(first_capture.gradients().data().scalar<float>(), 12.0f);

    EXPECT_FLOAT_EQ(second_capture.gradients().data().scalar<float>(), 4.0f);
}

TEST(ActivationCaptureTest, NonCopyableAndNonMovable) {
    static_assert(!std::is_copy_constructible_v<ActivationCapture>);

    static_assert(!std::is_copy_assignable_v<ActivationCapture>);

    static_assert(!std::is_move_constructible_v<ActivationCapture>);

    static_assert(!std::is_move_assignable_v<ActivationCapture>);
}

TEST(ActivationCaptureTest, NoGradGuardCapturesOnlyActivations) {
    ScaleModule module(3.0);
    ActivationCapture capture(module);

    Tensor x({2.0f}, true);

    auto first = module(x);
    first.backward();

    ASSERT_TRUE(capture.hasGradients());

    {
        NoGradGuard guard;

        auto output = module(x);

        EXPECT_FALSE(output.requires_grad());
        ASSERT_TRUE(capture.hasActivations());
        EXPECT_FALSE(capture.hasGradients());

        EXPECT_FLOAT_EQ(capture.activations().data().scalar<float>(), 6.0f);
    }

    // The previous graph must no longer update the capture.
    first.backward();

    EXPECT_FALSE(capture.hasGradients());
}
#include "TestUtils.hpp"
#include "neuro/Tensor.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

using namespace neuro;
using neuro::testing::expectArrayNear;

TEST(SetGradTest, SetsGradient) {
    Tensor x({1.0f, 2.0f, 3.0f}, true);

    const float values[] = {4.0f, 5.0f, 6.0f};

    af::array gradient(x.shape(), values);

    x.setGrad(gradient);

    expectArrayNear(x.grad(), x.shape(), {4.0f, 5.0f, 6.0f});
}

TEST(SetGradTest, ReplacesInsteadOfAccumulating) {
    Tensor x({2.0f}, true);

    x.setGrad(af::constant(5.0f, x.shape(), f32));
    x.setGrad(af::constant(3.0f, x.shape(), f32));

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);
}

TEST(SetGradTest, SubsequentBackwardAccumulatesNormally) {
    Tensor x({2.0f}, true);

    x.setGrad(af::constant(5.0f, x.shape(), f32));

    auto output = x * 3.0;
    output.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 8.0f);
}

TEST(SetGradTest, RejectsMismatchedShape) {
    Tensor x({1.0f, 2.0f}, true);

    EXPECT_THROW(x.setGrad(af::constant(1.0f, 3, f32)), std::invalid_argument);
}

TEST(SetGradTest, RejectsMismatchedDtype) {
    Tensor x({1.0f, 2.0f}, true);

    EXPECT_THROW(x.setGrad(af::constant(1.0, x.shape(), f64)), std::invalid_argument);
}

TEST(SetGradTest, RejectsTensorWithoutGradients) {
    Tensor x({1.0f, 2.0f}, false);

    EXPECT_THROW(x.setGrad(af::constant(1.0f, x.shape(), f32)), std::invalid_argument);
}

TEST(SetGradTest, DoesNotModifyTensorData) {
    Tensor x({1.0f, 2.0f}, true);

    x.setGrad(af::constant(5.0f, x.shape(), f32));

    expectArrayNear(x.data(), x.shape(), {1.0f, 2.0f});
}

TEST(SetGradTest, SavedGradientSurvivesBackward) {
    Tensor x({2.0f}, true);

    af::array saved = af::constant(5.0f, x.shape(), f32);

    x.setGrad(saved);

    auto output = x * 3.0;
    output.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 8.0f);
    EXPECT_FLOAT_EQ(saved.scalar<float>(), 5.0f);
}
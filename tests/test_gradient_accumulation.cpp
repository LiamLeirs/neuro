#include "neuro/Tensor.hpp"

#include <gtest/gtest.h>

using namespace neuro;

TEST(GradientAccumulationTest, RepeatedBackwardOnSameGraph) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    auto z = y * 4.0;

    z.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 12.0f);
    EXPECT_FLOAT_EQ(y.grad().scalar<float>(), 4.0f);
    EXPECT_FLOAT_EQ(z.grad().scalar<float>(), 1.0f);

    z.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 24.0f);
    EXPECT_FLOAT_EQ(y.grad().scalar<float>(), 4.0f);
    EXPECT_FLOAT_EQ(z.grad().scalar<float>(), 1.0f);
}

TEST(GradientAccumulationTest, RepeatedBackwardOnBranchedGraph) {
    Tensor x({2.0f}, true);

    auto a = x * 2.0;
    auto b = a * 3.0;
    auto c = a * 4.0;
    auto loss = b + c;

    loss.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 14.0f);
    EXPECT_FLOAT_EQ(a.grad().scalar<float>(), 7.0f);

    loss.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 28.0f);
    EXPECT_FLOAT_EQ(a.grad().scalar<float>(), 7.0f);
}

TEST(GradientAccumulationTest, RepeatedBackwardOnScalarLeaf) {
    Tensor x({2.0f}, true);

    x.backward();
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 1.0f);

    x.backward();
    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 2.0f);
}

TEST(GradientAccumulationTest, AccumulationAcrossIndependentGraphs) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    y.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 3.0f);

    auto z = x * 4.0;
    z.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 7.0f);
}

TEST(GradientAccumulationTest, ZeroGradBetweenBackwardPasses) {
    Tensor x({2.0f}, true);

    auto y = x * 3.0;
    auto z = y * 4.0;

    z.backward();

    x.zeroGrad();

    z.backward();

    EXPECT_FLOAT_EQ(x.grad().scalar<float>(), 12.0f);
    EXPECT_FLOAT_EQ(y.grad().scalar<float>(), 4.0f);
}
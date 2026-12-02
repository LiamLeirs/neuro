#include "TestUtils.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/viz/FeatureMaps.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace neuro;
using namespace neuro::viz;
using neuro::testing::expectArrayNear;

namespace {

// Creates an NCHW tensor whose values are supplied in
// ArrayFire's column-major order.
Tensor makeActivations(const af::dim4& shape, const std::vector<float>& values,
                       bool requires_grad = false) {
    return Tensor(af::array(shape, values.data()), requires_grad);
}

} // namespace

// ==================== Shape ====================

TEST(FeatureMapsTest, ConvertsChannelsToGrayscaleImages) {
    Tensor activations(af::randu(1, 8, 4, 4, f32));

    auto images = prepareFeatureMaps(activations);

    EXPECT_EQ(images.shape(), af::dim4(8, 1, 4, 4));
}

TEST(FeatureMapsTest, PreservesNonSquareSpatialDimensions) {
    Tensor activations(af::randu(2, 8, 3, 5, f32));

    auto images = prepareFeatureMaps(activations);

    EXPECT_EQ(images.shape(), af::dim4(8, 1, 3, 5));
}

TEST(FeatureMapsTest, SingleChannel) {
    Tensor activations(af::randu(1, 1, 4, 4, f32));

    auto images = prepareFeatureMaps(activations);

    EXPECT_EQ(images.shape(), af::dim4(1, 1, 4, 4));
}

// ==================== Channel Selection ====================

TEST(FeatureMapsTest, LimitsNumberOfChannels) {
    Tensor activations(af::randu(1, 128, 4, 4, f32));

    auto images = prepareFeatureMaps(activations, 0, 16);

    EXPECT_EQ(images.shape(), af::dim4(16, 1, 4, 4));
}

TEST(FeatureMapsTest, MaxChannelsExceedsAvailableChannels) {
    Tensor activations(af::randu(1, 4, 4, 4, f32));

    auto images = prepareFeatureMaps(activations, 0, 64);

    EXPECT_EQ(images.shape(), af::dim4(4, 1, 4, 4));
}

TEST(FeatureMapsTest, DefaultChannelLimit) {
    Tensor activations(af::randu(1, 128, 4, 4, f32));

    auto images = prepareFeatureMaps(activations);

    EXPECT_EQ(images.shape(), af::dim4(64, 1, 4, 4));
}

TEST(FeatureMapsTest, SelectsFirstChannels) {
    // Channel 0: [0, 1, 2]
    // Channel 1: [2, 1, 0]
    // Channel 2: [0, 2, 1]
    auto activations = makeActivations(af::dim4(1, 3, 1, 3),
                                       {0.0f, 2.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 0.0f, 1.0f});

    auto images = prepareFeatureMaps(activations, 0, 2);

    expectArrayNear(images.data(), af::dim4(2, 1, 1, 3), {0.0f, 1.0f, 0.5f, 0.5f, 1.0f, 0.0f});
}

// ==================== Batch Selection ====================

TEST(FeatureMapsTest, SelectsRequestedBatchSample) {
    // Sample 0: [0, 1, 2, 3]
    // Sample 1: [3, 2, 1, 0]
    auto activations =
        makeActivations(af::dim4(2, 1, 2, 2), {0.0f, 3.0f, 1.0f, 2.0f, 2.0f, 1.0f, 3.0f, 0.0f});

    auto images = prepareFeatureMaps(activations, 1);

    expectArrayNear(images.data(), af::dim4(1, 1, 2, 2), {1.0f, 2.0f / 3.0f, 1.0f / 3.0f, 0.0f});
}

TEST(FeatureMapsTest, SelectsFirstSampleByDefault) {
    auto activations = makeActivations(af::dim4(2, 1, 1, 3), {0.0f, 2.0f, 1.0f, 1.0f, 2.0f, 0.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(1, 1, 1, 3), {0.0f, 0.5f, 1.0f});
}

// ==================== Normalization ====================

TEST(FeatureMapsTest, NormalizesPositiveValues) {
    auto activations = makeActivations(af::dim4(1, 1, 2, 2), {2.0f, 4.0f, 6.0f, 8.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(FeatureMapsTest, NormalizesNegativeValues) {
    auto activations = makeActivations(af::dim4(1, 1, 2, 2), {-8.0f, -6.0f, -4.0f, -2.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(FeatureMapsTest, NormalizesMixedSignValues) {
    auto activations = makeActivations(af::dim4(1, 1, 1, 3), {-10.0f, 0.0f, 10.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(1, 1, 1, 3), {0.0f, 0.5f, 1.0f});
}

TEST(FeatureMapsTest, NormalizesChannelsIndependently) {
    // Channel 0: [0, 1, 2]
    // Channel 1: [100, 200, 300]
    auto activations =
        makeActivations(af::dim4(1, 2, 1, 3), {0.0f, 100.0f, 1.0f, 200.0f, 2.0f, 300.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(2, 1, 1, 3), {0.0f, 0.0f, 0.5f, 0.5f, 1.0f, 1.0f});
}

TEST(FeatureMapsTest, ConstantFeatureMapsBecomeZero) {
    Tensor activations(af::constant(5.0f, 1, 3, 2, 2, f32));

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(3, 1, 2, 2), std::vector<float>(12, 0.0f));
}

TEST(FeatureMapsTest, ConstantAndNonConstantChannels) {
    // Channel 0: [5, 5, 5]
    // Channel 1: [-2, 0, 2]
    auto activations = makeActivations(af::dim4(1, 2, 1, 3), {5.0f, -2.0f, 5.0f, 0.0f, 5.0f, 2.0f});

    auto images = prepareFeatureMaps(activations);

    expectArrayNear(images.data(), af::dim4(2, 1, 1, 3), {0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 1.0f});
}

// ==================== Autograd and Data ====================

TEST(FeatureMapsTest, OutputIsDetached) {
    Tensor activations(af::randu(1, 4, 4, 4, f32), true);

    auto images = prepareFeatureMaps(activations);

    EXPECT_TRUE(activations.requires_grad());
    EXPECT_FALSE(images.requires_grad());
}

TEST(FeatureMapsTest, DoesNotModifyInput) {
    Tensor activations(af::randu(2, 4, 4, 4, f32), true);

    af::array original = activations.data().copy();

    auto images = prepareFeatureMaps(activations, 1, 2);

    expectArrayNear(activations.data(), original);
}

TEST(FeatureMapsTest, ConvertsIntegerInputToFloat) {
    Tensor activations(af::constant(5, 1, 2, 2, 2, s32));

    auto images = prepareFeatureMaps(activations);

    EXPECT_EQ(images.data().type(), f32);

    expectArrayNear(images.data(), af::dim4(2, 1, 2, 2), std::vector<float>(8, 0.0f));
}

// ==================== Validation ====================

TEST(FeatureMapsTest, RejectsEmptyActivations) {
    Tensor activations;

    EXPECT_THROW(prepareFeatureMaps(activations), std::invalid_argument);
}

TEST(FeatureMapsTest, RejectsInvalidArguments) {
    Tensor activations(af::randu(2, 4, 4, 4, f32));

    EXPECT_THROW(prepareFeatureMaps(activations, 2), std::out_of_range);

    EXPECT_THROW(prepareFeatureMaps(activations, 0, 0), std::invalid_argument);
}
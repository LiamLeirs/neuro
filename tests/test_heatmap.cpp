#include "TestUtils.hpp"
#include "neuro/viz/Heatmap.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace neuro;
using namespace neuro::viz;
using neuro::testing::expectArrayNear;

// ==================== Resizing ====================

TEST(HeatmapTest, ResizeProducesCorrectShape) {
    Tensor heatmap(af::randu(2, 1, 4, 8));

    auto result = resizeHeatmap(heatmap, 16, 32);

    EXPECT_EQ(result.shape(), af::dim4(2, 1, 16, 32));
}

TEST(HeatmapTest, ResizePreservesConstantValues) {
    Tensor heatmap(af::constant(0.5f, 1, 1, 4, 4));

    auto result = resizeHeatmap(heatmap, 32, 32);

    expectArrayNear(result.data(), af::constant(0.5f, 1, 1, 32, 32));
}

TEST(HeatmapTest, ResizePreservesIdentity) {
    Tensor heatmap(af::randu(2, 1, 4, 8));

    auto result = resizeHeatmap(heatmap, 4, 8);

    expectArrayNear(result.data(), heatmap.data());
}

TEST(HeatmapTest, ResizeKeepsBatchesIndependent) {
    af::array first = af::constant(0.2f, 1, 1, 4, 4);
    af::array second = af::constant(0.8f, 1, 1, 4, 4);

    Tensor heatmap(af::join(0, first, second));

    auto result = resizeHeatmap(heatmap, 8, 8);

    af::array expected =
        af::join(0, af::constant(0.2f, 1, 1, 8, 8), af::constant(0.8f, 1, 1, 8, 8));

    expectArrayNear(result.data(), expected);
}

TEST(HeatmapTest, ResizeSupportsSingletonSpatialDimensions) {
    Tensor heatmap(af::constant(0.7f, 1, 1, 1, 1));

    auto result = resizeHeatmap(heatmap, 8, 16);

    expectArrayNear(result.data(), af::constant(0.7f, 1, 1, 8, 16));
}

TEST(HeatmapTest, ResizeInterpolatesIntermediateValues) {
    const float values[] = {0.0f, 1.0f};

    Tensor heatmap(af::array(af::dim4(1, 1, 2, 1), values));

    auto result = resizeHeatmap(heatmap, 8, 1);

    const af::array pixels = result.data();

    EXPECT_TRUE(af::anyTrue<bool>((pixels > 0.0f) && (pixels < 1.0f)));
}

TEST(HeatmapTest, ResizeRejectsInvalidDimensions) {
    Tensor heatmap(af::randu(1, 1, 4, 4));

    EXPECT_THROW(resizeHeatmap(heatmap, 0, 8), std::invalid_argument);

    EXPECT_THROW(resizeHeatmap(heatmap, 8, -1), std::invalid_argument);
}

// ==================== Colorization ====================

TEST(HeatmapTest, ColorizeProducesRGB) {
    Tensor heatmap(af::randu(2, 1, 8, 16));

    auto result = colorizeHeatmap(heatmap);

    EXPECT_EQ(result.shape(), af::dim4(2, 3, 8, 16));
}

TEST(HeatmapTest, GrayscaleRepeatsChannels) {
    Tensor heatmap(af::randu(2, 1, 4, 4));

    auto result = colorizeHeatmap(heatmap, Colormap::Grayscale);

    expectArrayNear(result.data(), af::tile(heatmap.data(), 1, 3, 1, 1));
}

TEST(HeatmapTest, ColorizationClampsInput) {
    const float values[] = {-1.0f, 2.0f};

    Tensor heatmap(af::array(af::dim4(1, 1, 2, 1), values));

    auto result = colorizeHeatmap(heatmap, Colormap::Grayscale);

    const float expected_values[] = {0.0f, 1.0f};

    af::array expected(af::dim4(1, 1, 2, 1), expected_values);

    expectArrayNear(result.data(), af::tile(expected, 1, 3, 1, 1));
}

TEST(HeatmapTest, JetMidpointHasExpectedColor) {
    Tensor heatmap(af::constant(0.5f, 1, 1, 1, 1));

    auto result = colorizeHeatmap(heatmap, Colormap::Jet);

    expectArrayNear(result.data(), af::dim4(1, 3, 1, 1), {0.5f, 1.0f, 0.5f});
}

TEST(HeatmapTest, ViridisEndpoints) {
    Tensor low(af::constant(0.0f, 1, 1, 1, 1));
    Tensor high(af::constant(1.0f, 1, 1, 1, 1));

    expectArrayNear(colorizeHeatmap(low, Colormap::Viridis).data(), af::dim4(1, 3, 1, 1),
                    {0.267f, 0.005f, 0.329f});

    expectArrayNear(colorizeHeatmap(high, Colormap::Viridis).data(), af::dim4(1, 3, 1, 1),
                    {0.993f, 0.906f, 0.144f});
}

TEST(HeatmapTest, InfernoEndpoints) {
    Tensor low(af::constant(0.0f, 1, 1, 1, 1));
    Tensor high(af::constant(1.0f, 1, 1, 1, 1));

    expectArrayNear(colorizeHeatmap(low, Colormap::Inferno).data(), af::dim4(1, 3, 1, 1),
                    {0.001f, 0.000f, 0.014f});

    expectArrayNear(colorizeHeatmap(high, Colormap::Inferno).data(), af::dim4(1, 3, 1, 1),
                    {0.988f, 0.998f, 0.645f});
}

TEST(HeatmapTest, AllColormapsProduceNormalizedValues) {
    Tensor heatmap(af::randu(2, 1, 16, 16));

    for (auto colormap :
         {Colormap::Jet, Colormap::Viridis, Colormap::Inferno, Colormap::Grayscale}) {

        auto result = colorizeHeatmap(heatmap, colormap);

        EXPECT_GE(af::min<float>(result.data()), 0.0f);
        EXPECT_LE(af::max<float>(result.data()), 1.0f);
    }
}

TEST(HeatmapTest, RejectsInvalidColormap) {
    Tensor heatmap(af::randu(1, 1, 4, 4));

    EXPECT_THROW(colorizeHeatmap(heatmap, static_cast<Colormap>(999)), std::invalid_argument);
}

// ==================== Overlays ====================

TEST(HeatmapTest, OverlayAutomaticallyResizesHeatmap) {
    Tensor image(af::randu(2, 3, 32, 16));
    Tensor heatmap(af::randu(2, 1, 4, 4));

    auto result = overlayHeatmap(image, heatmap);

    EXPECT_EQ(result.shape(), image.shape());
}

TEST(HeatmapTest, ZeroAlphaPreservesImage) {
    Tensor image(af::randu(2, 3, 8, 8));
    Tensor heatmap(af::randu(2, 1, 4, 4));

    auto result = overlayHeatmap(image, heatmap, 0.0f);

    expectArrayNear(result.data(), image.data());
}

TEST(HeatmapTest, FullAlphaReturnsColoredHeatmap) {
    Tensor image(af::randu(1, 3, 8, 8));
    Tensor heatmap(af::randu(1, 1, 4, 4));

    auto result = overlayHeatmap(image, heatmap, 1.0f, Colormap::Viridis);

    auto expected = colorizeHeatmap(resizeHeatmap(heatmap, 8, 8), Colormap::Viridis);

    expectArrayNear(result.data(), expected.data());
}

TEST(HeatmapTest, OverlayBlendsCorrectly) {
    Tensor image(af::constant(0.2f, 1, 3, 4, 4));
    Tensor heatmap(af::constant(0.8f, 1, 1, 4, 4));

    auto result = overlayHeatmap(image, heatmap, 0.25f, Colormap::Grayscale);

    expectArrayNear(result.data(), af::constant(0.35f, 1, 3, 4, 4));
}

TEST(HeatmapTest, OverlayRejectsInvalidAlpha) {
    Tensor image(af::randu(1, 3, 4, 4));
    Tensor heatmap(af::randu(1, 1, 4, 4));

    for (float alpha : {-0.1f, 1.1f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {

        EXPECT_THROW(overlayHeatmap(image, heatmap, alpha), std::invalid_argument);
    }
}

TEST(HeatmapTest, OverlayRejectsMismatchedBatches) {
    Tensor image(af::randu(2, 3, 4, 4));
    Tensor heatmap(af::randu(1, 1, 4, 4));

    EXPECT_THROW(overlayHeatmap(image, heatmap), std::invalid_argument);
}

TEST(HeatmapTest, OverlayRejectsNonRGBImages) {
    Tensor image(af::randu(1, 1, 4, 4));
    Tensor heatmap(af::randu(1, 1, 4, 4));

    EXPECT_THROW(overlayHeatmap(image, heatmap), std::invalid_argument);
}

// ==================== Validation ====================

TEST(HeatmapTest, RejectsEmptyHeatmaps) {
    Tensor empty;
    Tensor image(af::randu(1, 3, 4, 4));

    EXPECT_THROW(resizeHeatmap(empty, 8, 8), std::invalid_argument);

    EXPECT_THROW(colorizeHeatmap(empty), std::invalid_argument);

    EXPECT_THROW(overlayHeatmap(image, empty), std::invalid_argument);
}

TEST(HeatmapTest, RejectsMultichannelHeatmaps) {
    Tensor heatmap(af::randu(1, 3, 4, 4));

    EXPECT_THROW(resizeHeatmap(heatmap, 8, 8), std::invalid_argument);

    EXPECT_THROW(colorizeHeatmap(heatmap), std::invalid_argument);
}

TEST(HeatmapTest, OutputsAreDetached) {
    Tensor image(af::randu(1, 3, 8, 8), true);
    Tensor heatmap(af::randu(1, 1, 4, 4), true);

    EXPECT_FALSE(resizeHeatmap(heatmap, 8, 8).requires_grad());

    EXPECT_FALSE(colorizeHeatmap(heatmap).requires_grad());

    EXPECT_FALSE(overlayHeatmap(image, heatmap).requires_grad());
}

TEST(HeatmapTest, InputsRemainUnchanged) {
    Tensor image(af::randu(1, 3, 8, 8));
    Tensor heatmap(af::randu(1, 1, 4, 4));

    af::array original_image = image.data().copy();
    af::array original_heatmap = heatmap.data().copy();

    overlayHeatmap(image, heatmap);

    expectArrayNear(image.data(), original_image);
    expectArrayNear(heatmap.data(), original_heatmap);
}
#include "TestUtils.hpp"
#include "neuro/GradMode.hpp"
#include "neuro/interpret/GradCAM.hpp"
#include "neuro/interpret/LayerCAM.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <stdexcept>

using namespace neuro;
using namespace neuro::interpret;
using neuro::testing::expectArrayNear;

// ==================== Test Helpers ====================

namespace {

class FeatureLayer : public nn::Module {
protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input * 2.0f;
    }
};

class LayerCAMTestModel : public nn::Module {
public:
    LayerCAMTestModel() {
        features_ = registerModule<FeatureLayer>("features");

        const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, -3.0f, -4.0f};

        weights_ = registerParameter("weights", Tensor(af::array(4, 2, values), true));
    }

    FeatureLayer& features() {
        return *features_;
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        auto features = features_->forward(input);

        return features.reshape(af::dim4(input.shape()[0], 4)).matmul(weights_);
    }

private:
    FeatureLayer* features_;
    Tensor weights_;
};

} // namespace

// ==================== Mathematical Correctness ====================

TEST(LayerCAMTest, UsesSpatiallyVaryingGradients) {
    const float activation_values[] = {1.0f, 1.0f, 1.0f, 1.0f};

    const float gradient_values[] = {0.0f, 1.0f, 2.0f, 4.0f};

    const af::dim4 shape(1, 1, 2, 2);

    Tensor activations(af::array(shape, activation_values));
    Tensor gradients(af::array(shape, gradient_values));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), shape, {0.0f, 0.25f, 0.5f, 1.0f});
}

TEST(LayerCAMTest, DiffersFromGradCAM) {
    Tensor activations(af::constant(1.0f, 1, 1, 2, 2));

    const float values[] = {0.0f, 1.0f, 2.0f, 4.0f};

    Tensor gradients(af::array(af::dim4(1, 1, 2, 2), values));

    auto grad = gradCAM(activations, gradients);
    auto layer = layerCAM(activations, gradients);

    // Grad-CAM averages the gradients, producing
    // a constant map that normalizes to zero.
    expectArrayNear(grad.data(), af::constant(0.0f, 1, 1, 2, 2));

    // Layer-CAM preserves spatial gradient information.
    expectArrayNear(layer.data(), af::dim4(1, 1, 2, 2), {0.0f, 0.25f, 0.5f, 1.0f});
}

TEST(LayerCAMTest, DiscardsNegativeGradients) {
    Tensor activations(af::constant(1.0f, 1, 1, 2, 2));

    const float values[] = {-4.0f, -2.0f, 1.0f, 2.0f};

    Tensor gradients(af::array(af::dim4(1, 1, 2, 2), values));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), af::dim4(1, 1, 2, 2), {0.0f, 0.0f, 0.5f, 1.0f});
}

TEST(LayerCAMTest, SumsWeightedActivationsAcrossChannels) {
    // ArrayFire stores the channel dimension before
    // the spatial dimensions in NCHW layout.
    const float activation_values[] = {1.0f, 2.0f, 2.0f, 3.0f, 3.0f, 4.0f, 4.0f, 5.0f};

    const float gradient_values[] = {1.0f, 0.0f, 0.0f, 1.0f, 2.0f, 1.0f, 1.0f, 2.0f};

    const af::dim4 shape(1, 2, 2, 2);

    Tensor activations(af::array(shape, activation_values));
    Tensor gradients(af::array(shape, gradient_values));

    auto result = layerCAM(activations, gradients);

    // Raw weighted sums: 1, 3, 10, 14.
    // Normalized: 0, 2/13, 9/13, 1.
    expectArrayNear(result.data(), af::dim4(1, 1, 2, 2), {0.0f, 2.0f / 13.0f, 9.0f / 13.0f, 1.0f});
}

TEST(LayerCAMTest, AppliesReluAfterChannelSummation) {
    const float activation_values[] = {-2.0f, 1.0f, -1.0f, 3.0f, 2.0f, 2.0f, 3.0f, 5.0f};

    Tensor activations(af::array(af::dim4(1, 2, 2, 2), activation_values));

    Tensor gradients(af::constant(1.0f, 1, 2, 2, 2));

    auto result = layerCAM(activations, gradients);

    // Channel sums: -1, 2, 4, 8.
    // After ReLU: 0, 2, 4, 8.
    expectArrayNear(result.data(), af::dim4(1, 1, 2, 2), {0.0f, 0.25f, 0.5f, 1.0f});
}

// ==================== Normalization ====================

TEST(LayerCAMTest, ZeroGradientsProduceZeroHeatmap) {
    Tensor activations(af::randu(2, 4, 8, 8));
    Tensor gradients(af::constant(0.0f, 2, 4, 8, 8));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), af::constant(0.0f, 2, 1, 8, 8));
}

TEST(LayerCAMTest, NegativeGradientsProduceZeroHeatmap) {
    Tensor activations(af::randu(1, 3, 4, 4));
    Tensor gradients(af::constant(-1.0f, 1, 3, 4, 4));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), af::constant(0.0f, 1, 1, 4, 4));
}

TEST(LayerCAMTest, ConstantHeatmapNormalizesToZero) {
    Tensor activations(af::constant(2.0f, 1, 3, 4, 4));
    Tensor gradients(af::constant(3.0f, 1, 3, 4, 4));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), af::constant(0.0f, 1, 1, 4, 4));
}

TEST(LayerCAMTest, NormalizesEachBatchIndependently) {
    const float values[] = {0.0f, 10.0f, 1.0f, 20.0f, 2.0f, 30.0f, 4.0f, 50.0f};

    const af::dim4 shape(2, 1, 2, 2);

    Tensor activations(af::array(shape, values));
    Tensor gradients(af::constant(1.0f, shape));

    auto result = layerCAM(activations, gradients);

    expectArrayNear(result.data(), shape, {0.0f, 0.0f, 0.25f, 0.25f, 0.5f, 0.5f, 1.0f, 1.0f});
}

TEST(LayerCAMTest, OutputHasCorrectShape) {
    Tensor activations(af::randu(3, 8, 4, 6));
    Tensor gradients(af::randu(3, 8, 4, 6));

    auto result = layerCAM(activations, gradients);

    EXPECT_EQ(result.shape(), af::dim4(3, 1, 4, 6));
}

TEST(LayerCAMTest, OutputIsNormalized) {
    Tensor activations(af::randu(2, 8, 16, 16));
    Tensor gradients(af::randn(2, 8, 16, 16));

    auto result = layerCAM(activations, gradients);

    EXPECT_GE(af::min<float>(result.data()), 0.0f);
    EXPECT_LE(af::max<float>(result.data()), 1.0f);
}

TEST(LayerCAMTest, OutputIsDetached) {
    Tensor activations(af::randu(1, 4, 4, 4), true);
    Tensor gradients(af::randu(1, 4, 4, 4), true);

    EXPECT_FALSE(layerCAM(activations, gradients).requires_grad());
}

// ==================== Validation ====================

TEST(LayerCAMTest, RejectsEmptyInputs) {
    Tensor empty;
    Tensor valid(af::randu(1, 2, 4, 4));

    EXPECT_THROW(layerCAM(empty, valid), std::invalid_argument);
    EXPECT_THROW(layerCAM(valid, empty), std::invalid_argument);
}

TEST(LayerCAMTest, RejectsMismatchedShapes) {
    Tensor activations(af::randu(1, 2, 4, 4));
    Tensor gradients(af::randu(1, 3, 4, 4));

    EXPECT_THROW(layerCAM(activations, gradients), std::invalid_argument);
}

// ==================== End-to-End Generation ====================

TEST(LayerCAMTest, GeneratesClassSpecificHeatmap) {
    LayerCAMTestModel model;

    Tensor input(af::constant(1.0f, 1, 1, 2, 2));

    LayerCAM cam(model, model.features());

    auto result = cam.generate(input, 0);

    expectArrayNear(result.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(LayerCAMTest, SupportsNamedTargetLayer) {
    LayerCAMTestModel model;

    Tensor input(af::constant(1.0f, 1, 1, 2, 2));

    LayerCAM named(model, "features");
    LayerCAM direct(model, model.features());

    expectArrayNear(named.generate(input, 0).data(), direct.generate(input, 0).data());
}

TEST(LayerCAMTest, DifferentClassesProduceDifferentHeatmaps) {
    LayerCAMTestModel model;

    Tensor input(af::constant(1.0f, 1, 1, 2, 2));

    LayerCAM cam(model, "features");

    auto positive = cam.generate(input, 0);
    auto negative = cam.generate(input, 1);

    EXPECT_NEAR(af::max<float>(positive.data()), 1.0f, 1e-5f);

    expectArrayNear(negative.data(), af::constant(0.0f, 1, 1, 2, 2));
}

TEST(LayerCAMTest, SupportsBatchedGeneration) {
    LayerCAMTestModel model;

    Tensor input(af::constant(1.0f, 3, 1, 2, 2));

    LayerCAM cam(model, "features");

    auto result = cam.generate(input, 0);

    EXPECT_EQ(result.shape(), af::dim4(3, 1, 2, 2));

    const float values[] = {0.0f,        0.0f,        0.0f,        1.0f / 3.0f,
                            1.0f / 3.0f, 1.0f / 3.0f, 2.0f / 3.0f, 2.0f / 3.0f,
                            2.0f / 3.0f, 1.0f,        1.0f,        1.0f};

    expectArrayNear(result.data(), af::array(af::dim4(3, 1, 2, 2), values));
}

TEST(LayerCAMTest, RepeatedGenerationIsConsistent) {
    LayerCAMTestModel model;

    Tensor input(af::randu(1, 1, 2, 2));

    LayerCAM cam(model, "features");

    auto first = cam.generate(input, 0);
    auto second = cam.generate(input, 0);

    expectArrayNear(first.data(), second.data());
}

TEST(LayerCAMTest, PreservesModelTrainingMode) {
    LayerCAMTestModel model;
    model.train();

    Tensor input(af::randu(1, 1, 2, 2));

    LayerCAM cam(model, "features");
    cam.generate(input, 0);

    EXPECT_TRUE(model.isTraining());
    EXPECT_TRUE(model.features().isTraining());
}

TEST(LayerCAMTest, PreservesParameterGradients) {
    LayerCAMTestModel model;

    Tensor input(af::randu(1, 1, 2, 2));

    model(input).sum().backward();

    auto parameter = model.parameters().at(0);
    auto original_gradient = parameter.grad().copy();

    LayerCAM cam(model, "features");
    cam.generate(input, 0);

    expectArrayNear(parameter.grad(), original_gradient);
}

TEST(LayerCAMTest, WorksInsideNoGradGuard) {
    LayerCAMTestModel model;

    Tensor input(af::randu(1, 1, 2, 2));

    LayerCAM cam(model, "features");

    NoGradGuard guard;

    EXPECT_FALSE(GradMode::isEnabled());

    auto result = cam.generate(input, 0);

    EXPECT_FALSE(GradMode::isEnabled());
    EXPECT_FALSE(result.requires_grad());
}

TEST(LayerCAMTest, RejectsInvalidTargetLayer) {
    LayerCAMTestModel model;
    FeatureLayer unrelated;

    EXPECT_THROW(LayerCAM(model, unrelated), std::invalid_argument);

    EXPECT_THROW(LayerCAM(model, "missing"), std::invalid_argument);
}

TEST(LayerCAMTest, RejectsInvalidClassIndex) {
    LayerCAMTestModel model;

    Tensor input(af::randu(1, 1, 2, 2));

    LayerCAM cam(model, "features");

    EXPECT_THROW(cam.generate(input, 2), std::out_of_range);
}

TEST(LayerCAMTest, RejectsEmptyModelInput) {
    LayerCAMTestModel model;
    Tensor empty;

    LayerCAM cam(model, "features");

    EXPECT_THROW(cam.generate(empty, 0), std::invalid_argument);
}
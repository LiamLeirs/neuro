#include "TestUtils.hpp"
#include "neuro/GradMode.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/interpret/GradCAM.hpp"
#include "neuro/nn/Module.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace neuro;
using namespace neuro::nn;
using namespace neuro::interpret;
using neuro::testing::expectArrayNear;

namespace {

Tensor makeTensor(const af::dim4& shape, const std::vector<float>& values,
                  bool requires_grad = false) {
    return Tensor(af::array(shape, values.data()), requires_grad);
}

class CAMFeatureLayer : public Module {
public:
    CAMFeatureLayer() : weight_(registerParameter("weight", Tensor({2.0f}, true))) {}

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input * weight_;
    }

private:
    Tensor weight_;
};

class CAMTestModel : public Module {
public:
    CAMTestModel()
        : class_weights_(registerParameter(
              "class_weights",
              makeTensor(af::dim4(4, 2), {1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f},
                         true))) {
        features_ = registerModule<CAMFeatureLayer>("features");
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        auto features = (*features_)(input);

        // (N, 1, 2, 2) -> (N, 4)
        auto flattened = features.reshape(af::dim4(input.shape()[0], 4));

        // (N, 4) * (4, 2) -> (N, 2)
        return flattened.matmul(class_weights_);
    }

private:
    CAMFeatureLayer* features_;
    Tensor class_weights_;
};

class UnusedTargetModel : public Module {
public:
    UnusedTargetModel() {
        registerModule<CAMFeatureLayer>("unused");
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input;
    }
};

Tensor makeTestImage(bool requires_grad = false) {
    return makeTensor(af::dim4(1, 1, 2, 2), {1.0f, 2.0f, 3.0f, 4.0f}, requires_grad);
}

} // namespace

// ==================== Mathematical Correctness ====================

TEST(GradCAMTest, SingleChannel) {
    auto activations = makeTensor(af::dim4(1, 1, 2, 2), {0.0f, 1.0f, 2.0f, 3.0f});

    Tensor gradients(af::constant(1.0f, activations.shape(), f32));

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(GradCAMTest, ComputesSpatialMeanOfGradients) {
    auto activations =
        makeTensor(af::dim4(1, 2, 2, 2), {0.0f, 3.0f, 1.0f, 2.0f, 2.0f, 1.0f, 3.0f, 0.0f});

    // Channel 0 mean gradient: 2
    // Channel 1 mean gradient: 1
    auto gradients =
        makeTensor(activations.shape(), {0.0f, 1.0f, 2.0f, 1.0f, 4.0f, 1.0f, 2.0f, 1.0f});

    // Weighted sum: [3, 4, 5, 6]
    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(GradCAMTest, CombinesChannelsUsingGradientWeights) {
    auto activations =
        makeTensor(af::dim4(1, 2, 2, 2), {1.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 2.0f});

    auto gradients =
        makeTensor(activations.shape(), {1.0f, 3.0f, 1.0f, 3.0f, 1.0f, 3.0f, 1.0f, 3.0f});

    // Weighted sum: [1, 3, 2, 6]
    // Normalized:   [0, 0.4, 0.2, 1]
    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), {0.0f, 0.4f, 0.2f, 1.0f});
}

TEST(GradCAMTest, AppliesReluAfterChannelSummation) {
    auto activations = makeTensor(af::dim4(1, 2, 1, 3), {1.0f, 3.0f, 3.0f, 1.0f, 5.0f, 1.0f});

    auto gradients = makeTensor(activations.shape(), {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f});

    // Weighted sum: [-2, 2, 4]
    // ReLU:         [ 0, 2, 4]
    // Normalized:   [ 0, 0.5, 1]
    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 1, 3), {0.0f, 0.5f, 1.0f});
}

TEST(GradCAMTest, NegativeGradientsProduceZeroHeatmap) {
    Tensor activations(af::constant(2.0f, 1, 3, 2, 2, f32));

    Tensor gradients(af::constant(-1.0f, activations.shape(), f32));

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), std::vector<float>(4, 0.0f));
}

TEST(GradCAMTest, ZeroGradientsProduceZeroHeatmap) {
    Tensor activations(af::randu(1, 3, 2, 2, f32));

    Tensor gradients(af::constant(0.0f, activations.shape(), f32));

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), std::vector<float>(4, 0.0f));
}

TEST(GradCAMTest, ConstantPositiveHeatmapBecomesZero) {
    Tensor activations(af::constant(2.0f, 1, 3, 2, 2, f32));

    Tensor gradients(af::constant(1.0f, activations.shape(), f32));

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(1, 1, 2, 2), std::vector<float>(4, 0.0f));
}

// ==================== Batch Support ====================

TEST(GradCAMTest, NormalizesBatchSamplesIndependently) {
    auto activations = makeTensor(af::dim4(2, 1, 1, 3), {0.0f, 100.0f, 1.0f, 200.0f, 2.0f, 300.0f});

    Tensor gradients(af::constant(1.0f, activations.shape(), f32));

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(2, 1, 1, 3), {0.0f, 0.0f, 0.5f, 0.5f, 1.0f, 1.0f});
}

TEST(GradCAMTest, ComputesBatchWeightsIndependently) {
    auto activations = makeTensor(af::dim4(2, 1, 1, 3), {0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f});

    auto gradients = makeTensor(activations.shape(), {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f});

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(cam.data(), af::dim4(2, 1, 1, 3), {0.0f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f});
}

TEST(GradCAMTest, PreservesNonSquareSpatialDimensions) {
    Tensor activations(af::randu(4, 8, 3, 5, f32));

    Tensor gradients(af::randu(4, 8, 3, 5, f32));

    auto cam = gradCAM(activations, gradients);

    EXPECT_EQ(cam.shape(), af::dim4(4, 1, 3, 5));
}

// ==================== Tensor Properties ====================

TEST(GradCAMTest, OutputIsDetached) {
    Tensor activations(af::randu(1, 3, 2, 2, f32), true);

    Tensor gradients(af::randu(1, 3, 2, 2, f32), true);

    auto cam = gradCAM(activations, gradients);

    EXPECT_FALSE(cam.requires_grad());
    EXPECT_EQ(cam.data().type(), f32);
}

TEST(GradCAMTest, DoesNotModifyInputs) {
    Tensor activations(af::randu(1, 3, 2, 2, f32));

    Tensor gradients(af::randu(1, 3, 2, 2, f32));

    auto original_activations = activations.data().copy();
    auto original_gradients = gradients.data().copy();

    auto cam = gradCAM(activations, gradients);

    expectArrayNear(activations.data(), original_activations);

    expectArrayNear(gradients.data(), original_gradients);
}

// ==================== Validation ====================

TEST(GradCAMTest, RejectsEmptyActivations) {
    Tensor activations;

    Tensor gradients(af::randu(1, 3, 2, 2, f32));

    EXPECT_THROW(gradCAM(activations, gradients), std::invalid_argument);
}

TEST(GradCAMTest, RejectsEmptyGradients) {
    Tensor activations(af::randu(1, 3, 2, 2, f32));

    Tensor gradients;

    EXPECT_THROW(gradCAM(activations, gradients), std::invalid_argument);
}

TEST(GradCAMTest, RejectsMismatchedShapes) {
    Tensor activations(af::randu(1, 3, 2, 2, f32));

    Tensor gradients(af::randu(1, 4, 2, 2, f32));

    EXPECT_THROW(gradCAM(activations, gradients), std::invalid_argument);
}

// ==================== End-to-End Generation ====================

TEST(GradCAMTest, GeneratesExpectedHeatmap) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto image = makeTestImage();

    auto heatmap = cam.generate(image, 0);

    expectArrayNear(heatmap.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});

    EXPECT_FALSE(heatmap.requires_grad());
}

TEST(GradCAMTest, SupportsDirectModuleReference) {
    CAMTestModel model;

    GradCAM cam(model, model.getSubmodule("features"));

    auto heatmap = cam.generate(makeTestImage(), 0);

    expectArrayNear(heatmap.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

TEST(GradCAMTest, DifferentClassesProduceDifferentHeatmaps) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto image = makeTestImage();

    auto positive = cam.generate(image, 0);
    auto negative = cam.generate(image, 1);

    expectArrayNear(positive.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});

    expectArrayNear(negative.data(), af::dim4(1, 1, 2, 2), std::vector<float>(4, 0.0f));
}

TEST(GradCAMTest, GeneratesBatchHeatmaps) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto images =
        makeTensor(af::dim4(2, 1, 2, 2), {1.0f, 4.0f, 2.0f, 3.0f, 3.0f, 2.0f, 4.0f, 1.0f});

    auto heatmaps = cam.generate(images, 0);

    expectArrayNear(heatmaps.data(), af::dim4(2, 1, 2, 2),
                    {0.0f, 1.0f, 1.0f / 3.0f, 2.0f / 3.0f, 2.0f / 3.0f, 1.0f / 3.0f, 1.0f, 0.0f});
}

TEST(GradCAMTest, SupportsRepeatedGeneration) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto image = makeTestImage();

    auto first = cam.generate(image, 0);
    auto second = cam.generate(image, 1);
    auto third = cam.generate(image, 0);

    expectArrayNear(first.data(), third.data());

    expectArrayNear(second.data(), af::dim4(1, 1, 2, 2), std::vector<float>(4, 0.0f));
}

// ==================== State Preservation ====================

TEST(GradCAMTest, PreservesModelTrainingModes) {
    CAMTestModel model;
    model.train();

    model.getSubmodule("features").eval();

    GradCAM cam(model, "features");

    auto heatmap = cam.generate(makeTestImage(), 0);

    EXPECT_TRUE(model.isTraining());
    EXPECT_FALSE(model.getSubmodule("features").isTraining());
}

TEST(GradCAMTest, PreservesParameterGradients) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto parameters = model.parameters();

    std::vector<af::array> original;

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        auto gradient = af::constant(static_cast<float>(i + 3), parameters[i].shape(), f32);

        parameters[i].setGrad(gradient);
        original.push_back(gradient.copy());
    }

    auto heatmap = cam.generate(makeTestImage(), 0);

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        expectArrayNear(parameters[i].grad(), original[i]);
    }
}

TEST(GradCAMTest, PreservesInputGradients) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto image = makeTestImage(true);

    image.setGrad(af::constant(7.0f, image.shape(), f32));

    auto original = image.grad().copy();

    auto heatmap = cam.generate(image, 0);

    expectArrayNear(image.grad(), original);
}

TEST(GradCAMTest, DoesNotPropagateIntoPreviousGraph) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    auto source = makeTestImage(true);
    auto image = source * 2.0;

    auto source_grad = source.grad().copy();
    auto image_grad = image.grad().copy();

    auto heatmap = cam.generate(image, 0);

    expectArrayNear(source.grad(), source_grad);
    expectArrayNear(image.grad(), image_grad);
}

TEST(GradCAMTest, WorksInsideNoGradGuard) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    NoGradGuard guard;

    ASSERT_FALSE(GradMode::isEnabled());

    auto heatmap = cam.generate(makeTestImage(), 0);

    EXPECT_FALSE(GradMode::isEnabled());

    expectArrayNear(heatmap.data(), af::dim4(1, 1, 2, 2), {0.0f, 1.0f / 3.0f, 2.0f / 3.0f, 1.0f});
}

// ==================== Generation Validation ====================

TEST(GradCAMTest, RejectsExternalTargetModule) {
    CAMTestModel model;
    CAMFeatureLayer external;

    EXPECT_THROW(GradCAM(model, external), std::invalid_argument);
}

TEST(GradCAMTest, RejectsInvalidTargetName) {
    CAMTestModel model;

    EXPECT_THROW(GradCAM(model, "missing"), std::invalid_argument);
}

TEST(GradCAMTest, RejectsEmptyInput) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    Tensor input;

    EXPECT_THROW(cam.generate(input, 0), std::invalid_argument);
}

TEST(GradCAMTest, RejectsInvalidClassIndex) {
    CAMTestModel model;
    GradCAM cam(model, "features");

    EXPECT_THROW(cam.generate(makeTestImage(), 2), std::out_of_range);
}

TEST(GradCAMTest, RejectsUnusedTargetLayer) {
    UnusedTargetModel model;
    GradCAM cam(model, "unused");

    Tensor input(af::randu(1, 2, f32), true);

    EXPECT_THROW(cam.generate(input, 0), std::runtime_error);
}

TEST(GradCAMTest, RestoresStateAfterFailedGeneration) {
    CAMTestModel model;
    model.train();

    GradCAM cam(model, "features");

    auto parameters = model.parameters();

    std::vector<af::array> original;

    for (auto& parameter : parameters) {
        parameter.setGrad(af::constant(5.0f, parameter.shape(), f32));

        original.push_back(parameter.grad().copy());
    }

    NoGradGuard guard;

    EXPECT_THROW(cam.generate(makeTestImage(), 100), std::out_of_range);

    EXPECT_TRUE(model.isTraining());
    EXPECT_FALSE(GradMode::isEnabled());

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        expectArrayNear(parameters[i].grad(), original[i]);
    }

    // A failed generation must not prevent subsequent use.
    auto heatmap = cam.generate(makeTestImage(), 0);

    EXPECT_EQ(heatmap.shape(), af::dim4(1, 1, 2, 2));
}
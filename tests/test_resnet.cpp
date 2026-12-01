#include "neuro/models/ResNet.hpp"
#include "neuro/nn/Summary.hpp"
#include "neuro/GradMode.hpp"
#include <arrayfire.h>
#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using namespace neuro;
using namespace neuro::models;

template<class Model>
void checkArchitecture(ResNetStem stem, int classes, std::size_t params,
                       std::size_t buffers, std::array<int,4> depths) {
    Model model(classes, stem);
    const auto summary = nn::summarize(model);
    EXPECT_EQ(summary.trainable_params, params);
    EXPECT_EQ(summary.non_trainable_params, 0u);
    EXPECT_EQ(summary.buffer_elements, buffers);
    const auto children = model.namedChildren();
    ASSERT_EQ(children.size(), 3u);
    EXPECT_EQ(children[0].first, "stem");
    EXPECT_EQ(children[1].first, "stages");
    EXPECT_EQ(children[2].first, "classifier");
    EXPECT_EQ(children[0].second->namedChildren().size(),
              stem == ResNetStem::Standard ? 4u : 3u);
    const auto stages = children[1].second->namedChildren();
    ASSERT_EQ(stages.size(), 4u);
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto blocks = stages[i].second->namedChildren();
        ASSERT_EQ(blocks.size(), static_cast<std::size_t>(depths[i]));
        for (std::size_t j = 0; j < blocks.size(); ++j) {
            EXPECT_EQ(blocks[j].second->typeName(), "ResidualBlock");
            EXPECT_EQ(blocks[j].second->namedChildren().size(),
                      i != 0 && j == 0 ? 5u : 4u);
        }
    }
}

TEST(ResNetTest, ResNet18StandardArchitecture) {
    checkArchitecture<ResNet18>(ResNetStem::Standard, 1000, 11689512, 9600, {2,2,2,2});
}
TEST(ResNetTest, ResNet18CifarArchitecture) {
    checkArchitecture<ResNet18>(ResNetStem::CIFAR, 10, 11173962, 9600, {2,2,2,2});
}
TEST(ResNetTest, ResNet34StandardArchitecture) {
    checkArchitecture<ResNet34>(ResNetStem::Standard, 1000, 21797672, 17024, {3,4,6,3});
}
TEST(ResNetTest, ResNet34CifarArchitecture) {
    checkArchitecture<ResNet34>(ResNetStem::CIFAR, 10, 21282122, 17024, {3,4,6,3});
}

template<class Model>
void checkForward(ResNetStem stem, int size) {
    Model model(10, stem);
    model.eval();
    NoGradGuard guard;
    Tensor input(af::randu(af::dim4(2,3,size,size), f32));
    const auto output = model(input);
    EXPECT_TRUE(output.shape() == af::dim4(2,10));
    EXPECT_TRUE(af::allTrue<bool>(!af::isNaN(output.data()) && !af::isInf(output.data())));
    EXPECT_FALSE(output.requires_grad());
}
TEST(ResNetTest, ResNet18StandardForward) { checkForward<ResNet18>(ResNetStem::Standard, 64); }
TEST(ResNetTest, ResNet18CifarForward) { checkForward<ResNet18>(ResNetStem::CIFAR, 32); }
TEST(ResNetTest, ResNet34StandardForward) { checkForward<ResNet34>(ResNetStem::Standard, 64); }
TEST(ResNetTest, ResNet34CifarForward) { checkForward<ResNet34>(ResNetStem::CIFAR, 32); }

void checkMode(const nn::Module& module, bool training) {
    EXPECT_EQ(module.isTraining(), training);
    for (const auto& [name, child] : module.namedChildren()) checkMode(*child, training);
}
TEST(ResNetTest, RecursiveTrainingMode) {
    ResNet18 model(10, ResNetStem::CIFAR);
    checkMode(model, true);
    model.eval();
    checkMode(model, false);
    model.train();
    checkMode(model, true);
}
TEST(ResNetTest, BackwardReachesStemAndClassifier) {
    ResNet18 model(10, ResNetStem::CIFAR);
    Tensor input(af::randu(af::dim4(2,3,16,16), f32));
    auto output = model(input);
    (output * output).sum().backward();
    bool stem = false, classifier = false;
    for (const auto& [name, parameter] : model.namedParameters()) {
        if (name == "stem.0.weight" || name == "classifier.2.weight") {
            const auto& grad = parameter.grad();
            EXPECT_TRUE(grad.dims() == parameter.shape());
            EXPECT_TRUE(af::allTrue<bool>(!af::isNaN(grad) && !af::isInf(grad)));
            EXPECT_GT(af::max<float>(af::abs(grad)), 0.0f);
            stem |= name == "stem.0.weight";
            classifier |= name == "classifier.2.weight";
        }
    }
    EXPECT_TRUE(stem);
    EXPECT_TRUE(classifier);
}
TEST(ResNetTest, InvalidConfiguration) {
    EXPECT_THROW(ResNet18(0), std::invalid_argument);
    EXPECT_THROW(ResNet34(-1), std::invalid_argument);
    EXPECT_THROW(ResNet18(10, static_cast<ResNetStem>(99)), std::invalid_argument);
}
} // namespace

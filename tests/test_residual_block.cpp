#include "neuro/models/blocks/ResidualBlock.hpp"
#include <arrayfire.h>
#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace neuro;
using neuro::models::blocks::ResidualBlock;

namespace {
Tensor positiveInput(int channels = 2, int h = 5, int w = 7) {
    return Tensor(af::constant(2.0f, af::dim4(2, channels, h, w), f32), true);
}
// Positive deterministic parameters keep ReLU active in evaluation mode.
void initialize(ResidualBlock& block, float weight) {
    for (auto [name, param] : block.namedParameters()) {
        const bool convolution = name.starts_with("conv") || name.starts_with("projection.0.");
        param.copyFrom(Tensor(af::constant(convolution ? weight : 1.0f,
                                            param.shape(), param.data().type())));
    }
}
void expectPositiveGradient(const af::array& grad) {
    EXPECT_TRUE(af::allTrue<bool>(!af::isNaN(grad) && !af::isInf(grad)));
    EXPECT_GT(af::sum<float>(af::abs(grad)), 0.0f);
}
}

TEST(ResidualBlockTest, RejectsInvalidArguments) {
    EXPECT_THROW(ResidualBlock(0), std::invalid_argument);
    EXPECT_THROW(ResidualBlock(-1, 2), std::invalid_argument);
    EXPECT_THROW(ResidualBlock(2, 0), std::invalid_argument);
    EXPECT_THROW(ResidualBlock(2, 2, 0), std::invalid_argument);
    EXPECT_THROW(ResidualBlock(2, 2, -1), std::invalid_argument);
}

TEST(ResidualBlockTest, IdentityPreservesShape) {
    ResidualBlock block(2);
    EXPECT_EQ(block(positiveInput()).shape(), af::dim4(2, 2, 5, 7));
}

TEST(ResidualBlockTest, ProjectionShapes) {
    for (int channels : {2, 4}) {
        for (int stride : {1, 2, 3}) {
            SCOPED_TRACE(::testing::Message() << channels << ", " << stride);
            ResidualBlock block(2, channels, stride);
            EXPECT_EQ(block(positiveInput()).shape(),
                      af::dim4(2, channels, (5 + stride - 1) / stride,
                               (7 + stride - 1) / stride));
            EXPECT_EQ(block(positiveInput(2, 6, 8)).shape(),
                      af::dim4(2, channels, (6 + stride - 1) / stride,
                               (8 + stride - 1) / stride));
        }
    }
}

TEST(ResidualBlockTest, RegistersParametersAndBuffersRecursively) {
    ResidualBlock identity(2);
    ResidualBlock projected(2, 4, 2);
    EXPECT_EQ(identity.namedParameters().size(), 6u);
    EXPECT_EQ(identity.namedBuffers().size(), 4u);
    EXPECT_EQ(projected.namedParameters().size(), 9u);
    EXPECT_EQ(projected.namedBuffers().size(), 6u);
    for (auto [name, param] : identity.namedParameters()) {
        EXPECT_FALSE(name.starts_with("projection."));
    }
    int projection_params = 0;
    for (auto [name, param] : projected.namedParameters()) {
        if (name.starts_with("projection.")) ++projection_params;
    }
    EXPECT_EQ(projection_params, 3);
}

TEST(ResidualBlockTest, ZeroMainBranchLeavesIdentityAndFinalRelu) {
    ResidualBlock block(2);
    block.eval();
    for (auto [name, param] : block.namedParameters()) {
        param.copyFrom(Tensor(af::constant(0.0f, param.shape(), param.data().type())));
    }
    Tensor input(af::range(af::dim4(2, 2, 5, 7), 2, f32) - 2.0f, true);
    auto output = block(input);
    EXPECT_LE(af::max<float>(af::abs(output.data() - input.relu().data())), 1e-6f);
    output.sum().backward();
    auto expected = (input.data() > 0).as(f32);
    EXPECT_LE(af::max<float>(af::abs(input.grad() - expected)), 1e-6f);
}

TEST(ResidualBlockTest, ProjectionContributesToOutputAndGradient) {
    ResidualBlock block(2, 4, 2);
    block.eval();
    // Zero main branch; projection conv weights 1, BN scale 1 and offset 0.
    for (auto [name, param] : block.namedParameters()) {
        const bool active = name.starts_with("projection.0.") ||
            (name.starts_with("projection.1.") && name.ends_with("gamma"));
        param.copyFrom(Tensor(af::constant(active ? 1.0f : 0.0f,
                                            param.shape(), param.data().type())));
    }
    auto input = positiveInput();
    auto output = block(input);
    EXPECT_NEAR(af::min<float>(output.data()), 4.0f, 1e-3f);
    EXPECT_NEAR(af::max<float>(output.data()), 4.0f, 1e-3f);
    output.sum().backward();
    expectPositiveGradient(input.grad());
    for (auto [name, param] : block.namedParameters()) {
        if (name.starts_with("projection.0.")) expectPositiveGradient(param.grad());
    }
}

TEST(ResidualBlockTest, BackpropagatesThroughBothBranches) {
    for (bool projected : {false, true}) {
        ResidualBlock block(2, projected ? 4 : 2, projected ? 2 : 1);
        block.eval();
        initialize(block, 0.1f);
        auto input = positiveInput();
        block(input).sum().backward();
        expectPositiveGradient(input.grad());
        for (auto [name, param] : block.namedParameters()) {
            SCOPED_TRACE(name);
            expectPositiveGradient(param.grad());
        }
    }
}

TEST(ResidualBlockTest, TrainEvalPropagatesToAllBatchNorms) {
    ResidualBlock block(2, 4, 2);
    initialize(block, 0.1f);
    block.eval();
    const auto initial = block.stateDict();
    block(positiveInput());
    for (auto [name, buffer] : block.namedBuffers()) {
        EXPECT_LE(af::max<float>(af::abs(buffer.data() - initial.at(name).data())), 1e-6f);
    }
    block.train();
    block(positiveInput());
    int changed_means = 0;
    for (auto [name, buffer] : block.namedBuffers()) {
        if (name.find("mean") != std::string::npos &&
            af::max<float>(af::abs(buffer.data() - initial.at(name).data())) > 1e-6f) {
            ++changed_means;
        }
    }
    EXPECT_EQ(changed_means, 3);
    block.eval();
    const auto trained = block.stateDict();
    block(positiveInput());
    for (auto [name, buffer] : block.namedBuffers()) {
        EXPECT_LE(af::max<float>(af::abs(buffer.data() - trained.at(name).data())), 1e-6f);
    }
}

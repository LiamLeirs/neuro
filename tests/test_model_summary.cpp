#include "neuro/models/blocks/ResidualBlock.hpp"
#include "neuro/nn/Summary.hpp"

#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>

namespace {
using namespace neuro;
using namespace neuro::nn;
using neuro::models::blocks::ResidualBlock;

class InspectionOnly : public Module {
public:
    InspectionOnly() {
        registerParameter("frozen", Tensor(af::constant(1, 3, f32)));
        registerBuffer("buffer", Tensor(af::constant(0, 5, f32)));
        registerModule<ResidualBlock>("block", 2);
    }

protected:
    Tensor forwardImpl(const Tensor&) const override {
        throw std::logic_error("Inspection must not execute forward");
    }
};

TEST(ModelSummaryTest, ImmediateChildrenAndRegistrationOrder) {
    ResidualBlock block(64, 128, 2);
    const auto children = block.namedChildren();
    ASSERT_EQ(children.size(), 5u);
    EXPECT_EQ(children[0].first, "conv1");
    EXPECT_EQ(children[1].first, "bn1");
    EXPECT_EQ(children[2].first, "conv2");
    EXPECT_EQ(children[3].first, "bn2");
    EXPECT_EQ(children[4].first, "projection");
    ASSERT_NE(children[4].second, nullptr);
    EXPECT_EQ(children[4].second->typeName(), "Sequential");
    EXPECT_EQ(children[4].second->namedChildren().size(), 2u);
}

TEST(ModelSummaryTest, LocalAndRecursiveDiscovery) {
    InspectionOnly model;
    ASSERT_EQ(model.namedParameters(false).size(), 1u);
    EXPECT_EQ(model.namedParameters(false)[0].first, "frozen");
    EXPECT_EQ(model.namedParameters().size(), 7u);
    ASSERT_EQ(model.namedBuffers(false).size(), 1u);
    EXPECT_EQ(model.namedBuffers(false)[0].first, "buffer");
    EXPECT_EQ(model.namedBuffers().size(), 5u);
}

TEST(ModelSummaryTest, IdentityCounts) {
    ResidualBlock block(64);
    const auto info = summarize(block);
    EXPECT_EQ(info.trainable_params, 73984u);
    EXPECT_EQ(info.non_trainable_params, 0u);
    EXPECT_EQ(info.buffer_elements, 256u);
    EXPECT_EQ(info.root_module.type_name, "ResidualBlock");
    EXPECT_TRUE(info.root_module.registration_name.empty());
    EXPECT_EQ(info.root_module.trainable_params, 0u);
    ASSERT_EQ(info.root_module.children.size(), 4u);
    EXPECT_EQ(info.root_module.children[0].trainable_params, 36864u);
    EXPECT_EQ(info.root_module.children[1].buffer_elements, 128u);
}

TEST(ModelSummaryTest, ProjectionCountsAndHierarchy) {
    ResidualBlock block(64, 128, 2);
    const auto info = summarize(block);
    EXPECT_EQ(info.trainable_params, 230144u);
    EXPECT_EQ(info.non_trainable_params, 0u);
    EXPECT_EQ(info.buffer_elements, 768u);
    ASSERT_EQ(info.root_module.children.size(), 5u);
    const auto& projection = info.root_module.children[4];
    EXPECT_EQ(projection.registration_name, "projection");
    EXPECT_EQ(projection.trainable_params, 0u);
    ASSERT_EQ(projection.children.size(), 2u);
    EXPECT_EQ(projection.children[0].registration_name, "0");
    EXPECT_EQ(projection.children[0].trainable_params, 8192u);
    EXPECT_EQ(projection.children[1].trainable_params, 256u);
}

TEST(ModelSummaryTest, FrozenParametersAndNoForward) {
    InspectionOnly model;
    model.eval();
    const auto info = summarize(model);
    EXPECT_EQ(info.root_module.type_name, "Module");
    EXPECT_EQ(info.root_module.non_trainable_params, 3u);
    EXPECT_EQ(info.root_module.buffer_elements, 5u);
    EXPECT_EQ(info.trainable_params, 80u);
    EXPECT_EQ(info.non_trainable_params, 3u);
    EXPECT_EQ(info.buffer_elements, 13u);
    EXPECT_FALSE(model.isTraining());
    EXPECT_FALSE(model.namedChildren()[0].second->isTraining());
    model.train();
    EXPECT_NO_THROW(summarize(model));
    EXPECT_TRUE(model.isTraining());
}

TEST(ModelSummaryTest, FormattingAndOutputStream) {
    ResidualBlock block(64, 128, 2);
    const auto formatted = formatSummary(summarize(block));
    EXPECT_NE(formatted.find("Model summary: ResidualBlock"), std::string::npos);
    EXPECT_NE(formatted.find("230,144"), std::string::npos);
    EXPECT_NE(formatted.find("`-- projection"), std::string::npos);
    EXPECT_NE(formatted.find("    |-- 0"), std::string::npos);
    EXPECT_NE(formatted.find("    `-- 1"), std::string::npos);
    std::ostringstream out;
    summary(block, out);
    EXPECT_EQ(out.str(), formatted);
}
} // namespace

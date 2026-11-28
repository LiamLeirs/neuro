#include "neuro/nn/BatchNorm1D.hpp"
#include "neuro/nn/BatchNorm2D.hpp"
#include "neuro/nn/Linear.hpp"
#include "neuro/nn/Module.hpp"
#include "neuro/nn/Sequential.hpp"

#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace neuro;
using namespace neuro::nn;

namespace {

class TestModule : public Module {
public:
    using Module::registerBuffer;
    using Module::registerModule;
    using Module::registerParameter;

    Tensor forward(const Tensor& input) const override {
        return input;
    }
};

class ScaleModule : public Module {
public:
    explicit ScaleModule(double scale) : scale_(scale) {}

    Tensor forward(const Tensor& input) const override {
        return input * scale_;
    }

private:
    double scale_;
};

class LifetimeModule : public Module {
public:
    explicit LifetimeModule(bool& destroyed) : destroyed_(destroyed) {}

    ~LifetimeModule() override {
        destroyed_ = true;
    }

    Tensor forward(const Tensor& input) const override {
        return input;
    }

private:
    bool& destroyed_;
};

class ParameterModule : public Module {
public:
    using Module::registerModule;

    explicit ParameterModule(float value)
        : weight_(registerParameter("weight", Tensor({value}, true))) {}

    Tensor forward(const Tensor& input) const override {
        return input * weight_;
    }

private:
    Tensor weight_;
};

class ResidualModule : public Module {
public:
    ResidualModule() {
        scale_ = registerModule<ParameterModule>("scale", 2.0f);
    }

    Tensor forward(const Tensor& input) const override {
        return (*scale_)(input) + input;
    }

private:
    ParameterModule* scale_;
};

} // namespace

TEST(ModuleTest, RegistersModule) {
    TestModule parent;

    auto child = std::make_unique<TestModule>();
    auto* expected = child.get();

    auto* registered = parent.registerModule("child", std::move(child));

    EXPECT_EQ(registered, expected);
    EXPECT_EQ(child, nullptr);
}

TEST(ModuleTest, RegistersTypedModule) {
    TestModule parent;

    auto* child = parent.registerModule<ScaleModule>("scale", 3.0);

    static_assert(std::is_same_v<decltype(child), ScaleModule*>);

    ASSERT_NE(child, nullptr);

    Tensor input({2.0f});
    Tensor output = (*child)(input);

    EXPECT_FLOAT_EQ(output.data().scalar<float>(), 6.0f);
}

TEST(ModuleTest, RejectsNullModule) {
    TestModule parent;

    EXPECT_THROW(parent.registerModule("child", nullptr), std::invalid_argument);
}

TEST(ModuleTest, RejectsEmptyName) {
    TestModule parent;

    EXPECT_THROW(parent.registerModule<TestModule>(""), std::invalid_argument);
}

TEST(ModuleTest, RejectsNameContainingPeriod) {
    TestModule parent;

    EXPECT_THROW(parent.registerModule<TestModule>("block.conv"), std::invalid_argument);
}

TEST(ModuleTest, RejectsDuplicateName) {
    TestModule parent;

    parent.registerModule<TestModule>("child");

    EXPECT_THROW(parent.registerModule<TestModule>("child"), std::invalid_argument);
}

TEST(ModuleTest, AllowsSameNameInDifferentParents) {
    TestModule first;
    TestModule second;

    EXPECT_NO_THROW(first.registerModule<TestModule>("child"));

    EXPECT_NO_THROW(second.registerModule<TestModule>("child"));
}

TEST(ModuleTest, RegisteredChildInheritsTrainingMode) {
    TestModule parent;

    auto child = std::make_unique<TestModule>();
    child->eval();

    auto* registered = parent.registerModule("child", std::move(child));

    EXPECT_TRUE(registered->isTraining());
}

TEST(ModuleTest, RegisteredChildInheritsEvaluationMode) {
    TestModule parent;
    parent.eval();

    auto* child = parent.registerModule<TestModule>("child");

    EXPECT_FALSE(child->isTraining());
}

TEST(ModuleTest, RegisteredPointersRemainValid) {
    TestModule parent;

    auto* first = parent.registerModule<ScaleModule>("first", 2.0);

    for (int i = 0; i < 100; ++i) {
        parent.registerModule<TestModule>("child_" + std::to_string(i));
    }

    Tensor input({3.0f});

    EXPECT_FLOAT_EQ((*first)(input).data().scalar<float>(), 6.0f);
}

TEST(ModuleTest, ParentOwnsRegisteredModules) {
    bool destroyed = false;

    {
        TestModule parent;

        parent.registerModule<LifetimeModule>("child", destroyed);

        EXPECT_FALSE(destroyed);
    }

    EXPECT_TRUE(destroyed);
}

TEST(ModuleTest, MoveConstructionPreservesChildOwnership) {
    bool destroyed = false;

    {
        TestModule parent;

        auto* child = parent.registerModule<LifetimeModule>("child", destroyed);

        TestModule moved(std::move(parent));

        EXPECT_FALSE(destroyed);
        EXPECT_TRUE(child->isTraining());

        EXPECT_THROW(moved.registerModule<TestModule>("child"), std::invalid_argument);
    }

    EXPECT_TRUE(destroyed);
}

TEST(ModuleTest, MoveAssignmentTransfersChildOwnership) {
    bool original_destroyed = false;
    bool incoming_destroyed = false;

    {
        TestModule source;
        TestModule destination;

        destination.registerModule<LifetimeModule>("original", original_destroyed);

        auto* child = source.registerModule<LifetimeModule>("incoming", incoming_destroyed);

        destination = std::move(source);

        EXPECT_TRUE(original_destroyed);
        EXPECT_FALSE(incoming_destroyed);
        EXPECT_TRUE(child->isTraining());

        EXPECT_THROW(destination.registerModule<TestModule>("incoming"), std::invalid_argument);
    }

    EXPECT_TRUE(incoming_destroyed);
}

TEST(ModuleTest, FailedRegistrationDoesNotReplaceExistingChild) {
    TestModule parent;

    auto* child = parent.registerModule<ScaleModule>("child", 2.0);

    bool destroyed = false;

    EXPECT_THROW(parent.registerModule<LifetimeModule>("child", destroyed), std::invalid_argument);

    EXPECT_TRUE(destroyed);

    Tensor input({3.0f});

    EXPECT_FLOAT_EQ((*child)(input).data().scalar<float>(), 6.0f);
}

TEST(ModuleTest, SupportsMovingButNotCopying) {
    static_assert(!std::is_copy_constructible_v<TestModule>);
    static_assert(!std::is_copy_assignable_v<TestModule>);
    static_assert(std::is_nothrow_move_constructible_v<TestModule>);
    static_assert(std::is_nothrow_move_assignable_v<TestModule>);
}

TEST(ModuleTest, CollectsNestedParameters) {
    TestModule root;

    auto* block = root.registerModule<TestModule>("block");
    block->registerModule<ParameterModule>("layer", 2.0f);

    auto params = root.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 2.0f);
}

TEST(ModuleTest, CollectsLocalAndChildParameters) {
    ParameterModule root(1.0f);

    root.registerModule<ParameterModule>("child", 2.0f);

    auto params = root.parameters();

    ASSERT_EQ(params.size(), 2u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(params[1].data().scalar<float>(), 2.0f);
}

TEST(ModuleTest, PreservesRecursiveParameterOrder) {
    ParameterModule root(1.0f);

    auto* first = root.registerModule<ParameterModule>("first", 2.0f);

    first->registerModule<ParameterModule>("nested", 3.0f);

    root.registerModule<ParameterModule>("second", 4.0f);

    auto params = root.parameters();

    ASSERT_EQ(params.size(), 4u);

    for (std::size_t i = 0; i < params.size(); ++i) {
        EXPECT_FLOAT_EQ(params[i].data().scalar<float>(), static_cast<float>(i + 1));
    }
}

TEST(ModuleTest, PropagatesTrainingModeRecursively) {
    TestModule root;

    auto* child = root.registerModule<TestModule>("child");
    auto* grandchild = child->registerModule<TestModule>("grandchild");

    root.eval();

    EXPECT_FALSE(root.isTraining());
    EXPECT_FALSE(child->isTraining());
    EXPECT_FALSE(grandchild->isTraining());

    root.train();

    EXPECT_TRUE(root.isTraining());
    EXPECT_TRUE(child->isTraining());
    EXPECT_TRUE(grandchild->isTraining());
}

TEST(ModuleTest, NestedRegistrationInheritsEvaluationMode) {
    TestModule root;
    root.eval();

    auto* child = root.registerModule<TestModule>("child");
    auto* grandchild = child->registerModule<TestModule>("grandchild");

    EXPECT_FALSE(child->isTraining());
    EXPECT_FALSE(grandchild->isTraining());
}

TEST(ModuleTest, CollectsParametersFromNestedSequential) {
    Sequential model;

    auto block = std::make_unique<Sequential>();
    block->add(std::make_unique<Linear>(2, 4));
    block->add(std::make_unique<Linear>(4, 3));

    model.add(std::move(block));
    model.add(std::make_unique<Linear>(3, 1));

    EXPECT_EQ(model.parameters().size(), 6u);
}

TEST(ModuleTest, CustomResidualModuleForward) {
    ResidualModule model;

    Tensor input({3.0f});
    Tensor output = model(input);

    EXPECT_FLOAT_EQ(output.data().scalar<float>(), 9.0f);
}

TEST(ModuleTest, CustomResidualModuleBackward) {
    ResidualModule model;

    Tensor input({3.0f}, true);
    Tensor output = model(input);

    output.backward();

    auto params = model.parameters();

    ASSERT_EQ(params.size(), 1u);

    EXPECT_FLOAT_EQ(input.grad().scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(params[0].grad().scalar<float>(), 3.0f);
}

TEST(ModuleTest, RegistersParameter) {
    TestModule module;

    auto registered = module.registerParameter("weight", Tensor({2.0f}, true));
    auto params = module.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 2.0f);
    EXPECT_FLOAT_EQ(registered.data().scalar<float>(), 2.0f);
    EXPECT_TRUE(params[0].requires_grad());
}

TEST(ModuleTest, RejectsEmptyParameter) {
    TestModule module;

    EXPECT_THROW(module.registerParameter("weight", Tensor()), std::invalid_argument);

    EXPECT_TRUE(module.parameters().empty());
}

TEST(ModuleTest, RejectsInvalidParameterNames) {
    TestModule module;
    Tensor parameter({1.0f}, true);

    EXPECT_THROW(module.registerParameter("", parameter), std::invalid_argument);

    EXPECT_THROW(module.registerParameter("block.weight", parameter), std::invalid_argument);

    EXPECT_TRUE(module.parameters().empty());
}

TEST(ModuleTest, RejectsDuplicateParameterName) {
    TestModule module;

    module.registerParameter("weight", Tensor({1.0f}, true));

    EXPECT_THROW(module.registerParameter("weight", Tensor({2.0f}, true)), std::invalid_argument);

    auto params = module.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 1.0f);
}

TEST(ModuleTest, RejectsParameterNameMatchingModule) {
    TestModule module;

    module.registerModule<TestModule>("shared");

    EXPECT_THROW(module.registerParameter("shared", Tensor({1.0f}, true)), std::invalid_argument);

    EXPECT_TRUE(module.parameters().empty());
}

TEST(ModuleTest, RejectsModuleNameMatchingParameter) {
    TestModule module;

    module.registerParameter("shared", Tensor({1.0f}, true));

    EXPECT_THROW(module.registerModule<TestModule>("shared"), std::invalid_argument);

    ASSERT_EQ(module.parameters().size(), 1u);
}

TEST(ModuleTest, RegistersFrozenParameter) {
    TestModule module;

    module.registerParameter("weight", Tensor({2.0f}, false));

    auto params = module.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FALSE(params[0].requires_grad());
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 2.0f);
}

TEST(ModuleTest, RegisteredParametersShareIdentity) {
    TestModule module;

    Tensor original({1.0f}, true);
    auto registered = module.registerParameter("weight", original);
    auto params = module.parameters();

    ASSERT_EQ(params.size(), 1u);

    registered.copyFrom(Tensor({3.0f}));

    EXPECT_FLOAT_EQ(original.data().scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 3.0f);

    params[0].copyFrom(Tensor({5.0f}));

    EXPECT_FLOAT_EQ(registered.data().scalar<float>(), 5.0f);
    EXPECT_FLOAT_EQ(module.parameters()[0].data().scalar<float>(), 5.0f);
}

TEST(ModuleTest, MovingModulePreservesParameterIdentity) {
    TestModule source;

    auto registered = source.registerParameter("weight", Tensor({1.0f}, true));

    TestModule moved(std::move(source));

    registered.copyFrom(Tensor({2.0f}));

    auto params = moved.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 2.0f);

    TestModule destination;
    destination = std::move(moved);

    registered.copyFrom(Tensor({3.0f}));

    params = destination.parameters();

    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 3.0f);
}

TEST(ModuleTest, NamedParametersReturnsEmptyForParameterlessModule) {
    TestModule module;

    EXPECT_TRUE(module.namedParameters().empty());
}

TEST(ModuleTest, NamedParametersIncludesLocalParameters) {
    TestModule module;

    module.registerParameter("weight", Tensor({1.0f}, true));
    module.registerParameter("bias", Tensor({2.0f}, true));

    auto params = module.namedParameters();

    ASSERT_EQ(params.size(), 2u);

    EXPECT_EQ(params[0].first, "weight");
    EXPECT_EQ(params[1].first, "bias");

    EXPECT_FLOAT_EQ(params[0].second.data().scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(params[1].second.data().scalar<float>(), 2.0f);
}

TEST(ModuleTest, NamedParametersIncludesNestedPrefixes) {
    TestModule root;

    auto* encoder = root.registerModule<TestModule>("encoder");
    auto* block = encoder->registerModule<TestModule>("block");

    block->registerModule<ParameterModule>("linear", 3.0f);

    auto params = root.namedParameters();

    ASSERT_EQ(params.size(), 1u);

    EXPECT_EQ(params[0].first, "encoder.block.linear.weight");
    EXPECT_FLOAT_EQ(params[0].second.data().scalar<float>(), 3.0f);
}

TEST(ModuleTest, NamedParametersPreservesRecursiveOrder) {
    ParameterModule root(1.0f);

    auto* first = root.registerModule<ParameterModule>("first", 2.0f);
    first->registerModule<ParameterModule>("nested", 3.0f);

    root.registerModule<ParameterModule>("second", 4.0f);

    auto named = root.namedParameters();
    auto unnamed = root.parameters();

    ASSERT_EQ(named.size(), 4u);
    ASSERT_EQ(named.size(), unnamed.size());

    EXPECT_EQ(named[0].first, "weight");
    EXPECT_EQ(named[1].first, "first.weight");
    EXPECT_EQ(named[2].first, "first.nested.weight");
    EXPECT_EQ(named[3].first, "second.weight");

    for (std::size_t i = 0; i < named.size(); ++i) {
        EXPECT_FLOAT_EQ(named[i].second.data().scalar<float>(), unnamed[i].data().scalar<float>());
    }
}

TEST(ModuleTest, NamedParametersDistinguishesSiblingModules) {
    TestModule root;

    root.registerModule<ParameterModule>("first", 1.0f);
    root.registerModule<ParameterModule>("second", 2.0f);

    auto params = root.namedParameters();

    ASSERT_EQ(params.size(), 2u);

    EXPECT_EQ(params[0].first, "first.weight");
    EXPECT_EQ(params[1].first, "second.weight");

    EXPECT_FLOAT_EQ(params[0].second.data().scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(params[1].second.data().scalar<float>(), 2.0f);
}

TEST(ModuleTest, NamedParametersSharesParameterIdentity) {
    ParameterModule module(2.0f);

    auto named = module.namedParameters();
    auto unnamed = module.parameters();

    ASSERT_EQ(named.size(), 1u);
    ASSERT_EQ(unnamed.size(), 1u);

    named[0].second.copyFrom(Tensor({4.0f}));

    EXPECT_FLOAT_EQ(unnamed[0].data().scalar<float>(), 4.0f);

    Tensor input({3.0f});
    Tensor output = module(input);

    EXPECT_FLOAT_EQ(output.data().scalar<float>(), 12.0f);

    output.backward();

    EXPECT_FLOAT_EQ(named[0].second.grad().scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(unnamed[0].grad().scalar<float>(), 3.0f);
}

TEST(ModuleTest, NamedParametersIncludesFrozenParameters) {
    TestModule module;

    module.registerParameter("frozen", Tensor({1.0f}, false));

    auto params = module.namedParameters();

    ASSERT_EQ(params.size(), 1u);

    EXPECT_EQ(params[0].first, "frozen");
    EXPECT_FALSE(params[0].second.requires_grad());
}

TEST(ModuleTest, NamedParametersUsesSequentialIndices) {
    Sequential model;

    model.add(std::make_unique<Linear>(2, 4));
    model.add(std::make_unique<TestModule>());
    model.add(std::make_unique<Linear>(4, 1));

    auto params = model.namedParameters();

    ASSERT_EQ(params.size(), 4u);

    EXPECT_EQ(params[0].first, "0.weight");
    EXPECT_EQ(params[1].first, "0.bias");
    EXPECT_EQ(params[2].first, "2.weight");
    EXPECT_EQ(params[3].first, "2.bias");
}

TEST(ModuleTest, RegistersBuffer) {
    TestModule module;

    module.registerBuffer("running_mean", Tensor({2.0f}));

    auto buffers = module.namedBuffers();

    ASSERT_EQ(buffers.size(), 1u);
    EXPECT_EQ(buffers[0].first, "running_mean");
    EXPECT_FLOAT_EQ(buffers[0].second.data().scalar<float>(), 2.0f);
    EXPECT_FALSE(buffers[0].second.requires_grad());
}

TEST(ModuleTest, RejectsEmptyBuffer) {
    TestModule module;

    EXPECT_THROW(module.registerBuffer("buffer", Tensor()), std::invalid_argument);

    EXPECT_TRUE(module.namedBuffers().empty());
}

TEST(ModuleTest, RejectsBufferRequiringGradients) {
    TestModule module;

    EXPECT_THROW(module.registerBuffer("buffer", Tensor({1.0f}, true)), std::invalid_argument);

    EXPECT_TRUE(module.namedBuffers().empty());
}

TEST(ModuleTest, RejectsInvalidBufferNames) {
    TestModule module;

    EXPECT_THROW(module.registerBuffer("", Tensor({1.0f})), std::invalid_argument);

    EXPECT_THROW(module.registerBuffer("block.buffer", Tensor({1.0f})), std::invalid_argument);

    EXPECT_TRUE(module.namedBuffers().empty());
}

TEST(ModuleTest, RejectsDuplicateBufferName) {
    TestModule module;

    module.registerBuffer("buffer", Tensor({1.0f}));

    EXPECT_THROW(module.registerBuffer("buffer", Tensor({2.0f})), std::invalid_argument);

    auto buffers = module.namedBuffers();

    ASSERT_EQ(buffers.size(), 1u);
    EXPECT_FLOAT_EQ(buffers[0].second.data().scalar<float>(), 1.0f);
}

TEST(ModuleTest, RejectsBufferParameterNameCollisions) {
    TestModule module;

    module.registerParameter("weight", Tensor({1.0f}, true));
    module.registerBuffer("mean", Tensor({0.0f}));

    EXPECT_THROW(module.registerBuffer("weight", Tensor({0.0f})), std::invalid_argument);

    EXPECT_THROW(module.registerParameter("mean", Tensor({1.0f}, true)), std::invalid_argument);
}

TEST(ModuleTest, RejectsBufferModuleNameCollisions) {
    TestModule module;

    module.registerModule<TestModule>("child");
    module.registerBuffer("mean", Tensor({0.0f}));

    EXPECT_THROW(module.registerBuffer("child", Tensor({0.0f})), std::invalid_argument);

    EXPECT_THROW(module.registerModule<TestModule>("mean"), std::invalid_argument);
}

TEST(ModuleTest, RegisteredBuffersShareIdentity) {
    TestModule module;

    Tensor original({1.0f});
    Tensor registered = module.registerBuffer("buffer", original);

    registered.copyFrom(Tensor({2.0f}));

    auto buffers = module.namedBuffers();

    ASSERT_EQ(buffers.size(), 1u);
    EXPECT_FLOAT_EQ(original.data().scalar<float>(), 2.0f);
    EXPECT_FLOAT_EQ(buffers[0].second.data().scalar<float>(), 2.0f);

    buffers[0].second.copyFrom(Tensor({3.0f}));

    EXPECT_FLOAT_EQ(registered.data().scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(original.data().scalar<float>(), 3.0f);
}

TEST(ModuleTest, NamedBuffersPreservesRecursiveOrder) {
    TestModule root;

    root.registerBuffer("mean", Tensor({1.0f}));
    root.registerBuffer("var", Tensor({2.0f}));

    auto* first = root.registerModule<TestModule>("first");
    first->registerBuffer("mean", Tensor({3.0f}));

    auto* nested = first->registerModule<TestModule>("nested");
    nested->registerBuffer("mean", Tensor({4.0f}));

    auto* second = root.registerModule<TestModule>("second");
    second->registerBuffer("mean", Tensor({5.0f}));

    auto buffers = root.namedBuffers();

    ASSERT_EQ(buffers.size(), 5u);

    EXPECT_EQ(buffers[0].first, "mean");
    EXPECT_EQ(buffers[1].first, "var");
    EXPECT_EQ(buffers[2].first, "first.mean");
    EXPECT_EQ(buffers[3].first, "first.nested.mean");
    EXPECT_EQ(buffers[4].first, "second.mean");

    for (std::size_t i = 0; i < buffers.size(); ++i) {
        EXPECT_FLOAT_EQ(buffers[i].second.data().scalar<float>(), static_cast<float>(i + 1));
    }
}

TEST(ModuleTest, ParameterAndBufferDiscoveryRemainSeparate) {
    TestModule root;

    root.registerParameter("weight", Tensor({1.0f}, true));
    root.registerBuffer("mean", Tensor({2.0f}));

    auto* child = root.registerModule<TestModule>("child");

    child->registerParameter("weight", Tensor({3.0f}, true));
    child->registerBuffer("mean", Tensor({4.0f}));

    auto params = root.parameters();
    auto named_params = root.namedParameters();
    auto buffers = root.namedBuffers();

    ASSERT_EQ(params.size(), 2u);
    ASSERT_EQ(named_params.size(), 2u);
    ASSERT_EQ(buffers.size(), 2u);

    EXPECT_EQ(named_params[0].first, "weight");
    EXPECT_EQ(named_params[1].first, "child.weight");

    EXPECT_EQ(buffers[0].first, "mean");
    EXPECT_EQ(buffers[1].first, "child.mean");

    EXPECT_FLOAT_EQ(params[0].data().scalar<float>(), 1.0f);
    EXPECT_FLOAT_EQ(params[1].data().scalar<float>(), 3.0f);
    EXPECT_FLOAT_EQ(buffers[0].second.data().scalar<float>(), 2.0f);
    EXPECT_FLOAT_EQ(buffers[1].second.data().scalar<float>(), 4.0f);
}

TEST(ModuleTest, NamedBuffersReturnsEmptyWithoutBuffers) {
    TestModule root;

    root.registerModule<ParameterModule>("child", 1.0f);

    EXPECT_TRUE(root.namedBuffers().empty());
}

TEST(ModuleTest, DiscoversBatchNormBuffersInNestedSequential) {
    Sequential model(Linear(4, 4), BatchNorm1D(4));

    model.add(std::make_unique<Sequential>(BatchNorm2D(4), BatchNorm2D(4)));

    auto buffers = model.namedBuffers();

    ASSERT_EQ(buffers.size(), 6u);

    EXPECT_EQ(buffers[0].first, "1.running_mean");
    EXPECT_EQ(buffers[1].first, "1.running_var");
    EXPECT_EQ(buffers[2].first, "2.0.running_mean");
    EXPECT_EQ(buffers[3].first, "2.0.running_var");
    EXPECT_EQ(buffers[4].first, "2.1.running_mean");
    EXPECT_EQ(buffers[5].first, "2.1.running_var");

    EXPECT_EQ(model.parameters().size(), 8u);

    for (const auto& [name, buffer] : buffers) {
        EXPECT_FALSE(buffer.requires_grad());
        EXPECT_EQ(buffer.shape(), af::dim4(1, 4));
    }
}
#include "neuro/nn/Module.hpp"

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
    using Module::registerModule;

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
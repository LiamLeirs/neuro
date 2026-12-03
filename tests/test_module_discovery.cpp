#include "TestUtils.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace neuro;
using namespace neuro::nn;
using neuro::testing::expectArrayNear;

// ==================== Test Helpers ====================

namespace {

class LeafModule : public Module {
public:
    std::string typeName() const override {
        return "LeafModule";
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input * 2.0f;
    }
};

class BlockModule : public Module {
public:
    BlockModule() {
        first_ = registerModule<LeafModule>("first");
        second_ = registerModule<LeafModule>("second");
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return (*second_)((*first_)(input));
    }

private:
    LeafModule* first_;
    LeafModule* second_;
};

class TestModel : public Module {
public:
    TestModel() {
        block1_ = registerModule<BlockModule>("block1");
        block2_ = registerModule<BlockModule>("block2");
        classifier_ = registerModule<LeafModule>("classifier");
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return (*classifier_)((*block2_)((*block1_)(input)));
    }

private:
    BlockModule* block1_;
    BlockModule* block2_;
    LeafModule* classifier_;
};

template <typename ModuleType>
std::vector<std::string>
extractNames(const std::vector<std::pair<std::string, ModuleType*>>& modules) {

    std::vector<std::string> names;
    names.reserve(modules.size());

    for (const auto& [name, module] : modules) {
        names.push_back(name);
    }

    return names;
}

} // namespace

// ==================== Named Children ====================

TEST(ModuleDiscoveryTest, LeafHasNoChildren) {
    LeafModule module;

    EXPECT_TRUE(module.namedChildren().empty());
}

TEST(ModuleDiscoveryTest, NamedChildrenReturnsImmediateChildren) {
    TestModel model;

    const auto children = model.namedChildren();

    ASSERT_EQ(children.size(), 3u);

    EXPECT_EQ(children[0].first, "block1");
    EXPECT_EQ(children[1].first, "block2");
    EXPECT_EQ(children[2].first, "classifier");
}

TEST(ModuleDiscoveryTest, NamedChildrenReturnsValidPointers) {
    TestModel model;

    const auto children = model.namedChildren();

    ASSERT_EQ(children.size(), 3u);

    for (const auto& [name, module] : children) {
        ASSERT_NE(module, nullptr);
        EXPECT_EQ(module, &model.getSubmodule(name));
    }
}

TEST(ModuleDiscoveryTest, ConstNamedChildren) {
    const TestModel model;

    const auto children = model.namedChildren();

    EXPECT_EQ(extractNames(children), (std::vector<std::string>{"block1", "block2", "classifier"}));
}

// ==================== Named Modules ====================

TEST(ModuleDiscoveryTest, LeafNamedModulesIncludesRoot) {
    LeafModule module;

    const auto modules = module.namedModules();

    ASSERT_EQ(modules.size(), 1u);

    EXPECT_EQ(modules[0].first, "");
    EXPECT_EQ(modules[0].second, &module);
}

TEST(ModuleDiscoveryTest, NamedModulesIncludesRoot) {
    TestModel model;

    const auto modules = model.namedModules();

    ASSERT_FALSE(modules.empty());

    EXPECT_EQ(modules.front().first, "");
    EXPECT_EQ(modules.front().second, &model);
}

TEST(ModuleDiscoveryTest, NamedModulesDepthFirstOrder) {
    TestModel model;

    const auto modules = model.namedModules();

    const std::vector<std::string> expected = {
        "",       "block1",       "block1.first",  "block1.second",
        "block2", "block2.first", "block2.second", "classifier"};

    EXPECT_EQ(extractNames(modules), expected);
}

TEST(ModuleDiscoveryTest, NamedModulesReturnsAllModules) {
    TestModel model;

    EXPECT_EQ(model.namedModules().size(), 8u);
}

TEST(ModuleDiscoveryTest, NamedModulesReturnsValidPointers) {
    TestModel model;

    for (const auto& [name, module] : model.namedModules()) {
        ASSERT_NE(module, nullptr);
        EXPECT_EQ(module, &model.getSubmodule(name));
    }
}

TEST(ModuleDiscoveryTest, NamedModulesRelativeToSubmodule) {
    TestModel model;

    auto& block = model.getSubmodule("block1");

    const auto modules = block.namedModules();

    EXPECT_EQ(extractNames(modules), (std::vector<std::string>{"", "first", "second"}));

    EXPECT_EQ(modules.front().second, &block);
}

TEST(ModuleDiscoveryTest, ConstAndMutableNamedModulesAgree) {
    TestModel model;
    const Module& const_model = model;

    const auto mutable_modules = model.namedModules();
    const auto const_modules = const_model.namedModules();

    ASSERT_EQ(mutable_modules.size(), const_modules.size());

    for (std::size_t i = 0; i < mutable_modules.size(); ++i) {
        EXPECT_EQ(mutable_modules[i].first, const_modules[i].first);

        EXPECT_EQ(mutable_modules[i].second, const_modules[i].second);
    }
}

// ==================== Submodule Lookup ====================

TEST(ModuleDiscoveryTest, EmptyPathReturnsRoot) {
    TestModel model;

    EXPECT_EQ(&model.getSubmodule(""), &model);
}

TEST(ModuleDiscoveryTest, GetImmediateSubmodule) {
    TestModel model;

    auto& block = model.getSubmodule("block1");

    EXPECT_NE(dynamic_cast<BlockModule*>(&block), nullptr);
}

TEST(ModuleDiscoveryTest, GetNestedSubmodule) {
    TestModel model;

    auto& leaf = model.getSubmodule("block1.first");

    EXPECT_NE(dynamic_cast<LeafModule*>(&leaf), nullptr);
    EXPECT_EQ(leaf.typeName(), "LeafModule");
}

TEST(ModuleDiscoveryTest, GetSubmoduleRelativePath) {
    TestModel model;

    auto& block = model.getSubmodule("block1");

    EXPECT_EQ(&block.getSubmodule("first"), &model.getSubmodule("block1.first"));
}

TEST(ModuleDiscoveryTest, IdenticalLocalNamesAreIndependent) {
    TestModel model;

    auto& first = model.getSubmodule("block1.first");
    auto& second = model.getSubmodule("block2.first");

    EXPECT_NE(&first, &second);
}

TEST(ModuleDiscoveryTest, ConstGetSubmodule) {
    TestModel model;
    const Module& const_model = model;

    EXPECT_EQ(&const_model.getSubmodule("block2.second"), &model.getSubmodule("block2.second"));
}

TEST(ModuleDiscoveryTest, ConstEmptyPathReturnsRoot) {
    const TestModel model;

    EXPECT_EQ(&model.getSubmodule(""), &model);
}

// ==================== Invalid Paths ====================

TEST(ModuleDiscoveryTest, RejectsUnknownImmediateSubmodule) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("unknown"), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsUnknownNestedSubmodule) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("block1.unknown"), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsLeadingPeriod) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule(".block1"), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsTrailingPeriod) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("block1."), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsConsecutivePeriods) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("block1..first"), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsPeriodOnly) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("."), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, RejectsTraversalBeyondLeaf) {
    TestModel model;

    EXPECT_THROW(model.getSubmodule("block1.first.unknown"), std::invalid_argument);
}

TEST(ModuleDiscoveryTest, ConstLookupRejectsInvalidPath) {
    const TestModel model;

    EXPECT_THROW(model.getSubmodule("block2.unknown"), std::invalid_argument);
}

// ==================== Const Correctness ====================

TEST(ModuleDiscoveryTest, ConstCorrectness) {
    using MutableModuleList = std::vector<std::pair<std::string, Module*>>;

    using ConstModuleList = std::vector<std::pair<std::string, const Module*>>;

    static_assert(
        std::is_same_v<decltype(std::declval<Module&>().namedChildren()), MutableModuleList>);

    static_assert(
        std::is_same_v<decltype(std::declval<const Module&>().namedChildren()), ConstModuleList>);

    static_assert(
        std::is_same_v<decltype(std::declval<Module&>().namedModules()), MutableModuleList>);

    static_assert(
        std::is_same_v<decltype(std::declval<const Module&>().namedModules()), ConstModuleList>);

    static_assert(std::is_same_v<decltype(std::declval<Module&>().getSubmodule("")), Module&>);

    static_assert(
        std::is_same_v<decltype(std::declval<const Module&>().getSubmodule("")), const Module&>);
}

// ==================== Forward Hook Integration ====================

TEST(ModuleDiscoveryTest, RegisterHookOnDiscoveredSubmodule) {
    TestModel model;

    Tensor input({1.0f, 2.0f, 3.0f});
    Tensor expected({8.0f, 16.0f, 24.0f});

    auto& target = model.getSubmodule("block2.first");

    int calls = 0;

    auto handle =
        target.registerForwardHook([&](const Module& module, const Tensor&, const Tensor& output) {
            ++calls;

            EXPECT_EQ(&module, &target);
            expectArrayNear(output.data(), expected.data());
        });

    model(input);

    EXPECT_EQ(calls, 1);

    handle.remove();

    model(input);

    EXPECT_EQ(calls, 1);
}

TEST(ModuleDiscoveryTest, RegisterHooksThroughNamedModules) {
    TestModel model;

    Tensor input({1.0f});

    std::vector<std::string> execution_order;
    std::vector<HookHandle> handles;

    for (const auto& [name, module] : model.namedModules()) {
        handles.push_back(
            module->registerForwardHook([&, name](const Module&, const Tensor&, const Tensor&) {
                execution_order.push_back(name);
            }));
    }

    const auto output = model(input);

    const std::vector<std::string> expected = {
        "block1.first",  "block1.second", "block1",     "block2.first",
        "block2.second", "block2",        "classifier", ""};

    EXPECT_EQ(execution_order, expected);

    expectArrayNear(output.data(), af::dim4(1), {32.0f});

    for (auto& handle : handles) {
        handle.remove();
    }

    execution_order.clear();

    model(input);

    EXPECT_TRUE(execution_order.empty());
}
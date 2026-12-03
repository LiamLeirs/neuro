#include "TestUtils.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"
#include "neuro/nn/Sequential.hpp"

#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace neuro;
using namespace neuro::nn;
using neuro::testing::expectArrayNear;

// ==================== Test Helpers ====================

namespace {

class TestModule : public Module {
public:
    std::size_t forwardCalls() const noexcept {
        return forward_calls_;
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        ++forward_calls_;
        return input * 2.0f;
    }

private:
    mutable std::size_t forward_calls_ = 0;
};

class NestedModule : public Module {
public:
    NestedModule() {
        child_ = registerModule<TestModule>("child");
    }

    TestModule& child() noexcept {
        return *child_;
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return child_->forward(input) + input;
    }

private:
    TestModule* child_;
};

} // namespace

// ==================== Forward Hooks ====================

TEST(ModuleHooksTest, ReceivesCorrectModuleInputAndOutput) {
    TestModule module;
    Tensor input({1.0f, 2.0f, 3.0f});
    Tensor expected({2.0f, 4.0f, 6.0f});

    bool called = false;

    auto handle =
        module.registerForwardHook([&](const Module& m, const Tensor& x, const Tensor& y) {
            called = true;

            EXPECT_EQ(&m, &module);
            expectArrayNear(x.data(), input.data());
            expectArrayNear(y.data(), expected.data());
        });

    const auto output = module(input);

    EXPECT_TRUE(called);
    expectArrayNear(output.data(), expected.data());
}

TEST(ModuleHooksTest, ForwardExecutesExactlyOnce) {
    TestModule module;
    Tensor input({1.0f, 2.0f});

    int hook_calls = 0;

    auto callback = [&](const Module&, const Tensor&, const Tensor&) { ++hook_calls; };

    auto h1 = module.registerForwardHook(callback);
    auto h2 = module.registerForwardHook(callback);
    auto h3 = module.registerForwardHook(callback);

    module(input);

    EXPECT_EQ(module.forwardCalls(), 1u);
    EXPECT_EQ(hook_calls, 3);
}

TEST(ModuleHooksTest, HooksExecuteInRegistrationOrder) {
    TestModule module;
    Tensor input({1.0f});

    std::vector<int> order;

    auto h1 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(1); });

    auto h2 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(2); });

    auto h3 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(3); });

    module(input);

    EXPECT_EQ(order, (std::vector<int>{1, 2, 3}));
}

TEST(ModuleHooksTest, HooksExecuteOnEveryForward) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    auto handle =
        module.registerForwardHook([&](const Module&, const Tensor&, const Tensor&) { ++calls; });

    module(input);
    module(input);
    module(input);

    EXPECT_EQ(calls, 3);
    EXPECT_EQ(module.forwardCalls(), 3u);
}

TEST(ModuleHooksTest, BothForwardPathsTriggerHooks) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    auto handle =
        module.registerForwardHook([&](const Module&, const Tensor&, const Tensor&) { ++calls; });

    module.forward(input);

    EXPECT_EQ(calls, 1);
    EXPECT_EQ(module.forwardCalls(), 1u);

    module(input);

    EXPECT_EQ(calls, 2);
    EXPECT_EQ(module.forwardCalls(), 2u);
}

// ==================== Hook Removal ====================

TEST(ModuleHooksTest, RemoveHook) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    auto handle =
        module.registerForwardHook([&](const Module&, const Tensor&, const Tensor&) { ++calls; });

    module(input);
    EXPECT_EQ(calls, 1);

    handle.remove();

    module(input);
    EXPECT_EQ(calls, 1);
}

TEST(ModuleHooksTest, RemoveOnlySelectedHook) {
    TestModule module;
    Tensor input({1.0f});

    std::vector<int> order;

    auto h1 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(1); });

    auto h2 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(2); });

    auto h3 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(3); });

    h2.remove();

    module(input);

    EXPECT_EQ(order, (std::vector<int>{1, 3}));
}

TEST(ModuleHooksTest, RemoveHookTwice) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    auto handle =
        module.registerForwardHook([&](const Module&, const Tensor&, const Tensor&) { ++calls; });

    EXPECT_NO_THROW(handle.remove());
    EXPECT_NO_THROW(handle.remove());

    module(input);

    EXPECT_EQ(calls, 0);
}

TEST(ModuleHooksTest, RegisterAfterRemovalDoesNotCollide) {
    TestModule module;
    Tensor input({1.0f});

    std::vector<int> order;

    auto h1 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(1); });

    auto h2 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(2); });

    auto h3 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(3); });

    h2.remove();

    auto h4 = module.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(4); });

    module(input);

    EXPECT_EQ(order, (std::vector<int>{1, 3, 4}));

    order.clear();

    // An old handle must not remove a newly registered hook.
    h2.remove();

    module(input);

    EXPECT_EQ(order, (std::vector<int>{1, 3, 4}));
}

// ==================== Handle Lifetime ====================

TEST(ModuleHooksTest, RemoveAfterModuleDestruction) {
    auto module = std::make_unique<TestModule>();

    auto handle = module->registerForwardHook([](const Module&, const Tensor&, const Tensor&) {});

    module.reset();

    EXPECT_NO_THROW(handle.remove());
}

TEST(ModuleHooksTest, HandleDestructionDoesNotRemoveHook) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    {
        auto handle = module.registerForwardHook(
            [&](const Module&, const Tensor&, const Tensor&) { ++calls; });
    }

    module(input);

    EXPECT_EQ(calls, 1);
}

TEST(ModuleHooksTest, CopiedHandleRemovesSameHook) {
    TestModule module;
    Tensor input({1.0f});

    int calls = 0;

    auto handle =
        module.registerForwardHook([&](const Module&, const Tensor&, const Tensor&) { ++calls; });

    auto copied_handle = handle;

    copied_handle.remove();

    module(input);

    EXPECT_EQ(calls, 0);
    EXPECT_NO_THROW(handle.remove());
}

// ==================== Move Semantics ====================

TEST(ModuleHooksTest, HandleSurvivesModuleMoveConstruction) {
    TestModule original;
    Tensor input({1.0f});

    int calls = 0;
    const Module* observed_module = nullptr;

    auto handle = original.registerForwardHook([&](const Module& m, const Tensor&, const Tensor&) {
        ++calls;
        observed_module = &m;
    });

    TestModule moved(std::move(original));

    moved(input);

    EXPECT_EQ(calls, 1);
    EXPECT_EQ(observed_module, &moved);

    handle.remove();

    moved(input);

    EXPECT_EQ(calls, 1);
}

TEST(ModuleHooksTest, HandleSurvivesModuleMoveAssignment) {
    TestModule original;
    TestModule destination;
    Tensor input({1.0f});

    int original_calls = 0;
    int destination_calls = 0;

    auto original_handle = original.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { ++original_calls; });

    auto destination_handle = destination.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { ++destination_calls; });

    destination = std::move(original);

    // The old destination registry no longer exists.
    EXPECT_NO_THROW(destination_handle.remove());

    destination(input);

    EXPECT_EQ(original_calls, 1);
    EXPECT_EQ(destination_calls, 0);

    original_handle.remove();

    destination(input);

    EXPECT_EQ(original_calls, 1);
}

// ==================== Nested Modules ====================

TEST(ModuleHooksTest, NestedDirectForwardTriggersHooks) {
    NestedModule model;
    Tensor input({1.0f, 2.0f, 3.0f});
    Tensor expected({3.0f, 6.0f, 9.0f});

    std::vector<int> order;

    auto child_handle = model.child().registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(1); });

    auto parent_handle = model.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { order.push_back(2); });

    const auto output = model.forward(input);

    EXPECT_EQ(order, (std::vector<int>{1, 2}));
    EXPECT_EQ(model.child().forwardCalls(), 1u);

    expectArrayNear(output.data(), expected.data());
}

TEST(ModuleHooksTest, NestedModuleHooks) {
    NestedModule model;
    Tensor input({1.0f, 2.0f, 3.0f});

    Tensor expected_child({2.0f, 4.0f, 6.0f});
    Tensor expected_model({3.0f, 6.0f, 9.0f});

    std::vector<int> order;

    auto parent_handle =
        model.registerForwardHook([&](const Module& m, const Tensor& x, const Tensor& y) {
            order.push_back(2);

            EXPECT_EQ(&m, &model);
            expectArrayNear(x.data(), input.data());
            expectArrayNear(y.data(), expected_model.data());
        });

    auto child_handle =
        model.child().registerForwardHook([&](const Module& m, const Tensor& x, const Tensor& y) {
            order.push_back(1);

            EXPECT_EQ(&m, &model.child());
            expectArrayNear(x.data(), input.data());
            expectArrayNear(y.data(), expected_child.data());
        });

    const auto output = model(input);

    EXPECT_EQ(order, (std::vector<int>{1, 2}));
    EXPECT_EQ(model.child().forwardCalls(), 1u);

    expectArrayNear(output.data(), expected_model.data());
}

TEST(ModuleHooksTest, HooksAreIndependentBetweenModules) {
    TestModule first;
    TestModule second;
    Tensor input({1.0f});

    int first_calls = 0;
    int second_calls = 0;

    auto h1 = first.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { ++first_calls; });

    auto h2 = second.registerForwardHook(
        [&](const Module&, const Tensor&, const Tensor&) { ++second_calls; });

    first(input);

    EXPECT_EQ(first_calls, 1);
    EXPECT_EQ(second_calls, 0);

    second(input);

    EXPECT_EQ(first_calls, 1);
    EXPECT_EQ(second_calls, 1);

    h1.remove();

    first(input);
    second(input);

    EXPECT_EQ(first_calls, 1);
    EXPECT_EQ(second_calls, 2);
}

// ==================== Training and Evaluation ====================

TEST(ModuleHooksTest, HooksExecuteInTrainingAndEvaluationMode) {
    TestModule module;
    Tensor input({1.0f});

    std::vector<bool> modes;

    auto handle = module.registerForwardHook(
        [&](const Module& m, const Tensor&, const Tensor&) { modes.push_back(m.isTraining()); });

    module.train();
    module(input);

    module.eval();
    module(input);

    EXPECT_EQ(modes, (std::vector<bool>{true, false}));
}

// ==================== Validation ====================

TEST(ModuleHooksTest, RejectsEmptyCallback) {
    TestModule module;

    EXPECT_THROW(module.registerForwardHook(HookCallback{}), std::invalid_argument);
}

TEST(ModuleHooksTest, NoHooksPreservesForwardBehavior) {
    TestModule module;
    Tensor input({1.0f, 2.0f, 3.0f});
    Tensor expected({2.0f, 4.0f, 6.0f});

    const auto output = module(input);

    EXPECT_EQ(module.forwardCalls(), 1u);
    expectArrayNear(output.data(), expected.data());
}

TEST(ModuleHooksTest, HookExceptionPropagates) {
    TestModule module;
    Tensor input({1.0f});

    auto handle = module.registerForwardHook([](const Module&, const Tensor&, const Tensor&) {
        throw std::runtime_error("Hook failed");
    });

    EXPECT_THROW(module(input), std::runtime_error);
    EXPECT_EQ(module.forwardCalls(), 1u);
}
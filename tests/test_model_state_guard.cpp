#include "TestUtils.hpp"
#include "neuro/GradMode.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/detail/ModelStateGuard.hpp"
#include "neuro/nn/Module.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>

using namespace neuro;
using namespace neuro::nn;
using namespace neuro::detail;
using neuro::testing::expectArrayNear;

namespace {

class GuardTestLayer : public Module {
public:
    GuardTestLayer() : weight_(registerParameter("weight", Tensor({2.0f}, true))) {}

    Tensor weight() const {
        return weight_;
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input * weight_;
    }

private:
    Tensor weight_;
};

class GuardTestModel : public Module {
public:
    GuardTestModel() {
        first_ = registerModule<GuardTestLayer>("first");
        second_ = registerModule<GuardTestLayer>("second");
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return (*second_)((*first_)(input));
    }

private:
    GuardTestLayer* first_;
    GuardTestLayer* second_;
};

} // namespace

// ==================== Training Modes ====================

TEST(ModelStateGuardTest, SwitchesModelToEvaluationMode) {
    GuardTestModel model;
    model.train();

    ModelStateGuard guard(model);

    for (const auto& [name, module] : model.namedModules()) {
        EXPECT_FALSE(module->isTraining()) << name;
    }
}

TEST(ModelStateGuardTest, RestoresTrainingMode) {
    GuardTestModel model;
    model.train();

    {
        ModelStateGuard guard(model);
        EXPECT_FALSE(model.isTraining());
    }

    for (const auto& [name, module] : model.namedModules()) {
        EXPECT_TRUE(module->isTraining()) << name;
    }
}

TEST(ModelStateGuardTest, PreservesEvaluationMode) {
    GuardTestModel model;
    model.eval();

    {
        ModelStateGuard guard(model);
        EXPECT_FALSE(model.isTraining());
    }

    for (const auto& [name, module] : model.namedModules()) {
        EXPECT_FALSE(module->isTraining()) << name;
    }
}

TEST(ModelStateGuardTest, RestoresMixedTrainingModes) {
    GuardTestModel model;
    model.train();

    model.getSubmodule("first").eval();

    {
        ModelStateGuard guard(model);

        EXPECT_FALSE(model.isTraining());
        EXPECT_FALSE(model.getSubmodule("first").isTraining());
        EXPECT_FALSE(model.getSubmodule("second").isTraining());
    }

    EXPECT_TRUE(model.isTraining());
    EXPECT_FALSE(model.getSubmodule("first").isTraining());
    EXPECT_TRUE(model.getSubmodule("second").isTraining());
}

// ==================== Gradient Preservation ====================

TEST(ModelStateGuardTest, ClearsParameterGradientsInsideScope) {
    GuardTestLayer model;

    auto weight = model.weight();
    weight.setGrad(af::constant(5.0f, weight.shape(), f32));

    ModelStateGuard guard(model);

    EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 0.0f);
}

TEST(ModelStateGuardTest, RestoresExistingParameterGradients) {
    GuardTestLayer model;

    auto weight = model.weight();
    weight.setGrad(af::constant(5.0f, weight.shape(), f32));

    {
        ModelStateGuard guard(model);

        Tensor x({3.0f});
        auto output = model(x);

        output.backward();

        EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 3.0f);
    }

    EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 5.0f);
}

TEST(ModelStateGuardTest, RestoresInitiallyZeroGradients) {
    GuardTestLayer model;

    auto weight = model.weight();

    {
        ModelStateGuard guard(model);

        Tensor x({3.0f});
        auto output = model(x);

        output.backward();

        EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 3.0f);
    }

    EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 0.0f);
}

TEST(ModelStateGuardTest, RestoresMultipleParameterGradients) {
    GuardTestModel model;

    auto parameters = model.parameters();

    ASSERT_EQ(parameters.size(), 2);

    parameters[0].setGrad(af::constant(5.0f, parameters[0].shape(), f32));

    parameters[1].setGrad(af::constant(9.0f, parameters[1].shape(), f32));

    {
        ModelStateGuard guard(model);

        Tensor x({3.0f});
        auto output = model(x);

        output.backward();

        EXPECT_FLOAT_EQ(parameters[0].grad().scalar<float>(), 6.0f);

        EXPECT_FLOAT_EQ(parameters[1].grad().scalar<float>(), 6.0f);
    }

    EXPECT_FLOAT_EQ(parameters[0].grad().scalar<float>(), 5.0f);

    EXPECT_FLOAT_EQ(parameters[1].grad().scalar<float>(), 9.0f);
}

TEST(ModelStateGuardTest, DoesNotModifyParameterValues) {
    GuardTestModel model;

    const auto parameters = model.parameters();

    std::vector<af::array> original;

    for (const auto& parameter : parameters) {
        original.push_back(parameter.data().copy());
    }

    {
        ModelStateGuard guard(model);

        Tensor x({3.0f});
        auto output = model(x);

        output.backward();
    }

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        expectArrayNear(parameters[i].data(), original[i]);
    }
}

// ==================== GradMode ====================

TEST(ModelStateGuardTest, EnablesGradientsInsideNoGradGuard) {
    GuardTestLayer model;
    NoGradGuard no_grad;

    ASSERT_FALSE(GradMode::isEnabled());

    {
        ModelStateGuard guard(model);

        EXPECT_TRUE(GradMode::isEnabled());

        Tensor x({3.0f});
        auto output = model(x);

        EXPECT_TRUE(output.requires_grad());
    }

    EXPECT_FALSE(GradMode::isEnabled());
}

TEST(ModelStateGuardTest, PreservesEnabledGradMode) {
    GuardTestLayer model;

    ASSERT_TRUE(GradMode::isEnabled());

    {
        ModelStateGuard guard(model);
        EXPECT_TRUE(GradMode::isEnabled());
    }

    EXPECT_TRUE(GradMode::isEnabled());
}

// ==================== Exception Safety ====================

TEST(ModelStateGuardTest, RestoresStateAfterException) {
    GuardTestLayer model;
    model.train();

    auto weight = model.weight();

    weight.setGrad(af::constant(7.0f, weight.shape(), f32));

    NoGradGuard no_grad;

    EXPECT_THROW(
        {
            ModelStateGuard guard(model);

            Tensor x({3.0f});
            auto output = model(x);

            output.backward();

            throw std::runtime_error("Simulated failure");
        },
        std::runtime_error);

    EXPECT_TRUE(model.isTraining());
    EXPECT_FALSE(GradMode::isEnabled());
    EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 7.0f);
}

// ==================== Nested Guards ====================

TEST(ModelStateGuardTest, SupportsNestedGuards) {
    GuardTestLayer model;
    model.train();

    auto weight = model.weight();

    weight.setGrad(af::constant(5.0f, weight.shape(), f32));

    {
        ModelStateGuard outer(model);

        weight.setGrad(af::constant(3.0f, weight.shape(), f32));

        {
            ModelStateGuard inner(model);

            EXPECT_FALSE(model.isTraining());
            EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 0.0f);
        }

        EXPECT_FALSE(model.isTraining());
        EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 3.0f);
    }

    EXPECT_TRUE(model.isTraining());
    EXPECT_FLOAT_EQ(weight.grad().scalar<float>(), 5.0f);
}

TEST(ModelStateGuardTest, NonCopyableAndNonMovable) {
    static_assert(!std::is_copy_constructible_v<ModelStateGuard>);

    static_assert(!std::is_copy_assignable_v<ModelStateGuard>);

    static_assert(!std::is_move_constructible_v<ModelStateGuard>);

    static_assert(!std::is_move_assignable_v<ModelStateGuard>);
}
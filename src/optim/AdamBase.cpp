
#include "neuro/optim/AdamBase.hpp"

#include "neuro/Tensor.hpp"
#include "neuro/optim/OptimizerState.hpp"

#include <arrayfire.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace neuro {

void AdamBase::validateHyperparameters(double b1, double b2, double eps, double weight_decay) {
    if (!std::isfinite(b1) || !std::isfinite(b2) || b1 < 0.0 || b1 >= 1.0 || b2 < 0.0 ||
        b2 >= 1.0) {
        throw std::invalid_argument("Beta values must be finite and in [0, 1)");
    }

    if (!std::isfinite(eps) || eps <= 0.0) {
        throw std::invalid_argument("Epsilon must be positive and finite");
    }

    if (!std::isfinite(weight_decay) || weight_decay < 0.0) {
        throw std::invalid_argument("Weight decay must be non-negative and finite");
    }
}

AdamBase::AdamBase(std::vector<Tensor> parameters, double lr, double b1, double b2, double eps,
                   double weight_decay)
    : Optimizer(std::move(parameters), lr), b1_(b1), b2_(b2), eps_(eps),
      weight_decay_(weight_decay) {
    validateHyperparameters(b1_, b2_, eps_, weight_decay_);

    m_.reserve(parameters_.size());
    v_.reserve(parameters_.size());

    for (const auto& param : parameters_) {
        m_.push_back(af::constant(0, param.shape(), param.data().type()));
        v_.push_back(af::constant(0, param.shape(), param.data().type()));
    }
}

void AdamBase::stepImpl(bool decoupled_weight_decay) {
    if (t_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("Adam step counter overflow");
    }

    ++t_;

    const double d1 = 1 - std::pow(b1_, t_);
    const double d2 = 1 - std::pow(b2_, t_);

    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        if (!requiresGrad(parameters_[i]))
            continue;

        af::array effective_grad = grad(parameters_[i]);

        if (weight_decay_ != 0.0 && !decoupled_weight_decay) {
            effective_grad = effective_grad + weight_decay_ * data(parameters_[i]);
        }

        m_[i] = b1_ * m_[i] + (1 - b1_) * effective_grad;
        v_[i] = b2_ * v_[i] + (1 - b2_) * effective_grad * effective_grad;

        af::array m_t = m_[i] / d1;
        af::array v_t = v_[i] / d2;

        if (weight_decay_ != 0.0 && decoupled_weight_decay) {
            data(parameters_[i]) = data(parameters_[i]) * (1 - lr_ * weight_decay_);
        }

        data(parameters_[i]) -= lr_ * m_t / (af::sqrt(v_t) + eps_);
    }

    materializeState();
}

void AdamBase::materializeState() const {
    Optimizer::materializeState();

    for (std::size_t i = 0; i < m_.size(); ++i) {
        af::eval(m_[i]);
        af::eval(v_[i]);
    }
}

OptimizerState AdamBase::stateDict() const {
    OptimizerState state;

    state.type = optimizerType();
    state.parameters = parameterSpecs();

    state.scalars = {{"lr", lr_},
                     {"beta1", b1_},
                     {"beta2", b2_},
                     {"eps", eps_},
                     {"weight_decay", weight_decay_}};

    state.integers["step"] = t_;

    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        const auto suffix = std::to_string(i);

        state.tensors.emplace("m." + suffix, Tensor(m_[i].copy()));
        state.tensors.emplace("v." + suffix, Tensor(v_[i].copy()));
    }

    return state;
}

void AdamBase::loadStateDict(const OptimizerState& state) {
    if (state.type != optimizerType()) {
        throw std::invalid_argument("Optimizer state type mismatch");
    }

    validateParameterSpecs(state.parameters);

    if (state.scalars.size() != 5 || !state.scalars.contains("lr") ||
        !state.scalars.contains("beta1") || !state.scalars.contains("beta2") ||
        !state.scalars.contains("eps") || !state.scalars.contains("weight_decay")) {
        throw std::invalid_argument("Invalid Adam scalar state");
    }

    if (state.integers.size() != 1 || !state.integers.contains("step")) {
        throw std::invalid_argument("Invalid Adam integer state");
    }

    if (state.tensors.size() != 2 * parameters_.size()) {
        throw std::invalid_argument("Invalid Adam moment tensor count");
    }

    const double lr = state.scalars.at("lr");
    const double b1 = state.scalars.at("beta1");
    const double b2 = state.scalars.at("beta2");
    const double eps = state.scalars.at("eps");
    const double weight_decay = state.scalars.at("weight_decay");
    const auto step = state.integers.at("step");

    if (!std::isfinite(lr) || lr < 0.0) {
        throw std::invalid_argument("Invalid learning rate in Adam state");
    }

    validateHyperparameters(b1, b2, eps, weight_decay);

    if (step > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Adam step counter exceeds supported range");
    }

    // Prepare independent moment arrays before modifying the optimizer.
    std::vector<af::array> new_m;
    std::vector<af::array> new_v;

    new_m.reserve(parameters_.size());
    new_v.reserve(parameters_.size());

    for (std::size_t i = 0; i < parameters_.size(); ++i) {
        const auto suffix = std::to_string(i);
        const auto m_key = "m." + suffix;
        const auto v_key = "v." + suffix;

        if (!state.tensors.contains(m_key) || !state.tensors.contains(v_key)) {
            throw std::invalid_argument("Missing Adam moments for parameter " + suffix);
        }

        const auto& m = state.tensors.at(m_key);
        const auto& v = state.tensors.at(v_key);
        const auto& param = parameters_[i];

        if (m.shape() != param.shape() || v.shape() != param.shape()) {
            throw std::invalid_argument("Adam moment shape mismatch for parameter " + suffix);
        }

        if (m.data().type() != param.data().type() || v.data().type() != param.data().type()) {
            throw std::invalid_argument("Adam moment dtype mismatch for parameter " + suffix);
        }

        new_m.push_back(m.data().copy());
        new_v.push_back(v.data().copy());
    }

    // All validation and potentially throwing copies have completed.
    setLearningRate(lr);
    b1_ = b1;
    b2_ = b2;
    eps_ = eps;
    weight_decay_ = weight_decay;
    t_ = static_cast<std::size_t>(step);

    m_ = std::move(new_m);
    v_ = std::move(new_v);
}

} // namespace neuro

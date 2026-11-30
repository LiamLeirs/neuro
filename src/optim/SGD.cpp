#include "neuro/optim/SGD.hpp"

#include "neuro/optim/Optimizer.hpp"
#include "neuro/optim/OptimizerState.hpp"

#include <cmath>
#include <stdexcept>

namespace neuro {

SGD::SGD(std::vector<Tensor> parameters, double lr, double weight_decay)
    : Optimizer(std::move(parameters), lr), weight_decay_(weight_decay) {
    if (weight_decay_ < 0 || !std::isfinite(weight_decay_)) {
        throw std::invalid_argument("Weight decay must be non-negative and finite");
    }
};

void SGD::step() {
    for (auto& param : parameters_) {
        if (!requiresGrad(param))
            continue;
        if (weight_decay_ == 0.0) {
            data(param) -= lr_ * grad(param);
        } else {
            data(param) -= lr_ * (grad(param) + weight_decay_ * data(param));
        }
    }
};

OptimizerState SGD::stateDict() const {
    OptimizerState state;
    state.type = "SGD";
    state.scalars["lr"] = lr_;
    state.scalars["weight_decay"] = weight_decay_;
    state.parameters = parameterSpecs();
    return state;
}

void SGD::loadStateDict(const OptimizerState& state) {
    if (state.type != "SGD") {
        throw std::invalid_argument("State type doesn't match SGD");
    }
    validateParameterSpecs(state.parameters);
    if (state.scalars.size() != 2 || !state.scalars.contains("lr") ||
        !state.scalars.contains("weight_decay")) {
        throw std::invalid_argument("Invalid SGD scalar state");
    }
    if (!state.integers.empty() || !state.tensors.empty()) {
        throw std::invalid_argument("Unexpected SGD integer or tensor state");
    }
    const double lr = state.scalars.at("lr");
    const double weight_decay = state.scalars.at("weight_decay");

    if (!std::isfinite(weight_decay) || weight_decay < 0.0) {
        throw std::invalid_argument("Invalid weight decay in SGD state");
    }

    setLearningRate(lr);
    weight_decay_ = weight_decay;
}

} // namespace neuro

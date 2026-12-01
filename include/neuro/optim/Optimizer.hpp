#pragma once
#include "neuro/Tensor.hpp"
#include "neuro/optim/OptimizerState.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace neuro {

class Optimizer {
public:
    Optimizer(std::vector<Tensor> parameters, double lr) : parameters_(std::move(parameters)) {
        setLearningRate(lr);
    };
    virtual void step() = 0;
    void zeroGrad() {
        for (auto& param : parameters_) {
            param.zeroGrad();
        }
    };
    virtual ~Optimizer() = default;

    double learningRate() const noexcept {
        return lr_;
    }

    void setLearningRate(double lr) {
        if (!std::isfinite(lr) || lr < 0.0) {
            throw std::invalid_argument("Learning rate must be finite and non-negative");
        }
        lr_ = lr;
    }

    virtual void materializeState() const {
        for (const auto& param : parameters_) {
            af::eval(param.data());
        }
    }

    virtual OptimizerState stateDict() const = 0;

    virtual void loadStateDict(const OptimizerState& state) = 0;

protected:
    std::vector<ParameterSpec> parameterSpecs() const {
        std::vector<ParameterSpec> specs;
        specs.reserve(parameters_.size());
        for (const auto& param : parameters_) {
            specs.emplace_back(param.shape(), param.data().type());
        }
        return specs;
    }

    void validateParameterSpecs(const std::vector<ParameterSpec>& specs) const {
        if (specs.size() != parameters_.size()) {
            throw std::invalid_argument("Specs don't match");
        }
        for (std::size_t i = 0; i < specs.size(); i++) {
            const auto& spec = specs[i];
            if (spec.shape != parameters_[i].shape() || spec.type != parameters_[i].data().type()) {
                throw std::invalid_argument("Specs don't match");
            }
        }
    }

    af::array& data(Tensor& param) {
        return param.impl_->data_;
    }

    const af::array& grad(const Tensor& param) {
        return param.impl_->grad_;
    }

    bool requiresGrad(const Tensor& param) {
        return param.requires_grad();
    }
    std::vector<Tensor> parameters_;
    double lr_;
};

} // namespace neuro

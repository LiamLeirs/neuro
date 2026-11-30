#pragma once

#include "neuro/optim/LRScheduler.hpp"
#include "neuro/optim/Optimizer.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace neuro {

class StepLR : public LRScheduler {
public:
    StepLR(Optimizer& optimizer, std::size_t step_size, double gamma = 0.1)
        : LRScheduler(optimizer), step_size_(step_size), gamma_(gamma) {
        validateHyperparameters(step_size_, gamma_);
    }

    void step() override {
        advanceEpoch();

        if (last_epoch_ % step_size_ == 0) {
            const double current_lr = optimizer_.learningRate();
            optimizer_.setLearningRate(current_lr * gamma_);
        }
    }

    SchedulerState stateDict() const override {
        SchedulerState state = commonState("StepLR");

        state.scalars["gamma"] = gamma_;
        state.integers["step_size"] = step_size_;

        return state;
    }

    void loadStateDict(const SchedulerState& state) override {
        validateCommonState(state, "StepLR");

        if (state.scalars.size() != 2 || !state.scalars.contains("gamma")) {
            throw std::invalid_argument("Invalid StepLR scalar state");
        }

        if (state.integers.size() != 2 || !state.integers.contains("step_size")) {
            throw std::invalid_argument("Invalid StepLR integer state");
        }

        const double gamma = state.scalars.at("gamma");
        const auto step_size = state.integers.at("step_size");

        if (step_size > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("StepLR step size exceeds supported range");
        }

        validateHyperparameters(static_cast<std::size_t>(step_size), gamma);

        // Apply only after all validation has succeeded.
        loadCommonState(state);

        step_size_ = static_cast<std::size_t>(step_size);
        gamma_ = gamma;
    }

private:
    static void validateHyperparameters(std::size_t step_size, double gamma) {
        if (step_size == 0) {
            throw std::invalid_argument("Step size must be greater than zero");
        }

        if (!std::isfinite(gamma) || gamma <= 0.0) {
            throw std::invalid_argument("Gamma must be positive and finite");
        }
    }

    std::size_t step_size_;
    double gamma_;
};

} // namespace neuro
#pragma once

#include "neuro/optim/LRScheduler.hpp"
#include "neuro/optim/Optimizer.hpp"

#include <cmath>
#include <stdexcept>

namespace neuro {

class ExponentialLR : public LRScheduler {
public:
    ExponentialLR(Optimizer& optimizer, double gamma) : LRScheduler(optimizer), gamma_(gamma) {
        validateHyperparameters(gamma_);
    }

    void step() override {
        advanceEpoch();

        const double current_lr = optimizer_.learningRate();
        optimizer_.setLearningRate(current_lr * gamma_);
    }

    SchedulerState stateDict() const override {
        SchedulerState state = commonState("ExponentialLR");

        state.scalars["gamma"] = gamma_;

        return state;
    }

    void loadStateDict(const SchedulerState& state) override {
        validateCommonState(state, "ExponentialLR");

        if (state.scalars.size() != 2 || !state.scalars.contains("gamma")) {
            throw std::invalid_argument("Invalid ExponentialLR scalar state");
        }

        if (state.integers.size() != 1) {
            throw std::invalid_argument("Invalid ExponentialLR integer state");
        }

        const double gamma = state.scalars.at("gamma");

        validateHyperparameters(gamma);

        // Apply only after all validation has succeeded.
        loadCommonState(state);

        gamma_ = gamma;
    }

private:
    static void validateHyperparameters(double gamma) {
        if (!std::isfinite(gamma) || gamma <= 0.0) {
            throw std::invalid_argument("Gamma must be positive and finite");
        }
    }

    double gamma_;
};

} // namespace neuro
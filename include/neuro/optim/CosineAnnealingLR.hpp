#pragma once

#include "neuro/optim/LRScheduler.hpp"
#include "neuro/optim/Optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace neuro {

class CosineAnnealingLR : public LRScheduler {
public:
    CosineAnnealingLR(Optimizer& optimizer, std::size_t t_max, double eta_min = 0.0)
        : LRScheduler(optimizer), eta_min_(eta_min), t_max_(t_max) {
        validateHyperparameters(t_max_, eta_min_, base_lr_);
    }

    void step() override {
        advanceEpoch();

        const auto t = std::min(last_epoch_, t_max_);

        const double new_lr = eta_min_ + 0.5 * (base_lr_ - eta_min_) *
                                             (1.0 + std::cos(std::numbers::pi * t / t_max_));

        optimizer_.setLearningRate(new_lr);
    }

    SchedulerState stateDict() const override {
        SchedulerState state = commonState("CosineAnnealingLR");

        state.scalars["eta_min"] = eta_min_;
        state.integers["t_max"] = t_max_;

        return state;
    }

    void loadStateDict(const SchedulerState& state) override {
        validateCommonState(state, "CosineAnnealingLR");

        if (state.scalars.size() != 2 || !state.scalars.contains("eta_min")) {
            throw std::invalid_argument("Invalid CosineAnnealingLR scalar state");
        }

        if (state.integers.size() != 2 || !state.integers.contains("t_max")) {
            throw std::invalid_argument("Invalid CosineAnnealingLR integer state");
        }

        const double eta_min = state.scalars.at("eta_min");
        const double base_lr = state.scalars.at("base_lr");
        const auto t_max = state.integers.at("t_max");

        if (t_max > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("CosineAnnealingLR t_max exceeds supported range");
        }

        validateHyperparameters(static_cast<std::size_t>(t_max), eta_min, base_lr);

        // Apply only after all validation has succeeded.
        loadCommonState(state);

        eta_min_ = eta_min;
        t_max_ = static_cast<std::size_t>(t_max);
    }

private:
    static void validateHyperparameters(std::size_t t_max, double eta_min, double base_lr) {
        if (t_max == 0) {
            throw std::invalid_argument("T-max must be greater than zero");
        }

        if (!std::isfinite(eta_min) || eta_min < 0.0) {
            throw std::invalid_argument("Eta-min must be non-negative and finite");
        }

        if (eta_min > base_lr) {
            throw std::invalid_argument("Eta-min cannot exceed base learning rate");
        }
    }

    double eta_min_;
    std::size_t t_max_;
};

} // namespace neuro
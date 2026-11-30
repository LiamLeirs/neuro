#pragma once

#include "neuro/optim/Optimizer.hpp"
#include "neuro/optim/SchedulerState.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace neuro {

class LRScheduler {
public:
    explicit LRScheduler(Optimizer& optimizer)
        : optimizer_(optimizer), base_lr_(optimizer.learningRate()) {}

    virtual ~LRScheduler() = default;

    const Optimizer& optimizer() const noexcept {
        return optimizer_;
    }

    virtual void step() = 0;

    virtual SchedulerState stateDict() const = 0;
    virtual void loadStateDict(const SchedulerState& state) = 0;

protected:
    SchedulerState commonState(const std::string& type) const {
        SchedulerState state;

        state.type = type;
        state.scalars["base_lr"] = base_lr_;
        state.integers["last_epoch"] = last_epoch_;

        return state;
    }

    void validateCommonState(const SchedulerState& state, const std::string& expected_type) const {
        if (state.type != expected_type) {
            throw std::invalid_argument("Scheduler type mismatch");
        }

        if (!state.scalars.contains("base_lr")) {
            throw std::invalid_argument("Missing scheduler base learning rate");
        }

        if (!state.integers.contains("last_epoch")) {
            throw std::invalid_argument("Missing scheduler epoch counter");
        }

        const double base_lr = state.scalars.at("base_lr");
        const auto last_epoch = state.integers.at("last_epoch");

        if (!std::isfinite(base_lr) || base_lr < 0.0) {
            throw std::invalid_argument("Invalid scheduler base learning rate");
        }

        if (last_epoch > std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("Scheduler epoch counter exceeds supported range");
        }
    }

    // Only call after validating the entire scheduler state.
    void loadCommonState(const SchedulerState& state) {
        base_lr_ = state.scalars.at("base_lr");
        last_epoch_ = static_cast<std::size_t>(state.integers.at("last_epoch"));
    }

    void advanceEpoch() {
        if (last_epoch_ == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("Scheduler epoch counter overflow");
        }

        ++last_epoch_;
    }

    Optimizer& optimizer_;
    double base_lr_;
    std::size_t last_epoch_ = 0;
};

} // namespace neuro
#pragma once

#include "neuro/detail/MetricImprovement.hpp"
#include "neuro/optim/Optimizer.hpp"
#include "neuro/optim/SchedulerState.hpp"
#include "neuro/training/PlateauMode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>

namespace neuro {

class ReduceLROnPlateau {
public:
    ReduceLROnPlateau(Optimizer& optimizer, PlateauMode mode = PlateauMode::Min,
                      double factor = 0.1, std::size_t patience = 10, double threshold = 1e-4,
                      double min_lr = 0.0)
        : optimizer_(optimizer), mode_(mode), factor_(factor), patience_(patience),
          threshold_(threshold), min_lr_(min_lr) {

        validateHyperparameters(mode_, factor_, threshold_, min_lr_);

        if (min_lr_ > optimizer_.learningRate()) {
            throw std::invalid_argument(
                "Minimum learning rate cannot exceed initial learning rate");
        }
    }

    void step(double metric) {
        if (!std::isfinite(metric)) {
            throw std::invalid_argument("Metric must be finite");
        }

        if (last_epoch_ == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("Scheduler epoch counter overflow");
        }

        ++last_epoch_;

        if (detail::isMetricBetter(metric, best_, mode_, threshold_)) {
            best_ = metric;
            bad_epochs_ = 0;
        } else {
            ++bad_epochs_;
        }

        if (bad_epochs_ > patience_) {
            const double current_lr = optimizer_.learningRate();
            const double new_lr = std::max(current_lr * factor_, min_lr_);

            if (new_lr < current_lr) {
                optimizer_.setLearningRate(new_lr);
            }

            bad_epochs_ = 0;
        }
    }

    const Optimizer& optimizer() const noexcept {
        return optimizer_;
    }

    SchedulerState stateDict() const {
        SchedulerState state;

        state.type = "ReduceLROnPlateau";

        state.scalars["factor"] = factor_;
        state.scalars["threshold"] = threshold_;
        state.scalars["min_lr"] = min_lr_;

        if (best_.has_value()) {
            state.scalars["best"] = *best_;
        }

        state.integers["mode"] = mode_ == PlateauMode::Min ? 0 : 1;

        state.integers["patience"] = patience_;
        state.integers["bad_epochs"] = bad_epochs_;
        state.integers["last_epoch"] = last_epoch_;

        return state;
    }

    void loadStateDict(const SchedulerState& state) {
        if (state.type != "ReduceLROnPlateau") {
            throw std::invalid_argument("Scheduler type mismatch");
        }

        const bool has_best = state.scalars.contains("best");

        if (state.scalars.size() != (has_best ? 4 : 3) || !state.scalars.contains("factor") ||
            !state.scalars.contains("threshold") || !state.scalars.contains("min_lr")) {
            throw std::invalid_argument("Invalid ReduceLROnPlateau scalar state");
        }

        if (state.integers.size() != 4 || !state.integers.contains("mode") ||
            !state.integers.contains("patience") || !state.integers.contains("bad_epochs") ||
            !state.integers.contains("last_epoch")) {
            throw std::invalid_argument("Invalid ReduceLROnPlateau integer state");
        }

        const double factor = state.scalars.at("factor");
        const double threshold = state.scalars.at("threshold");
        const double min_lr = state.scalars.at("min_lr");

        const auto mode_value = state.integers.at("mode");
        const auto patience = state.integers.at("patience");
        const auto bad_epochs = state.integers.at("bad_epochs");
        const auto last_epoch = state.integers.at("last_epoch");

        if (mode_value > 1) {
            throw std::invalid_argument("Invalid plateau mode");
        }

        const PlateauMode mode = mode_value == 0 ? PlateauMode::Min : PlateauMode::Max;

        validateHyperparameters(mode, factor, threshold, min_lr);

        constexpr auto max_size = std::numeric_limits<std::size_t>::max();

        if (patience > max_size || bad_epochs > max_size || last_epoch > max_size) {
            throw std::invalid_argument("Scheduler counter exceeds supported range");
        }

        std::optional<double> best;

        if (has_best) {
            best = state.scalars.at("best");

            if (!std::isfinite(*best)) {
                throw std::invalid_argument("Invalid best metric");
            }
        }

        if (has_best != (last_epoch > 0)) {
            throw std::invalid_argument("Inconsistent best metric and epoch counter");
        }

        if (bad_epochs > patience || (last_epoch == 0 && bad_epochs != 0) ||
            (last_epoch > 0 && bad_epochs >= last_epoch)) {
            throw std::invalid_argument("Invalid scheduler bad epoch counter");
        }

        // Apply only after all validation has succeeded.
        mode_ = mode;
        factor_ = factor;
        threshold_ = threshold;
        min_lr_ = min_lr;

        patience_ = static_cast<std::size_t>(patience);
        bad_epochs_ = static_cast<std::size_t>(bad_epochs);
        last_epoch_ = static_cast<std::size_t>(last_epoch);

        best_ = best;
    }

private:
    static void validateHyperparameters(PlateauMode mode, double factor, double threshold,
                                        double min_lr) {
        if (mode != PlateauMode::Min && mode != PlateauMode::Max) {
            throw std::invalid_argument("Invalid plateau mode");
        }

        if (!std::isfinite(factor) || factor <= 0.0 || factor >= 1.0) {
            throw std::invalid_argument("Factor must be finite and in (0, 1)");
        }

        if (!std::isfinite(threshold) || threshold < 0.0) {
            throw std::invalid_argument("Threshold must be finite and non-negative");
        }

        if (!std::isfinite(min_lr) || min_lr < 0.0) {
            throw std::invalid_argument("Minimum learning rate must be finite and non-negative");
        }
    }

    Optimizer& optimizer_;

    PlateauMode mode_;
    double factor_;
    std::size_t patience_;
    double threshold_;
    double min_lr_;

    std::optional<double> best_;
    std::size_t bad_epochs_ = 0;
    std::size_t last_epoch_ = 0;
};

} // namespace neuro
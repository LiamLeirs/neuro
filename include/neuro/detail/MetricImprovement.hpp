#pragma once
#include "neuro/training/PlateauMode.hpp"

#include <optional>
namespace neuro::detail {
inline bool isMetricBetter(double metric, const std::optional<double>& best, PlateauMode mode,
                           double threshold) {
    if (!best) {
        return true;
    }

    if (mode == PlateauMode::Min) {
        return metric < *best - threshold;
    }
    return metric > *best + threshold;
}
} // namespace neuro::detail
#pragma once

#include <cstddef>
#include <optional>

namespace neuro {

struct TrainingProfile {
    double data_loading = 0.0;
    double zero_grad = 0.0;
    double forward = 0.0;
    double loss = 0.0;
    double backward = 0.0;
    double optimizer_step = 0.0;
    double metrics = 0.0;

    std::size_t batches = 0;
    std::size_t samples = 0;

    [[nodiscard]] double total() const noexcept {
        return data_loading + zero_grad + forward + loss + backward + optimizer_step + metrics;
    }

    [[nodiscard]] double percentage(double duration) const noexcept {
        const double total_time = total();

        return total_time > 0.0 ? 100.0 * duration / total_time : 0.0;
    }
};

struct EpochProfile {
    TrainingProfile training;
    std::optional<TrainingProfile> validation;
};

} // namespace neuro
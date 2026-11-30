#pragma once

#include "neuro/Serialization.hpp"
#include "neuro/detail/MetricImprovement.hpp"
#include "neuro/nn/Module.hpp"
#include "neuro/training/PlateauMode.hpp"

#include <cmath>
#include <filesystem>
#include <optional>
#include <stdexcept>
namespace neuro {
class ModelCheckpoint {
public:
    ModelCheckpoint(std::filesystem::path path, PlateauMode mode = PlateauMode::Min,
                    double threshold = 0.0)
        : path_(std::move(path)), mode_(mode), threshold_(threshold) {
        if (path_.empty()) {
            throw std::invalid_argument("Path cannot be empty");
        }
        if (!std::isfinite(threshold) || threshold < 0) {
            throw std::invalid_argument("Threshold must be finite and non-negative");
        }
        switch (mode) {
        case PlateauMode::Max:
        case PlateauMode::Min:
            break;
        default:
            throw std::invalid_argument("Invalid mode");
        }
    }

    bool step(double metric, const nn::Module& model) {
        if (!std::isfinite(metric)) {
            throw std::invalid_argument("Metric must be finite");
        }
        if (detail::isMetricBetter(metric, best_, mode_, threshold_)) {
            neuro::save(model.stateDict(), path_);
            best_ = metric;
            return true;
        }
        return false;
    }

    void reset() {
        best_.reset();
    }

    std::optional<double> best() const {
        return best_;
    }

private:
    std::filesystem::path path_;
    PlateauMode mode_;
    double threshold_;
    std::optional<double> best_;
};
} // namespace neuro
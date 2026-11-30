#pragma once

#include "neuro/nn/Module.hpp"
#include "neuro/optim/OptimizerState.hpp"
#include "neuro/optim/SchedulerState.hpp"

#include <cstdint>
#include <optional>

namespace neuro {

struct TrainingCheckpoint {
    nn::StateDict model;
    OptimizerState optimizer;
    std::optional<SchedulerState> scheduler;
    std::uint64_t epoch = 0;
};

} // namespace neuro
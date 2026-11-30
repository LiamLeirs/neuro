#pragma once

#include "neuro/nn/Module.hpp"

#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

namespace neuro::nn {

struct ModuleSummary {
    std::string registration_name;
    std::string type_name;
    std::size_t trainable_params = 0;
    std::size_t non_trainable_params = 0;
    std::size_t buffer_elements = 0;
    std::vector<ModuleSummary> children;
};

struct ModelSummary {
    ModuleSummary root_module;
    std::size_t trainable_params = 0;
    std::size_t non_trainable_params = 0;
    std::size_t buffer_elements = 0;
};

ModelSummary summarize(const Module& model);

std::string formatSummary(const ModelSummary& summary);

void summary(const Module& model, std::ostream& out = std::cout);

} // namespace neuro::nn
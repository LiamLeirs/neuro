#pragma once

#include "neuro/Tensor.hpp"

#include <af/defines.h>
#include <af/dim4.hpp>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace neuro {
struct ParameterSpec {
    af::dim4 shape;
    af::dtype type;
};

struct OptimizerState {
    std::string type;
    std::map<std::string, double> scalars;
    std::map<std::string, std::uint64_t> integers;
    std::map<std::string, Tensor> tensors;
    std::vector<ParameterSpec> parameters;
};
} // namespace neuro
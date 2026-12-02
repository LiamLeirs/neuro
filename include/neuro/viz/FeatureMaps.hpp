#pragma once

#include "neuro/Tensor.hpp"

#include <cstddef>

namespace neuro::viz {

Tensor prepareFeatureMaps(const Tensor& activations, std::size_t batch_index = 0,
                          std::size_t max_channels = 64);

void showFeatureMaps(const Tensor& activations, std::size_t batch_index = 0,
                     std::size_t max_channels = 64);

} // namespace neuro::viz
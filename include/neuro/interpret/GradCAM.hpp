#pragma once

#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

#include <cstddef>
#include <string>

namespace neuro::interpret {

Tensor gradCAM(const Tensor& activations, const Tensor& gradients);

class GradCAM {
public:
    GradCAM(nn::Module& model, nn::Module& target_layer);

    GradCAM(nn::Module& model, const std::string& target_layer);

    Tensor generate(const Tensor& input, std::size_t class_index);

private:
    nn::Module& model_;
    nn::Module& target_layer_;
};

} // namespace neuro::interpret
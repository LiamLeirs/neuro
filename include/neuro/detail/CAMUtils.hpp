#pragma once

#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

#include <cstddef>

namespace neuro::detail {

struct CAMCapture {
    Tensor activations;
    Tensor gradients;
};

/// Validates that the target layer belongs to the model.
void validateTargetLayer(nn::Module& model, nn::Module& target_layer);

/// Validates activation and gradient compatibility.
void validateCAMInputs(const Tensor& activations, const Tensor& gradients);

/// Captures target-layer activations and class-specific gradients.
/// Preserves model training state, parameter gradients and grad mode.
CAMCapture captureCAM(nn::Module& model, nn::Module& target_layer, const Tensor& input,
                      std::size_t class_index);

/// Applies ReLU and per-sample spatial min-max normalization.
/// Expected shape: (N, 1, H, W).
/// Returns a detached tensor with values in [0, 1].
Tensor normalizeCAM(const af::array& cam);

} // namespace neuro::detail
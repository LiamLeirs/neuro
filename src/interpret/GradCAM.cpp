#include "neuro/interpret/GradCAM.hpp"

#include "neuro/detail/ModelStateGuard.hpp"
#include "neuro/interpret/ActivationCapture.hpp"

#include <algorithm>
#include <arrayfire.h>
#include <stdexcept>

namespace neuro::interpret {

Tensor gradCAM(const Tensor& activations, const Tensor& gradients) {
    if (activations.data().elements() == 0 || gradients.data().elements() == 0) {
        throw std::invalid_argument("Activations and gradients cannot be empty");
    }

    if (activations.shape() != gradients.shape()) {
        throw std::invalid_argument("Activations and gradients must have identical shapes");
    }

    const auto dims = activations.shape();
    const auto height = dims[2];
    const auto width = dims[3];

    const af::array A = activations.data().as(f32);
    const af::array G = gradients.data().as(f32);

    // Global average pooling of gradients.
    // (N, C, H, W) -> (N, C, 1, 1)
    af::array alphas = af::mean(af::mean(G, 2), 3);

    // Weighted sum across channels.
    // (N, C, H, W) -> (N, 1, H, W)
    af::array weighted = A * af::tile(alphas, 1, 1, height, width);
    af::array cam = af::sum(weighted, 1);

    // Retain positive contributions.
    cam = af::max(cam, 0.0);

    // Calculate spatial statistics independently per sample.
    // (N, 1, H, W) -> (N, 1, 1, 1)
    af::array minimum = af::min(af::min(cam, 2), 3);
    af::array maximum = af::max(af::max(cam, 2), 3);

    af::array range = maximum - minimum;

    // Prevent division by zero for constant heatmaps.
    af::array safe_range = af::select(range > 0.0f, range, 1.0);

    // Normalize each heatmap independently.
    cam =
        (cam - af::tile(minimum, 1, 1, height, width)) / af::tile(safe_range, 1, 1, height, width);

    return Tensor(cam, false);
}

GradCAM::GradCAM(nn::Module& model, nn::Module& target_layer)
    : model_(model), target_layer_(target_layer) {

    const auto modules = model_.namedModules();

    const bool found =
        std::any_of(modules.begin(), modules.end(),
                    [&target_layer](const auto& entry) { return entry.second == &target_layer; });

    if (!found) {
        throw std::invalid_argument("Target layer does not belong to the model");
    }
}

GradCAM::GradCAM(nn::Module& model, const std::string& target_layer)
    : GradCAM(model, model.getSubmodule(target_layer)) {}

Tensor GradCAM::generate(const Tensor& input, std::size_t class_index) {
    if (input.data().elements() == 0) {
        throw std::invalid_argument("Input cannot be empty");
    }

    detail::ModelStateGuard guard(model_);

    // Register temporary activation and gradient hooks.
    ActivationCapture capture(target_layer_);

    // Forward pass.
    Tensor local_input(input.data(), true);
    Tensor logits = model_(local_input);

    if (logits.data().elements() == 0) {
        throw std::runtime_error("Model output is empty");
    }

    const auto dims = logits.shape();

    // Classification models must return (N, C) logits.
    if (dims[2] != 1 || dims[3] != 1) {
        throw std::invalid_argument("GradCAM requires a 2D classification output");
    }

    if (dims[0] != input.shape()[0]) {
        throw std::invalid_argument("Model output batch size does not match input");
    }

    if (class_index >= static_cast<std::size_t>(dims[1])) {
        throw std::out_of_range("Class index out of range");
    }

    if (!logits.requires_grad()) {
        throw std::runtime_error("Model output does not require gradients");
    }

    if (!capture.hasActivations()) {
        throw std::runtime_error("Target layer was not executed during forward pass");
    }

    // Select the target class score for every batch sample.
    // (N, C) -> (N, 1)
    const auto target = static_cast<dim_t>(class_index);

    Tensor scores = logits.slice(af::dim4(0, target, 0, 0), af::dim4(dims[0], target + 1, 1, 1));

    // Construct a scalar objective for backward().
    Tensor objective = scores.sum();

    objective.backward();

    if (!capture.hasGradients()) {
        throw std::runtime_error("No gradients captured for the target layer");
    }

    return gradCAM(capture.activations(), capture.gradients());
}
} // namespace neuro::interpret
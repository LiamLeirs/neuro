#include "neuro/detail/CAMUtils.hpp"

#include "neuro/detail/ModelStateGuard.hpp"
#include "neuro/interpret/ActivationCapture.hpp"

#include <algorithm>
#include <arrayfire.h>
#include <stdexcept>

namespace neuro::detail {

void validateTargetLayer(nn::Module& model, nn::Module& target_layer) {

    const auto modules = model.namedModules();

    const bool found =
        std::any_of(modules.begin(), modules.end(),
                    [&target_layer](const auto& entry) { return entry.second == &target_layer; });

    if (!found) {
        throw std::invalid_argument("Target layer does not belong to the model");
    }
}

void validateCAMInputs(const Tensor& activations, const Tensor& gradients) {

    if (activations.data().elements() == 0 || gradients.data().elements() == 0) {

        throw std::invalid_argument("Activations and gradients cannot be empty");
    }

    if (activations.shape() != gradients.shape()) {
        throw std::invalid_argument("Activations and gradients must have identical shapes");
    }
}

CAMCapture captureCAM(nn::Module& model, nn::Module& target_layer, const Tensor& input,
                      std::size_t class_index) {

    if (input.data().elements() == 0) {
        throw std::invalid_argument("Input cannot be empty");
    }

    ModelStateGuard guard(model);

    interpret::ActivationCapture capture(target_layer);

    // Create an independent input tensor to avoid modifying
    // the caller's gradients or traversing an existing graph.
    Tensor local_input(input.data(), true);

    Tensor logits = model(local_input);

    if (logits.data().elements() == 0) {
        throw std::runtime_error("Model output is empty");
    }

    const auto dims = logits.shape();

    // Classification models must return (N, C) logits.
    if (dims[2] != 1 || dims[3] != 1) {
        throw std::invalid_argument("CAM requires a 2D classification output");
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

    return {capture.activations(), capture.gradients()};
}

Tensor normalizeCAM(const af::array& cam) {
    if (cam.elements() == 0) {
        throw std::invalid_argument("CAM cannot be empty");
    }

    const auto dims = cam.dims();

    if (dims[1] != 1) {
        throw std::invalid_argument("CAM must have shape (N, 1, H, W)");
    }

    const auto height = dims[2];
    const auto width = dims[3];

    // Retain positive contributions.
    const af::array positive = af::max(cam.as(f32), 0.0);

    // Calculate spatial statistics independently per sample.
    const af::array minimum = af::min(af::min(positive, 2), 3);

    const af::array maximum = af::max(af::max(positive, 2), 3);

    const af::array range = maximum - minimum;

    // Constant heatmaps normalize to zero.
    const af::array safe_range = af::select(range > 0.0f, range, 1.0);

    const af::array normalized = (positive - af::tile(minimum, 1, 1, height, width)) /
                                 af::tile(safe_range, 1, 1, height, width);

    return Tensor(normalized, false);
}

} // namespace neuro::detail
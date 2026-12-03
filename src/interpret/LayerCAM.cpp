#include "neuro/interpret/LayerCAM.hpp"

#include "neuro/detail/CAMUtils.hpp"

#include <arrayfire.h>

namespace neuro::interpret {

Tensor layerCAM(const Tensor& activations, const Tensor& gradients) {

    detail::validateCAMInputs(activations, gradients);

    const af::array A = activations.data().as(f32);
    const af::array G = gradients.data().as(f32);

    // Retain positive gradients at each spatial location.
    const af::array weights = af::max(G, 0.0);

    // Spatially weighted sum across channels.
    const af::array weighted = A * weights;

    return detail::normalizeCAM(af::sum(weighted, 1));
}

LayerCAM::LayerCAM(nn::Module& model, nn::Module& target_layer)
    : model_(model), target_layer_(target_layer) {

    detail::validateTargetLayer(model_, target_layer_);
}

LayerCAM::LayerCAM(nn::Module& model, const std::string& target_layer)
    : LayerCAM(model, model.getSubmodule(target_layer)) {}

Tensor LayerCAM::generate(const Tensor& input, std::size_t class_index) {

    const auto capture = detail::captureCAM(model_, target_layer_, input, class_index);

    return layerCAM(capture.activations, capture.gradients);
}

} // namespace neuro::interpret
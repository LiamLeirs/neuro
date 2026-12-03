#include "neuro/interpret/GradCAM.hpp"

#include "neuro/detail/CAMUtils.hpp"

#include <arrayfire.h>

namespace neuro::interpret {

Tensor gradCAM(const Tensor& activations, const Tensor& gradients) {

    detail::validateCAMInputs(activations, gradients);

    const auto dims = activations.shape();

    const af::array A = activations.data().as(f32);
    const af::array G = gradients.data().as(f32);

    // Global average pooling of gradients.
    const af::array alphas = af::mean(af::mean(G, 2), 3);

    // Weighted sum across channels.
    const af::array weighted = A * af::tile(alphas, 1, 1, dims[2], dims[3]);

    return detail::normalizeCAM(af::sum(weighted, 1));
}

GradCAM::GradCAM(nn::Module& model, nn::Module& target_layer)
    : model_(model), target_layer_(target_layer) {

    detail::validateTargetLayer(model_, target_layer_);
}

GradCAM::GradCAM(nn::Module& model, const std::string& target_layer)
    : GradCAM(model, model.getSubmodule(target_layer)) {}

Tensor GradCAM::generate(const Tensor& input, std::size_t class_index) {

    const auto capture = detail::captureCAM(model_, target_layer_, input, class_index);

    return gradCAM(capture.activations, capture.gradients);
}

} // namespace neuro::interpret
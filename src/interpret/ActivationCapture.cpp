#include "neuro/interpret/ActivationCapture.hpp"

namespace neuro::interpret {
ActivationCapture::ActivationCapture(nn::Module& module)
    : forward_hook_(module.registerForwardHook(
          [this](const nn::Module&, const Tensor&, const Tensor& output) {
              if (backward_hook_) {
                  backward_hook_->remove();
                  backward_hook_.reset();
              }

              gradients_.reset();

              activations_ = Tensor(output.data().copy(), false);

              Tensor original = output;

              if (original.requires_grad()) {
                  backward_hook_ =
                      original.registerHook([this](const Tensor& grad) { gradients_ = grad; });
              }
          })) {}

ActivationCapture::~ActivationCapture() {
    forward_hook_.remove();
    if (backward_hook_) {
        backward_hook_->remove();
    }
}

bool ActivationCapture::hasActivations() const noexcept {
    return activations_.has_value();
}

bool ActivationCapture::hasGradients() const noexcept {
    return gradients_.has_value();
}

const Tensor& ActivationCapture::activations() const {
    if (!activations_) {
        throw std::logic_error("Activations not captured");
    }
    return *activations_;
}

const Tensor& ActivationCapture::gradients() const {
    if (!gradients_) {
        throw std::logic_error("Gradients not captured");
    }
    return *gradients_;
}
} // namespace neuro::interpret
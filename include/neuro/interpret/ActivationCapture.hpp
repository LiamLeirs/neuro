#pragma once

#include "neuro/HookHandle.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

#include <optional>
namespace neuro::interpret {
class ActivationCapture {
public:
    explicit ActivationCapture(nn::Module& module);

    ~ActivationCapture();

    bool hasActivations() const noexcept;
    bool hasGradients() const noexcept;

    const Tensor& activations() const;
    const Tensor& gradients() const;

    ActivationCapture(const ActivationCapture&) = delete;
    ActivationCapture(ActivationCapture&&) = delete;
    ActivationCapture& operator=(const ActivationCapture&) = delete;
    ActivationCapture& operator=(ActivationCapture&&) = delete;

private:
    std::optional<Tensor> activations_;
    std::optional<Tensor> gradients_;

    HookHandle forward_hook_;
    std::optional<HookHandle> backward_hook_;
};
} // namespace neuro::interpret
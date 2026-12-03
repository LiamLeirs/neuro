#pragma once

#include "neuro/GradMode.hpp"
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

#include <vector>

namespace neuro::detail {

class ModelStateGuard {
public:
    explicit ModelStateGuard(nn::Module& model);
    ~ModelStateGuard() noexcept;

    ModelStateGuard(const ModelStateGuard&) = delete;
    ModelStateGuard& operator=(const ModelStateGuard&) = delete;

    ModelStateGuard(ModelStateGuard&&) = delete;
    ModelStateGuard& operator=(ModelStateGuard&&) = delete;

private:
    struct ModuleState {
        nn::Module* module;
        bool training;
    };

    struct GradientState {
        Tensor parameter;
        af::array gradient;
    };

    void restore();

    std::vector<ModuleState> module_states_;
    std::vector<GradientState> gradient_states_;

    bool grad_mode_;
};

} // namespace neuro::detail
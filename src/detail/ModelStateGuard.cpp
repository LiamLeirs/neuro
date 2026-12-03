#include "neuro/detail/ModelStateGuard.hpp"

#include <exception>

namespace neuro::detail {

ModelStateGuard::ModelStateGuard(nn::Module& model) : grad_mode_(GradMode::isEnabled()) {

    // Save individual module training states.
    for (const auto& [name, module] : model.namedModules()) {
        module_states_.push_back({module, module->isTraining()});
    }

    // Save existing parameter gradients.
    for (const auto& parameter : model.parameters()) {
        if (parameter.requires_grad()) {
            gradient_states_.push_back({parameter, parameter.grad()});
        }
    }

    try {
        model.eval();

        GradMode::setEnabled(true);

        for (auto& state : gradient_states_) {
            state.parameter.zeroGrad();
        }
    } catch (...) {
        restore();
        throw;
    }
}

ModelStateGuard::~ModelStateGuard() noexcept {
    try {
        restore();
    } catch (...) {
        std::terminate();
    }
}

void ModelStateGuard::restore() {
    GradMode::setEnabled(grad_mode_);

    for (auto& state : gradient_states_) {
        state.parameter.setGrad(state.gradient);
    }

    // Restore parents before children because train()
    // recursively changes the mode of child modules.
    for (const auto& state : module_states_) {
        state.module->train(state.training);
    }
}

} // namespace neuro::detail
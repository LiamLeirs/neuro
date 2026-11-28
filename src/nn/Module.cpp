#include "neuro/nn/Module.hpp"

#include <stdexcept>

namespace neuro::nn {

Module* Module::registerModule(std::string name, std::unique_ptr<Module> module) {
    if (!module) {
        throw std::invalid_argument("Module is null");
    }

    validateRegistrationName(name);

    module->train(isTraining());
    modules_.push_back({std::move(name), std::move(module)});
    return modules_.back().module.get();
}

Tensor Module::registerParameter(std::string name, Tensor parameter) {
    if (parameter.data().elements() == 0) {
        throw std::invalid_argument("Parameter is empty");
    }

    validateRegistrationName(name);

    parameters_.push_back({std::move(name), std::move(parameter)});
    return parameters_.back().tensor;
}

void Module::validateRegistrationName(const std::string& name) const {
    if (name.empty() || name.find(".") != std::string::npos) {
        throw std::invalid_argument("Name cannot be empty or contain periods");
    }
    for (const auto& p : parameters_) {
        if (p.name == name) {
            throw std::invalid_argument("Name already present in parameters");
        }
    }
    for (const auto& m : modules_) {
        if (m.name == name) {
            throw std::invalid_argument("Name already present in modules");
        }
    }
    for (const auto& b : buffers_) {
        if (b.name == name) {
            throw std::invalid_argument("Name already present in buffers");
        }
    }
}

Tensor Module::registerBuffer(std::string name, Tensor buffer) {
    if (buffer.data().elements() == 0) {
        throw std::invalid_argument("Buffer is empty");
    }
    if (buffer.requires_grad()) {
        throw std::invalid_argument("Buffers cannot require gradients");
    }
    validateRegistrationName(name);
    buffers_.push_back({std::move(name), std::move(buffer)});
    return buffers_.back().tensor;
}
} // namespace neuro::nn
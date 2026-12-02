#include "neuro/nn/Module.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace neuro::nn {

HookHandle Module::registerForwardHook(HookCallback callback) {
    if (!callback) {
        throw std::invalid_argument("Hook callback is empty");
    }

    if (!forward_hooks_) {
        forward_hooks_ = std::make_shared<HookRegistry>();
    }

    const auto id = next_hook_id_++;

    forward_hooks_->emplace(id, std::move(callback));

    return HookHandle(forward_hooks_, id);
}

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

std::vector<Tensor> Module::parameters() const {
    std::vector<Tensor> params = {};
    for (const auto& param : parameters_) {
        params.push_back(param.tensor);
    }
    for (const auto& child : modules_) {
        auto child_params = child.module->parameters();
        params.insert(params.end(), child_params.begin(), child_params.end());
    }

    return params;
}

void Module::collectNamedTensors(const std::vector<NamedTensor> Module::* registry,
                                 const std::string& prefix,
                                 std::vector<std::pair<std::string, Tensor>>& result,
                                 bool recurse) const {
    const auto& tensors = this->*registry;
    for (const auto& named_tensor : tensors) {
        result.emplace_back(prefix + named_tensor.name, named_tensor.tensor);
    }

    if (!recurse) {
        return;
    }

    for (const auto& child : modules_) {
        child.module->collectNamedTensors(registry, prefix + child.name + ".", result, true);
    }
};

std::vector<std::pair<std::string, Module*>> Module::namedChildren() {
    std::vector<std::pair<std::string, Module*>> result;
    result.reserve(modules_.size());

    for (const auto& child : modules_) {
        result.emplace_back(child.name, child.module.get());
    }

    return result;
}

std::vector<std::pair<std::string, Module*>> Module::namedModules() {
    std::vector<std::pair<std::string, Module*>> result;
    collectNamedModules(this, "", result);
    return result;
}

std::vector<std::pair<std::string, const Module*>> Module::namedModules() const {
    std::vector<std::pair<std::string, const Module*>> result;
    collectNamedModules(this, "", result);
    return result;
}

Module& Module::getSubmodule(const std::string& path) {
    return const_cast<Module&>(std::as_const(*this).getSubmodule(path));
}

const Module& Module::getSubmodule(const std::string& path) const {
    if (path.empty()) {
        return *this;
    }

    const Module* current = this;
    std::size_t start = 0;

    while (true) {
        const auto end = path.find('.', start);
        const auto name = path.substr(start, end - start);

        if (name.empty()) {
            throw std::invalid_argument("Invalid submodule path: " + path);
        }

        const auto& children = current->modules_;

        const auto it = std::find_if(children.begin(), children.end(),
                                     [&](const NamedModule& child) { return child.name == name; });

        if (it == children.end()) {
            throw std::invalid_argument("Submodule not found: " + path);
        }

        current = it->module.get();

        if (end == std::string::npos) {
            break;
        }

        start = end + 1;
    }

    return *current;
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

StateDict Module::stateDict() const {
    StateDict state_dict;

    for (const auto& [name, tensor] : namedParameters()) {
        state_dict.emplace(name, Tensor(tensor.data().copy()));
    }

    for (const auto& [name, tensor] : namedBuffers()) {
        state_dict.emplace(name, Tensor(tensor.data().copy()));
    }

    return state_dict;
}

void Module::validateStateDict(const StateDict& state) const {
    auto params = namedParameters();
    auto buffers = namedBuffers();

    StateDict expected;
    expected.insert(params.begin(), params.end());
    expected.insert(buffers.begin(), buffers.end());

    for (const auto& [name, tensor] : expected) {
        auto it = state.find(name);

        if (it == state.end()) {
            throw std::invalid_argument("Missing state key: " + name);
        }

        const Tensor& source = it->second;

        if (source.data().elements() == 0) {
            throw std::invalid_argument("Empty state tensor: " + name);
        }

        if (source.shape() != tensor.shape()) {
            throw std::invalid_argument("State shape mismatch: " + name);
        }

        if (source.data().type() != tensor.data().type()) {
            throw std::invalid_argument("State dtype mismatch: " + name);
        }
    }

    for (const auto& [name, tensor] : state) {
        if (!expected.contains(name)) {
            throw std::invalid_argument("Unexpected state key: " + name);
        }
    }
}

void Module::loadStateDict(const StateDict& state) {
    validateStateDict(state);
    for (auto& [name, tensor] : namedParameters()) {
        tensor.copyFrom(state.at(name));
    }
    for (auto& [name, tensor] : namedBuffers()) {
        tensor.copyFrom(state.at(name));
    }
}

} // namespace neuro::nn
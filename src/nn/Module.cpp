#include "neuro/nn/Module.hpp"

namespace neuro::nn {

Module* Module::registerModule(std::string name, std::unique_ptr<Module> module) {
    if (!module) {
        throw std::invalid_argument("Module is null");
    }
    if (name.empty() || name.find(".") != std::string::npos) {
        throw std::invalid_argument("Name cannot be empty or contain periods");
    }
    for (const auto& m : modules_) {
        if (m.name == name) {
            throw std::invalid_argument("Name already present in modules");
        }
    }

    module->train(isTraining());
    modules_.push_back({std::move(name), std::move(module)});
    return modules_.back().module.get();
}
} // namespace neuro::nn
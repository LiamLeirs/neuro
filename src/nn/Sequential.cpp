#include "neuro/nn/Sequential.hpp"

#include <string>
#include <vector>

namespace neuro::nn {

void Sequential::add(std::unique_ptr<Module> module) {
    registerModule(std::to_string(children().size()), std::move(module));
}

Tensor Sequential::forwardImpl(const Tensor& input) const {
    Tensor output = input;
    for (const auto& child : children()) {
        output = child.module->forward(output);
    }
    return output;
};
} // namespace neuro::nn

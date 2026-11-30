#pragma once
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"
namespace neuro::nn {

class Sigmoid : public Module {
public:
    Tensor forward(const Tensor& input) const override {
        return input.sigmoid();
    }

    std::string typeName() const override {
        return "Sigmoid";
    }
};

} // namespace neuro::nn
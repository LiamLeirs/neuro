#pragma once
#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"
namespace neuro::nn {

class Tanh : public Module {
public:
    std::string typeName() const override {
        return "Tanh";
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input.tanh();
    }
};

} // namespace neuro::nn
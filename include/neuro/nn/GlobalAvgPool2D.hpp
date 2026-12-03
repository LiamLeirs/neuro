#pragma once

#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"

namespace neuro::nn {

class GlobalAvgPool2D : public Module {
public:
    std::string typeName() const override {
        return "GlobalAvgPool2D";
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override {
        return input.globalAvgPool2d();
    }
};

} // namespace neuro::nn
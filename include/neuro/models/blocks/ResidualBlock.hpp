#pragma once

#include "neuro/nn/Module.hpp"
namespace neuro::models::blocks {

class ResidualBlock : public nn::Module {
public:
    ResidualBlock(int in_channels, int out_channels, int stride = 1);

    explicit ResidualBlock(int num_channels);

    Tensor forward(const Tensor& input) const override;

    std::string typeName() const override {
        return "ResidualBlock";
    }

private:
    Module* conv1_ = nullptr;
    Module* bn1_ = nullptr;
    Module* conv2_ = nullptr;
    Module* bn2_ = nullptr;
    Module* projection_ = nullptr;
};

} // namespace neuro::models::blocks
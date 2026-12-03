#pragma once

#include "neuro/Tensor.hpp"
#include "neuro/nn/Module.hpp"
#include "neuro/nn/Sequential.hpp"

#include <string>
namespace neuro::models {

enum class ResNetStem { Standard, CIFAR };

class ResNet : public nn::Module {
public:
    std::string typeName() const override {
        return "ResNet";
    }

protected:
    Tensor forwardImpl(const Tensor& input) const override;

    ResNet(const std::array<int, 4>& blocks, int num_classes,
           ResNetStem stem = ResNetStem::Standard);

private:
    static nn::Sequential makeStage(int in_channels, int out_channels, int num_blocks,
                                    int stride = 1);

    nn::Module* stem_ = nullptr;
    nn::Module* stages_ = nullptr;
    nn::Module* classifier_ = nullptr;
};

class ResNet18 : public ResNet {
public:
    explicit ResNet18(int num_classes, ResNetStem stem = ResNetStem::Standard)
        : ResNet({2, 2, 2, 2}, num_classes, stem) {}

    std::string typeName() const override {
        return "ResNet18";
    }
};

class ResNet34 : public ResNet {
public:
    explicit ResNet34(int num_classes, ResNetStem stem = ResNetStem::Standard)
        : ResNet({3, 4, 6, 3}, num_classes, stem) {}

    std::string typeName() const override {
        return "ResNet34";
    }
};
} // namespace neuro::models
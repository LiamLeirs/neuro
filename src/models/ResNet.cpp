#include "neuro/models/ResNet.hpp"

#include "neuro/models/blocks/ResidualBlock.hpp"
#include "neuro/nn/BatchNorm2D.hpp"
#include "neuro/nn/Conv2D.hpp"
#include "neuro/nn/Flatten.hpp"
#include "neuro/nn/GlobalAvgPool2D.hpp"
#include "neuro/nn/Linear.hpp"
#include "neuro/nn/MaxPool2D.hpp"
#include "neuro/nn/ReLU.hpp"
#include "neuro/nn/Sequential.hpp"

#include <cstddef>
#include <memory>

namespace neuro::models {
ResNet::ResNet(const std::array<int, 4>& blocks, int num_classes, ResNetStem stem) {
    if (blocks[0] <= 0 || blocks[1] <= 0 || blocks[2] <= 0 || blocks[3] <= 0 || num_classes <= 0) {
        throw std::invalid_argument(
            "All elements of blocks and num_classes must be positive integers.");
    }

    if (stem == ResNetStem::Standard) {
        stem_ =
            registerModule<nn::Sequential>("stem", nn::Conv2D(3, 64, 7, 2, 3, 1, false),
                                           nn::BatchNorm2D(64), nn::ReLU(), nn::MaxPool2D(3, 2, 1));
    } else if (stem == ResNetStem::CIFAR) {
        stem_ = registerModule<nn::Sequential>("stem", nn::Conv2D(3, 64, 3, 1, 1, 1, false),
                                               nn::BatchNorm2D(64), nn::ReLU());
    } else {
        throw std::invalid_argument("Invalid ResNetStem value.");
    }
    constexpr std::array<int, 4> channels = {64, 128, 256, 512};
    nn::Sequential stages;
    for (std::size_t i = 0; i < blocks.size(); i++) {
        int in_channels = (i == 0) ? channels[0] : channels[i - 1];
        int out_channels = channels[i];
        int stride = (i == 0) ? 1 : 2;
        stages.add(std::make_unique<nn::Sequential>(
            makeStage(in_channels, out_channels, blocks[i], stride)));
    }
    stages_ = registerModule<nn::Sequential>("stages", std::move(stages));
    classifier_ = registerModule<nn::Sequential>("classifier", nn::GlobalAvgPool2D(), nn::Flatten(),
                                                 nn::Linear(512, num_classes));
}

Tensor ResNet::forwardImpl(const Tensor& input) const {
    Tensor x = (*stem_)(input);
    x = (*stages_)(x);
    x = (*classifier_)(x);
    return x;
}

nn::Sequential ResNet::makeStage(int in_channels, int out_channels, int num_blocks, int stride) {
    if (in_channels <= 0 || out_channels <= 0 || num_blocks <= 0 || stride <= 0) {
        throw std::invalid_argument(
            "in_channels, out_channels, num_blocks, and stride must be positive integers.");
    }
    nn::Sequential stage;
    for (int i = 0; i < num_blocks; ++i) {
        const int current_stride = (i == 0) ? stride : 1;
        const int current_in_channels = (i == 0) ? in_channels : out_channels;
        stage.add(std::make_unique<blocks::ResidualBlock>(current_in_channels, out_channels,
                                                          current_stride));
    }
    return stage;
}

} // namespace neuro::models
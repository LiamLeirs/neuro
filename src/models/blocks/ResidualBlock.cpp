#include "neuro/models/blocks/ResidualBlock.hpp"

#include "neuro/nn/BatchNorm2D.hpp"
#include "neuro/nn/Conv2D.hpp"
#include "neuro/nn/Sequential.hpp"

#include <stdexcept>

namespace neuro::models::blocks {
ResidualBlock::ResidualBlock(int in_channels, int out_channels, int stride) {
    if (in_channels <= 0 || out_channels <= 0 || stride <= 0) {
        throw std::invalid_argument("Number of channels and stride must be greater than zero");
    }

    conv1_ = registerModule<nn::Conv2D>("conv1", in_channels, out_channels, 3, stride, 1, 1, false);
    bn1_ = registerModule<nn::BatchNorm2D>("bn1", out_channels);
    conv2_ = registerModule<nn::Conv2D>("conv2", out_channels, out_channels, 3, 1, 1, 1, false);
    bn2_ = registerModule<nn::BatchNorm2D>("bn2", out_channels);

    if (in_channels != out_channels || stride != 1) {
        projection_ = registerModule<nn::Sequential>(
            "projection", nn::Conv2D(in_channels, out_channels, 1, stride, 0, 1, false),
            nn::BatchNorm2D(out_channels));
    }
}

ResidualBlock::ResidualBlock(int num_channels) : ResidualBlock(num_channels, num_channels, 1) {}

Tensor ResidualBlock::forwardImpl(const Tensor& input) const {
    Tensor x = (*conv1_)(input);
    x = (*bn1_)(x);
    x = x.relu();
    x = (*conv2_)(x);
    x = (*bn2_)(x);
    Tensor projection = input;
    if (projection_) {
        projection = (*projection_)(input);
    }
    x = x + projection;
    return x.relu();
}
} // namespace neuro::models::blocks
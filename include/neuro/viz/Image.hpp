#pragma once

#include "neuro/Tensor.hpp"

namespace neuro::viz {

enum class ImageLayout { CHW, NCHW };

void showImage(const Tensor& image);

void showImages(const Tensor& images, int rows, int cols);

Tensor denormalize(const Tensor& images, const Tensor& means, const Tensor& stds,
                   ImageLayout layout);

} // namespace neuro::viz
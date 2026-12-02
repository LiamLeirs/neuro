#pragma once

#include "neuro/Tensor.hpp"

namespace neuro::viz {
void showImage(const Tensor& image);
void showImages(const Tensor& images, int rows, int cols);
} // namespace neuro::viz
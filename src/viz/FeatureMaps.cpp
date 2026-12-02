#include "neuro/viz/FeatureMaps.hpp"

#include "neuro/viz/Image.hpp"

#include <algorithm>
#include <arrayfire.h>
#include <stdexcept>

namespace neuro::viz {

Tensor prepareFeatureMaps(const Tensor& activations, std::size_t batch_index,
                          std::size_t max_channels) {
    if (activations.data().elements() == 0) {
        throw std::invalid_argument("Activations cannot be empty");
    }

    const auto dims = activations.shape();

    if (batch_index >= static_cast<std::size_t>(dims[0])) {
        throw std::out_of_range("Batch index out of range");
    }

    if (max_channels == 0) {
        throw std::invalid_argument("Max channels must be greater than zero");
    }

    const auto num_channels =
        static_cast<dim_t>(std::min(max_channels, static_cast<std::size_t>(dims[1])));

    const auto height = dims[2];
    const auto width = dims[3];

    // Select the requested sample and channels.
    // Shape: (1, K, H, W)
    af::array selected = activations.data()(af::seq(batch_index, batch_index),
                                            af::seq(0, num_channels - 1), af::span, af::span);

    selected = selected.as(f32);

    // Calculate per-channel spatial minimum and maximum.
    // Shape: (1, K, 1, 1)
    af::array minimum = af::min(af::min(selected, 2), 3);
    af::array maximum = af::max(af::max(selected, 2), 3);

    af::array range = maximum - minimum;

    // Avoid division by zero for constant feature maps.
    af::array safe_range = af::select(range > 0.0f, range, 1.0);

    // Broadcast statistics across spatial dimensions.
    af::array normalized = (selected - af::tile(minimum, 1, 1, height, width)) /
                           af::tile(safe_range, 1, 1, height, width);

    // Treat every channel as a separate grayscale image.
    // Shape: (K, 1, H, W)
    af::array images = af::moddims(normalized, af::dim4(num_channels, 1, height, width));

    return Tensor(images, false);
}

void showFeatureMaps(const Tensor& activations, std::size_t batch_index, std::size_t max_channels) {
    const auto images = prepareFeatureMaps(activations, batch_index, max_channels);

    const auto count = images.shape()[0];

    const auto cols = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(count))));

    const auto rows = static_cast<int>(std::ceil(static_cast<double>(count) / cols));

    showImages(images, rows, cols);
}

} // namespace neuro::viz
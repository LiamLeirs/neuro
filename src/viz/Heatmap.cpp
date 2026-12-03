#include "neuro/viz/Heatmap.hpp"

#include <array>
#include <arrayfire.h>
#include <cmath>
#include <stdexcept>

namespace neuro::viz {

namespace {

using Color = std::array<float, 3>;

constexpr std::array<Color, 9> VIRIDIS = {{{0.267f, 0.005f, 0.329f},
                                           {0.279f, 0.175f, 0.483f},
                                           {0.230f, 0.322f, 0.546f},
                                           {0.173f, 0.449f, 0.558f},
                                           {0.128f, 0.567f, 0.551f},
                                           {0.158f, 0.684f, 0.502f},
                                           {0.369f, 0.789f, 0.383f},
                                           {0.678f, 0.864f, 0.190f},
                                           {0.993f, 0.906f, 0.144f}}};

constexpr std::array<Color, 9> INFERNO = {{{0.001f, 0.000f, 0.014f},
                                           {0.129f, 0.047f, 0.291f},
                                           {0.342f, 0.062f, 0.429f},
                                           {0.552f, 0.161f, 0.505f},
                                           {0.736f, 0.216f, 0.330f},
                                           {0.894f, 0.352f, 0.194f},
                                           {0.978f, 0.558f, 0.035f},
                                           {0.974f, 0.797f, 0.206f},
                                           {0.988f, 0.998f, 0.645f}}};

af::array clamp01(const af::array& values) {
    return af::min(af::max(values, 0.0), 1.0);
}

void validateHeatmap(const Tensor& heatmap) {
    if (heatmap.data().elements() == 0) {
        throw std::invalid_argument("Heatmap cannot be empty");
    }

    if (heatmap.shape()[1] != 1) {
        throw std::invalid_argument("Heatmap must have shape (N, 1, H, W)");
    }
}

template <std::size_t K>
af::array interpolatePalette(const af::array& values, const std::array<Color, K>& palette,
                             std::size_t channel) {

    const af::array position = values * static_cast<float>(K - 1);

    af::array result = af::constant(palette[0][channel], values.dims(), f32);

    for (std::size_t i = 0; i + 1 < K; ++i) {
        const af::array weight = clamp01(position - static_cast<float>(i));

        const float delta = palette[i + 1][channel] - palette[i][channel];

        result = result + weight * delta;
    }

    return clamp01(result);
}

} // namespace

Tensor resizeHeatmap(const Tensor& heatmap, int height, int width) {

    validateHeatmap(heatmap);

    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("Heatmap dimensions must be positive");
    }

    // NCHW -> HWCN
    // ArrayFire resizes its first two dimensions.
    af::array spatial = af::reorder(heatmap.data().as(f32), 2, 3, 1, 0);

    af::array resized = af::resize(spatial, static_cast<dim_t>(height), static_cast<dim_t>(width),
                                   AF_INTERP_BILINEAR);

    // HWCN -> NCHW
    return Tensor(af::reorder(resized, 3, 2, 0, 1), false);
}

Tensor colorizeHeatmap(const Tensor& heatmap, Colormap colormap) {

    validateHeatmap(heatmap);

    const af::array values = clamp01(heatmap.data().as(f32));

    af::array red;
    af::array green;
    af::array blue;

    switch (colormap) {
    case Colormap::Grayscale:
        red = values;
        green = values;
        blue = values;
        break;

    case Colormap::Jet:
        red = clamp01(1.5f - af::abs(4.0f * values - 3.0f));

        green = clamp01(1.5f - af::abs(4.0f * values - 2.0f));

        blue = clamp01(1.5f - af::abs(4.0f * values - 1.0f));
        break;

    case Colormap::Viridis:
        red = interpolatePalette(values, VIRIDIS, 0);
        green = interpolatePalette(values, VIRIDIS, 1);
        blue = interpolatePalette(values, VIRIDIS, 2);
        break;

    case Colormap::Inferno:
        red = interpolatePalette(values, INFERNO, 0);
        green = interpolatePalette(values, INFERNO, 1);
        blue = interpolatePalette(values, INFERNO, 2);
        break;

    default:
        throw std::invalid_argument("Unknown colormap");
    }

    return Tensor(af::join(1, red, green, blue), false);
}

Tensor overlayHeatmap(const Tensor& image, const Tensor& heatmap, float alpha, Colormap colormap) {

    validateHeatmap(heatmap);

    if (image.data().elements() == 0) {
        throw std::invalid_argument("Image cannot be empty");
    }

    const auto image_dims = image.shape();
    const auto heatmap_dims = heatmap.shape();

    if (image_dims[1] != 3) {
        throw std::invalid_argument("Image must have shape (N, 3, H, W)");
    }

    if (image_dims[0] != heatmap_dims[0]) {
        throw std::invalid_argument("Image and heatmap batch sizes must match");
    }

    if (!std::isfinite(alpha) || alpha < 0.0f || alpha > 1.0f) {

        throw std::invalid_argument("Alpha must be between 0 and 1");
    }

    Tensor resized = heatmap;

    if (image_dims[2] != heatmap_dims[2] || image_dims[3] != heatmap_dims[3]) {

        resized = resizeHeatmap(heatmap, static_cast<int>(image_dims[2]),
                                static_cast<int>(image_dims[3]));
    }

    const Tensor colored = colorizeHeatmap(resized, colormap);

    const af::array pixels = clamp01(image.data().as(f32));

    af::array result = (1.0f - alpha) * pixels + alpha * colored.data();

    return Tensor(clamp01(result), false);
}

} // namespace neuro::viz
#pragma once

#include "neuro/Tensor.hpp"

namespace neuro::viz {

enum class Colormap { Jet, Viridis, Inferno, Grayscale };

/// Resizes an NCHW heatmap using bilinear interpolation.
/// Expected input shape: (N, 1, H, W).
Tensor resizeHeatmap(const Tensor& heatmap, int height, int width);

/// Converts normalized heatmaps to RGB images.
/// Output shape: (N, 3, H, W).
Tensor colorizeHeatmap(const Tensor& heatmap, Colormap colormap = Colormap::Jet);

/// Blends normalized RGB images with colorized heatmaps.
/// Heatmaps are automatically resized to match the images.
/// Alpha controls the contribution of the heatmap.
Tensor overlayHeatmap(const Tensor& image, const Tensor& heatmap, float alpha = 0.5f,
                      Colormap colormap = Colormap::Jet);

} // namespace neuro::viz
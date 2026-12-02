#pragma once

#include <af/array.h>
#include <string>

namespace neuro::detail {

/// Rasterizes an SVG document into an unsigned 8-bit RGB image
/// with ArrayFire dimensions (height, width, 3).
af::array rasterizeSvg(const std::string& svg, int width, int height);

} // namespace neuro::detail
#include "neuro/viz/LivePlot.hpp"

#include "neuro/viz/Plot.hpp"

#include <stdexcept>

#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION
#include "neuro/detail/SvgRasterizer.hpp"

#include <af/array.h>
#include <af/graphics.h>
#endif

namespace neuro::viz {

namespace {

#if !(NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION)

[[noreturn]] void throwVisualizationDisabled() {
    throw std::runtime_error("Live plotting requires Neuro to be built with "
                             "NEURO_ENABLE_FORGE=ON and "
                             "NEURO_ENABLE_SVG_RASTERIZATION=ON");
}

#endif

} // namespace

struct LivePlot::Impl {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION

    int width;
    int height;

    af::Window window;
    af::array image;

    bool has_image = false;

    Impl(int width, int height, const std::string& title)
        : width(width), height(height), window(width, height, title.c_str()) {}

#endif
};

LivePlot::LivePlot(int width, int height, const std::string& title) {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION

    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Window dimensions must be positive");
    }

    impl_ = std::make_unique<Impl>(width, height, title);

#else

    (void)width;
    (void)height;
    (void)title;

    throwVisualizationDisabled();

#endif
}

LivePlot::~LivePlot() = default;

void LivePlot::update(const Plot& plot) {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION

    if (isClosed()) {
        return;
    }

    impl_->image = detail::rasterizeSvg(plot.str(), impl_->width, impl_->height);

    impl_->has_image = true;

#else

    (void)plot;

    throwVisualizationDisabled();

#endif
}

void LivePlot::render() {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION

    if (isClosed() || !impl_->has_image) {
        return;
    }

    impl_->window.image(impl_->image);

#else

    throwVisualizationDisabled();

#endif
}

bool LivePlot::isClosed() const {
#if NEURO_HAS_FORGE && NEURO_HAS_SVG_RASTERIZATION

    return impl_->window.close();

#else

    throwVisualizationDisabled();

#endif
}

} // namespace neuro::viz
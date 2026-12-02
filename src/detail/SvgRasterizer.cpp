#include "neuro/detail/SvgRasterizer.hpp"

#include <cairo.h>
#include <cstdint>
#include <librsvg/rsvg.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace neuro::detail {

namespace {

using HandlePtr = std::unique_ptr<RsvgHandle, decltype(&g_object_unref)>;

using SurfacePtr = std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)>;

using ContextPtr = std::unique_ptr<cairo_t, decltype(&cairo_destroy)>;

using ErrorPtr = std::unique_ptr<GError, decltype(&g_error_free)>;

HandlePtr parseSvg(const std::string& svg) {
    GError* raw_error = nullptr;

    HandlePtr handle(rsvg_handle_new_from_data(reinterpret_cast<const guint8*>(svg.data()),
                                               svg.size(), &raw_error),
                     g_object_unref);

    ErrorPtr error(raw_error, g_error_free);

    if (!handle) {
        throw std::runtime_error(std::string("Failed to parse SVG: ") +
                                 (error ? error->message : "Unknown error"));
    }

    return handle;
}

SurfacePtr createSurface(int width, int height) {
    SurfacePtr surface(cairo_image_surface_create(CAIRO_FORMAT_ARGB32, width, height),
                       cairo_surface_destroy);

    const auto status = cairo_surface_status(surface.get());

    if (status != CAIRO_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create Cairo surface: ") +
                                 cairo_status_to_string(status));
    }

    return surface;
}

void renderSvg(RsvgHandle* handle, cairo_surface_t* surface, int width, int height) {
    ContextPtr context(cairo_create(surface), cairo_destroy);

    const auto status = cairo_status(context.get());

    if (status != CAIRO_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Failed to create Cairo context: ") +
                                 cairo_status_to_string(status));
    }

    // Composite transparent SVG regions onto a white background.
    cairo_set_source_rgb(context.get(), 1.0, 1.0, 1.0);
    cairo_paint(context.get());

    const RsvgRectangle viewport{0.0, 0.0, static_cast<double>(width), static_cast<double>(height)};

    GError* raw_error = nullptr;

    const bool success = rsvg_handle_render_document(handle, context.get(), &viewport, &raw_error);

    ErrorPtr error(raw_error, g_error_free);

    if (!success) {
        throw std::runtime_error(std::string("Failed to render SVG: ") +
                                 (error ? error->message : "Unknown error"));
    }

    const auto render_status = cairo_status(context.get());

    if (render_status != CAIRO_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Cairo rendering failed: ") +
                                 cairo_status_to_string(render_status));
    }

    cairo_surface_flush(surface);
}

af::array convertToRgb(cairo_surface_t* surface, int width, int height) {
    const auto* pixels = cairo_image_surface_get_data(surface);

    const int stride = cairo_image_surface_get_stride(surface);

    const std::size_t plane = static_cast<std::size_t>(width) * height;

    std::vector<std::uint8_t> rgb(plane * 3);

    for (int y = 0; y < height; ++y) {
        const auto* row =
            reinterpret_cast<const std::uint32_t*>(pixels + static_cast<std::size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            const std::uint32_t pixel = row[x];

            // ArrayFire uses column-major storage.
            const std::size_t index = y + static_cast<std::size_t>(height) * x;

            rgb[index] = (pixel >> 16) & 0xFF;
            rgb[index + plane] = (pixel >> 8) & 0xFF;
            rgb[index + 2 * plane] = pixel & 0xFF;
        }
    }

    return af::array(af::dim4(height, width, 3), rgb.data());
}

} // namespace

af::array rasterizeSvg(const std::string& svg, int width, int height) {
    if (svg.empty()) {
        throw std::invalid_argument("SVG document is empty");
    }

    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Rasterization dimensions must be positive");
    }

    const auto handle = parseSvg(svg);
    const auto surface = createSurface(width, height);

    renderSvg(handle.get(), surface.get(), width, height);

    return convertToRgb(surface.get(), width, height);
}

} // namespace neuro::detail
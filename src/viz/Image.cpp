#include "neuro/viz/Image.hpp"

#include <af/algorithm.h>
#include <af/arith.h>
#include <af/compatible.h>
#include <af/data.h>
#include <af/gfor.h>
#include <stdexcept>

#if NEURO_HAS_FORGE
#include <af/data.h>
#include <af/graphics.h>
#include <af/index.h>
#endif

namespace neuro::viz {

namespace {

#if NEURO_HAS_FORGE

void validateChannels(dim_t channels) {
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("Image tensor must have 1 or 3 channels");
    }
}

af::array prepareImage(const af::array& image) {
    // CHW -> HWC
    return af::reorder(image, 1, 2, 0, 3);
}

#else

[[noreturn]] void throwForgeDisabled() {
    throw std::runtime_error("Native visualization requires Neuro to be built "
                             "with NEURO_ENABLE_FORGE=ON");
}

#endif

} // namespace

void showImage(const Tensor& image) {
#if NEURO_HAS_FORGE
    if (image.data().elements() == 0) {
        throw std::invalid_argument("Image tensor is empty");
    }

    const auto shape = image.shape();

    validateChannels(shape[0]);

    if (shape[3] != 1) {
        throw std::invalid_argument("Expected a single image in CHW layout");
    }

    const af::array image_array = prepareImage(image.data());

    af::Window window(800, 600, "Neuro - Image");

    while (!window.close()) {
        window.image(image_array);
    }
#else
    (void)image;
    throwForgeDisabled();
#endif
}

void showImages(const Tensor& images, int rows, int cols) {
#if NEURO_HAS_FORGE
    if (images.data().elements() == 0) {
        throw std::invalid_argument("Images tensor is empty");
    }

    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("Grid dimensions must be positive");
    }

    const auto shape = images.shape();
    const dim_t batch_size = shape[0];

    validateChannels(shape[1]);

    if (batch_size > static_cast<dim_t>(rows) * cols) {
        throw std::invalid_argument("Grid does not have enough cells for all images");
    }

    // NCHW -> HWCN
    const af::array images_array = af::reorder(images.data(), 2, 3, 1, 0);

    af::Window window(800, 600, "Neuro - Images");
    window.grid(rows, cols);

    while (!window.close()) {
        for (dim_t i = 0; i < batch_size; ++i) {
            const int row = static_cast<int>(i / cols);
            const int col = static_cast<int>(i % cols);

            const af::array image = images_array(af::span, af::span, af::span, i);

            window(row, col).image(image);
        }

        window.show();
    }
#else
    (void)images;
    (void)rows;
    (void)cols;

    throwForgeDisabled();
#endif
}

Tensor denormalize(const Tensor& images, const Tensor& means, const Tensor& stds,
                   ImageLayout layout) {
    if (images.data().elements() == 0) {
        throw std::invalid_argument("Images tensor is empty");
    }

    const auto shape = images.shape();

    dim_t channels;
    af::dim4 broadcast_shape;

    switch (layout) {
    case ImageLayout::CHW:
        if (shape[3] != 1) {
            throw std::invalid_argument("Expected images in CHW layout");
        }

        channels = shape[0];
        broadcast_shape = af::dim4(channels, 1, 1, 1);
        break;

    case ImageLayout::NCHW:
        channels = shape[1];
        broadcast_shape = af::dim4(1, channels, 1, 1);
        break;

    default:
        throw std::invalid_argument("Unsupported image layout");
    }

    if (means.data().elements() != channels || stds.data().elements() != channels) {
        throw std::invalid_argument("Means and stds must match the number of channels");
    }

    if (!af::allTrue<bool>((stds.data() > 0) && !af::isInf(stds.data()))) {
        throw std::invalid_argument("Standard deviations must be finite and positive");
    }

    const af::array mean = af::moddims(means.data(), broadcast_shape);

    const af::array std = af::moddims(stds.data(), broadcast_shape);

    const af::array scaled = af::batchFunc(images.data(), std, af::operator*);

    const af::array result = af::batchFunc(scaled, mean, af::operator+);

    return Tensor(result);
}

} // namespace neuro::viz
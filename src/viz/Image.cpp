#include "neuro/viz/Image.hpp"

#include <stdexcept>

#if NEURO_HAS_FORGE
#include <af/data.h>
#include <af/graphics.h>
#endif

namespace neuro::viz {

void showImage(const Tensor& image) {
#if NEURO_HAS_FORGE
    if (image.data().elements() == 0) {
        throw std::invalid_argument("Image tensor is empty");
    }

    const auto shape = image.shape();

    if (shape[0] != 1 && shape[0] != 3) {
        throw std::invalid_argument("Image tensor must have 1 or 3 channels");
    }

    if (shape[3] != 1) {
        throw std::invalid_argument("Expected a single image in CHW layout");
    }

    // Convert CHW to HWC without involving autograd.
    const af::array image_array = af::reorder(image.data(), 1, 2, 0, 3);

    af::Window window(800, 600, "Neuro - Image");

    while (!window.close()) {
        window.image(image_array);
    }
#else
    (void)image;

    throw std::runtime_error("Native visualization requires Neuro to be built "
                             "with NEURO_ENABLE_FORGE=ON");
#endif
}

} // namespace neuro::viz
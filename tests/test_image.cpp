#include "neuro/Tensor.hpp"
#include "neuro/viz/Image.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>
#include <stdexcept>

using namespace neuro;
using namespace neuro::viz;

TEST(ImageTest, DenormalizeCHW) {
    Tensor original(af::randu(3, 32, 32, f32));

    Tensor means({0.4f, 0.5f, 0.6f});
    Tensor stds({0.2f, 0.3f, 0.4f});

    Tensor normalized = (original - means) / stds;

    Tensor result = denormalize(normalized, means, stds, ImageLayout::CHW);

    EXPECT_EQ(result.shape(), original.shape());

    EXPECT_LT(af::max<float>(af::abs(result.data() - original.data())), 1e-6f);
}

TEST(ImageTest, DenormalizeNCHW) {
    Tensor original(af::randu(8, 3, 32, 32, f32));

    Tensor means({0.4f, 0.5f, 0.6f});
    Tensor stds({0.2f, 0.3f, 0.4f});

    Tensor normalized = (original - means.reshape({1, 3})) / stds.reshape({1, 3});

    Tensor result = denormalize(normalized, means, stds, ImageLayout::NCHW);

    EXPECT_EQ(result.shape(), original.shape());

    EXPECT_LT(af::max<float>(af::abs(result.data() - original.data())), 1e-6f);
}

TEST(ImageTest, DenormalizeGrayscale) {
    Tensor original(af::randu(1, 28, 28, f32));

    Tensor means({0.5f});
    Tensor stds({0.25f});

    Tensor normalized = (original - means) / stds;

    Tensor result = denormalize(normalized, means, stds, ImageLayout::CHW);

    EXPECT_LT(af::max<float>(af::abs(result.data() - original.data())), 1e-6f);
}

TEST(ImageTest, RejectsInvalidChannelCount) {
    Tensor images(af::randu(3, 32, 32, f32));

    Tensor means({0.5f});
    Tensor stds({0.25f});

    EXPECT_THROW(denormalize(images, means, stds, ImageLayout::CHW), std::invalid_argument);
}

TEST(ImageTest, RejectsZeroStandardDeviation) {
    Tensor images(af::randu(3, 32, 32, f32));

    Tensor means({0.5f, 0.5f, 0.5f});
    Tensor stds({0.25f, 0.0f, 0.25f});

    EXPECT_THROW(denormalize(images, means, stds, ImageLayout::CHW), std::invalid_argument);
}

TEST(ImageTest, RejectsNegativeStandardDeviation) {
    Tensor images(af::randu(3, 32, 32, f32));

    Tensor means({0.5f, 0.5f, 0.5f});
    Tensor stds({0.25f, -0.25f, 0.25f});

    EXPECT_THROW(denormalize(images, means, stds, ImageLayout::CHW), std::invalid_argument);
}
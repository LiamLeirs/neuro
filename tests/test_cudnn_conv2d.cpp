#include "neuro/detail/CudnnConv2D.hpp"

#include <arrayfire.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

namespace {

af::array makeArray(const af::dim4& shape) {
    std::vector<float> values(shape.elements());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
    }
    return af::array(shape, values.data());
}

std::vector<float> toHost(const af::array& array) {
    std::vector<float> values(array.elements());
    array.host(values.data());
    return values;
}

af::array referenceConv2d(const af::array& input, const af::array& weights,
                          int stride, int padding, int dilation) {
    const auto x = af::reorder(input, 3, 2, 1, 0);
    const auto w = af::flip(af::flip(af::reorder(weights, 3, 2, 1, 0), 0), 1);
    const auto y = af::convolve2NN(x, w, af::dim4(stride, stride),
                                   af::dim4(padding, padding), af::dim4(dilation, dilation));
    return af::reorder(y, 3, 2, 1, 0);
}

void expectValues(const af::array& actual, const af::array& expected) {
    ASSERT_EQ(actual.dims(), expected.dims());
    ASSERT_EQ(actual.type(), f32);
    const auto a = toHost(actual);
    const auto b = toHost(expected);
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(std::isfinite(a[i])) << "Index " << i;
        EXPECT_NEAR(a[i], b[i], 1e-4f + 1e-5f * std::abs(b[i])) << "Index " << i;
    }
}

void expectReferenceMatch(const af::dim4& input_shape, const af::dim4& weight_shape,
                          int stride = 1, int padding = 0, int dilation = 1) {
    const auto input = makeArray(input_shape);
    const auto weights = makeArray(weight_shape);
    const auto actual = neuro::detail::cudnn::conv2d(input, weights, stride, padding, dilation);
    const auto expected = referenceConv2d(input, weights, stride, padding, dilation);
    const auto h = (input_shape[2] + 2LL * padding - dilation * (weight_shape[2] - 1) - 1) / stride + 1;
    const auto w = (input_shape[3] + 2LL * padding - dilation * (weight_shape[3] - 1) - 1) / stride + 1;
    ASSERT_EQ(actual.dims(), af::dim4(input_shape[0], weight_shape[0], h, w));
    expectValues(actual, expected);
}

} // namespace

TEST(CudnnConv2DTest, StrideOne) {
    expectReferenceMatch(af::dim4(2, 3, 7, 9), af::dim4(4, 3, 3, 3), 1, 1);
}

TEST(CudnnConv2DTest, StrideTwo) {
    expectReferenceMatch(af::dim4(2, 3, 7, 9), af::dim4(4, 3, 3, 3), 2, 1);
}

TEST(CudnnConv2DTest, NoPadding) {
    expectReferenceMatch(af::dim4(2, 3, 7, 9), af::dim4(4, 3, 3, 3));
}

TEST(CudnnConv2DTest, DilationTwo) {
    expectReferenceMatch(af::dim4(2, 3, 7, 9), af::dim4(4, 3, 3, 3), 1, 2, 2);
}

TEST(CudnnConv2DTest, OneByOneKernel) {
    expectReferenceMatch(af::dim4(1, 1, 8, 8), af::dim4(1, 1, 1, 1));
}

TEST(CudnnConv2DTest, NonSquareKernel) {
    expectReferenceMatch(af::dim4(2, 3, 9, 11), af::dim4(4, 3, 2, 3), 2, 2, 2);
}

TEST(CudnnConv2DTest, AsymmetricKernelUsesCrossCorrelation) {
    const float x[] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
    const float w[] = {1, 3, 2, 4};
    const float y[] = {37, 67, 47, 77};
    const af::array input(af::dim4(1, 1, 3, 3), x);
    const af::array weights(af::dim4(1, 1, 2, 2), w);
    const af::array expected(af::dim4(1, 1, 2, 2), y);
    expectValues(neuro::detail::cudnn::conv2d(input, weights, 1, 0, 1), expected);
}

TEST(CudnnConv2DTest, DoesNotModifyInputOrWeights) {
    const auto input = makeArray(af::dim4(2, 3, 5, 7));
    const auto weights = makeArray(af::dim4(4, 3, 2, 3));
    const auto x = toHost(input);
    const auto w = toHost(weights);
    const auto output = neuro::detail::cudnn::conv2d(input, weights, 1, 0, 1);
    EXPECT_EQ(toHost(input), x);
    EXPECT_EQ(toHost(weights), w);
    EXPECT_EQ(output.dims(), af::dim4(2, 4, 4, 5));
}

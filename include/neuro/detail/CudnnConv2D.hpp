#pragma once

#include <af/array.h>

namespace neuro::detail::cudnn {

af::array conv2d(const af::array& input, const af::array& weights, int stride, int padding,
                 int dilation);

af::array conv2dBackwardData(const af::array& grad, const af::array& weights,
                             const af::dim4& input_shape, int stride, int padding, int dilation);

af::array conv2dBackwardFilter(const af::array& grad, const af::array& input,
                               const af::dim4& weight_shape, int stride, int padding, int dilation);

} // namespace neuro::detail::cudnn
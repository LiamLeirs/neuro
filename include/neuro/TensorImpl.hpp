#pragma once

#include <af/array.h>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace neuro {

class Tensor;

using GradientHook = std::function<void(const Tensor&)>;
using GradientHookRegistry = std::map<std::size_t, GradientHook>;

struct TensorImpl {
    af::array data_;
    af::array grad_;
    bool requires_grad_ = false;

    std::vector<std::shared_ptr<TensorImpl>> dependencies;
    std::function<void()> backward_fn;

    std::shared_ptr<GradientHookRegistry> gradient_hooks_;
    std::size_t next_hook_id_ = 0;
};

} // namespace neuro
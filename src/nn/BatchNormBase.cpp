#include "neuro/nn/BatchNormBase.hpp"

#include "neuro/GradMode.hpp"
#include "neuro/Tensor.hpp"

#include <af/data.h>
#include <af/defines.h>
#include <af/dim4.hpp>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace neuro::nn {

BatchNormBase::BatchNormBase(int num_features, double eps, double momentum)
    : num_features_(num_features), eps_(eps), momentum_(momentum) {
    if (num_features_ <= 0) {
        throw std::invalid_argument("Num features must be greater than zero");
    }
    if (eps_ <= 0 || !std::isfinite(eps_)) {
        throw std::invalid_argument("Eps must be greater than zero and finite");
    }
    if (momentum_ < 0 || momentum_ > 1 || !std::isfinite(momentum_)) {
        throw std::invalid_argument("Momentum must be in [0, 1]");
    }
    gamma_ =
        registerParameter("gamma", Tensor(af::constant(1, af::dim4(1, num_features_), f32), true));
    beta_ =
        registerParameter("beta", Tensor(af::constant(0, af::dim4(1, num_features_), f32), true));
    running_mean_ =
        registerBuffer("running_mean", Tensor(af::constant(0, af::dim4(1, num_features_), f32)));
    running_var_ =
        registerBuffer("running_var", Tensor(af::constant(1, af::dim4(1, num_features_), f32)));
}

Tensor BatchNormBase::gamma() const {
    return gamma_;
}

Tensor BatchNormBase::beta() const {
    return beta_;
}

Tensor BatchNormBase::runningMean() const noexcept {
    return running_mean_;
}

Tensor BatchNormBase::runningVar() const noexcept {
    return running_var_;
}

Tensor BatchNormBase::reduceMean(const Tensor& input, std::span<const int> dims) const {
    Tensor output = input;
    for (auto dim : dims) {
        output = output.mean(dim);
    }
    return output;
}

Tensor BatchNormBase::normalize(const Tensor& input, std::span<const int> dims) const {
    Tensor centered, var;
    if (isTraining()) {
        std::size_t n = 1;
        for (auto dim : dims) {
            n *= input.shape()[dim];
        }
        if (n < 2) {
            throw std::invalid_argument(
                "Batch Norm requires at least 2 values per channel during training");
        }
        Tensor mean = reduceMean(input, dims);
        centered = input - mean;
        var = reduceMean(centered * centered, dims);

        {
            NoGradGuard guard;

            Tensor unbiased_var = var * (n / (n - 1.0));

            running_mean_.copyFrom((1 - momentum_) * running_mean_ + momentum_ * mean);

            running_var_.copyFrom((1 - momentum_) * running_var_ + momentum_ * unbiased_var);
        }
    } else {
        centered = input - running_mean_;
        var = running_var_;
    }
    Tensor normalized = centered / (var + eps_).sqrt();
    return gamma_ * normalized + beta_;
}

} // namespace neuro::nn
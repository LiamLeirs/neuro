#include "neuro/detail/CudnnConv2D.hpp"

// clang-format off
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>

#include <arrayfire.h>
#include <af/cuda.h>
// clang-format on

#include <stdexcept>
#include <string>

namespace neuro::detail::cudnn {

namespace {

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuDNN error: ") + cudnnGetErrorString(status));
    }
}

class Handle {
public:
    Handle() {
        check(cudnnCreate(&handle_));

        try {
            check(cudnnSetStream(handle_, afcu::getStream(af::getDevice())));
        } catch (...) {
            cudnnDestroy(handle_);
            throw;
        }
    }

    ~Handle() {
        cudnnDestroy(handle_);
    }

    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    cudnnHandle_t get() const noexcept {
        return handle_;
    }

private:
    cudnnHandle_t handle_{};
};

class DevicePointer {
public:
    explicit DevicePointer(const af::array& arr) : arr_(arr) {
        if (arr_.isempty()) {
            throw std::invalid_argument("Array is empty");
        }

        if (arr_.type() != f32) {
            throw std::invalid_argument("Expected an FP32 array");
        }

        ptr_ = arr_.device<float>();
    }

    ~DevicePointer() {
        arr_.unlock();
    }

    DevicePointer(const DevicePointer&) = delete;
    DevicePointer& operator=(const DevicePointer&) = delete;

    float* get() const noexcept {
        return ptr_;
    }

private:
    const af::array& arr_;
    float* ptr_{nullptr};
};

class TensorDescriptor {
public:
    TensorDescriptor(int n, int c, int h, int w) {
        check(cudnnCreateTensorDescriptor(&descriptor_));

        try {
            check(cudnnSetTensor4dDescriptor(descriptor_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c,
                                             h, w));
        } catch (...) {
            cudnnDestroyTensorDescriptor(descriptor_);
            throw;
        }
    }

    ~TensorDescriptor() {
        cudnnDestroyTensorDescriptor(descriptor_);
    }

    TensorDescriptor(const TensorDescriptor&) = delete;
    TensorDescriptor& operator=(const TensorDescriptor&) = delete;

    cudnnTensorDescriptor_t get() const noexcept {
        return descriptor_;
    }

private:
    cudnnTensorDescriptor_t descriptor_{};
};

class FilterDescriptor {
public:
    FilterDescriptor(int out_channels, int in_channels, int h, int w) {
        check(cudnnCreateFilterDescriptor(&descriptor_));

        try {
            check(cudnnSetFilter4dDescriptor(descriptor_, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                             out_channels, in_channels, h, w));
        } catch (...) {
            cudnnDestroyFilterDescriptor(descriptor_);
            throw;
        }
    }

    ~FilterDescriptor() {
        cudnnDestroyFilterDescriptor(descriptor_);
    }

    FilterDescriptor(const FilterDescriptor&) = delete;
    FilterDescriptor& operator=(const FilterDescriptor&) = delete;

    cudnnFilterDescriptor_t get() const noexcept {
        return descriptor_;
    }

private:
    cudnnFilterDescriptor_t descriptor_{};
};

class ConvolutionDescriptor {
public:
    ConvolutionDescriptor(int stride, int padding, int dilation) {
        check(cudnnCreateConvolutionDescriptor(&descriptor_));

        try {
            check(cudnnSetConvolution2dDescriptor(descriptor_, padding, padding, stride, stride,
                                                  dilation, dilation, CUDNN_CROSS_CORRELATION,
                                                  CUDNN_DATA_FLOAT));

            check(cudnnSetConvolutionMathType(descriptor_, CUDNN_FMA_MATH));
        } catch (...) {
            cudnnDestroyConvolutionDescriptor(descriptor_);
            throw;
        }
    }

    ~ConvolutionDescriptor() {
        cudnnDestroyConvolutionDescriptor(descriptor_);
    }

    ConvolutionDescriptor(const ConvolutionDescriptor&) = delete;
    ConvolutionDescriptor& operator=(const ConvolutionDescriptor&) = delete;

    cudnnConvolutionDescriptor_t get() const noexcept {
        return descriptor_;
    }

private:
    cudnnConvolutionDescriptor_t descriptor_{};
};

} // namespace

} // namespace neuro::detail::cudnn
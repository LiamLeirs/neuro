#include "neuro/detail/CudnnConv2D.hpp"

// clang-format off
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>
#include <arrayfire.h>
#include <af/cuda.h>
// clang-format on

#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace neuro::detail::cudnn {
namespace {

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuDNN error: ") + cudnnGetErrorString(status));
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(status));
}

// Each thread/device owns its handle and scratch storage. Rebind the stream on every call.
constexpr std::size_t workspace_limit = 128ULL * 1024 * 1024;
class Workspace {
public:
    Workspace() = default;
    ~Workspace() {
        if (ptr_)
            cudaFree(ptr_);
    }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    void* reserve(std::size_t bytes) {
        if (!bytes)
            return nullptr;
        if (bytes > capacity_) {
            if (ptr_) {
                check(cudaFree(ptr_));
                ptr_ = nullptr;
                capacity_ = 0;
            }
            check(cudaMalloc(&ptr_, bytes));
            capacity_ = bytes;
        }
        return ptr_;
    }

private:
    void* ptr_{};
    std::size_t capacity_{};
};

class Handle {
public:
    Handle() {
        check(cudnnCreate(&handle_));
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
        if (arr.isempty() || arr.type() != f32)
            throw std::invalid_argument("Expected a non-empty FP32 array");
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
    float* ptr_{};
};

using Shape = std::array<int, 4>;
Shape checkedShape(const af::dim4& dims) {
    Shape result{};
    for (int i = 0; i < 4; ++i) {
        if (dims[i] <= 0 || dims[i] > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid cuDNN dimension");
        result[i] = static_cast<int>(dims[i]);
    }
    return result;
}
Shape checkedArray(const af::array& arr) {
    if (arr.isempty() || arr.type() != f32)
        throw std::invalid_argument("Expected a non-empty FP32 array");
    return checkedShape(arr.dims());
}

class TensorDescriptor {
public:
    explicit TensorDescriptor(const Shape& s) {
        check(cudnnCreateTensorDescriptor(&descriptor_));
        try {
            check(cudnnSetTensor4dDescriptor(descriptor_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, s[0],
                                             s[1], s[2], s[3]));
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
    explicit FilterDescriptor(const Shape& s) {
        check(cudnnCreateFilterDescriptor(&descriptor_));
        try {
            check(cudnnSetFilter4dDescriptor(descriptor_, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, s[0],
                                             s[1], s[2], s[3]));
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

Shape outputShape(const Shape& x, const Shape& w, int stride, int padding, int dilation) {
    if (stride <= 0 || padding < 0 || dilation <= 0 || x[1] != w[1])
        throw std::invalid_argument("Invalid convolution parameters or channels");
    Shape y{x[0], w[0], 0, 0};
    for (int i = 2; i < 4; ++i) {
        const long long extent = x[i] + 2LL * padding - 1LL * dilation * (w[i] - 1) - 1;
        if (extent < 0 || extent / stride + 1 > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid convolution output size");
        y[i] = static_cast<int>(extent / stride + 1);
    }
    return y;
}

// All descriptors use fixed FP32, NCHW and cross-correlation; these are implicit in the key.
using Key = std::array<int, 11>;
Key keyFor(const Shape& x, const Shape& w, int s, int p, int d) {
    return {x[0], x[1], x[2], x[3], w[0], w[1], w[2], w[3], s, p, d};
}
template <class Algo> struct Selection {
    Algo algorithm;
    std::size_t bytes;
};
using Forward = Selection<cudnnConvolutionFwdAlgo_t>;
using Data = Selection<cudnnConvolutionBwdDataAlgo_t>;
using Filter = Selection<cudnnConvolutionBwdFilterAlgo_t>;

struct Context {
    Handle handle;
    Workspace workspace;
    std::map<Key, Forward> forward;
    std::map<Key, Data> data;
    std::map<Key, Filter> filter;
};
// Device-specific destruction is necessary when a thread has used multiple GPUs.
struct Contexts {
    std::map<int, std::unique_ptr<Context>> devices;
    ~Contexts() {
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess;
        for (auto& [device, context] : devices) {
            if (cudaSetDevice(device) == cudaSuccess)
                context.reset();
            else
                (void)context.release(); // CUDA may already be shutting down.
        }
        if (restore)
            cudaSetDevice(previous);
    }
};
Context& contextFor(cudaStream_t stream) {
    thread_local Contexts contexts;
    int device = 0;
    check(cudaGetDevice(&device));
    auto& context = contexts.devices[device];
    if (!context)
        context = std::make_unique<Context>();
    check(cudnnSetStream(context->handle.get(), stream));
    return *context;
}

template <class Perf, class Algo, class MaxCount, class Query, class Size>
Selection<Algo> selectAlgorithm(Algo fallback, MaxCount maxCount, Query query, Size size) {
    int count = 0;
    check(maxCount(&count));
    if (count <= 0)
        throw std::runtime_error("cuDNN returned no algorithm capacity");
    std::vector<Perf> candidates(count);
    int returned = 0;
    check(query(count, &returned, candidates.data()));
    for (int i = 0; i < returned; ++i) {
        const auto& c = candidates[i];
        if (c.status != CUDNN_STATUS_SUCCESS || c.mathType != CUDNN_FMA_MATH ||
            c.memory > workspace_limit)
            continue;
        std::size_t bytes = 0;
        auto status = size(c.algo, &bytes);
        if (status == CUDNN_STATUS_NOT_SUPPORTED)
            continue;
        check(status);
        if (bytes <= workspace_limit)
            return {c.algo, bytes};
    }
    std::size_t bytes = 0;
    check(size(fallback, &bytes));
    if (bytes > workspace_limit)
        throw std::runtime_error("No suitable cuDNN algorithm");
    return {fallback, bytes};
}

template <class Cache, class Select> auto cached(Cache& cache, const Key& key, Select select) {
    if (auto it = cache.find(key); it != cache.end())
        return it->second;
    auto result = select();
    // Bound cache growth for workloads with dynamic shapes.
    if (cache.size() >= 256)
        cache.clear();
    cache.emplace(key, result);
    return result;
}

Forward forwardAlgorithm(Context& ctx, const Key& key, cudnnTensorDescriptor_t x,
                         cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                         cudnnTensorDescriptor_t y) {
    auto h = ctx.handle.get();
    return cached(ctx.forward, key, [&] {
        return selectAlgorithm<cudnnConvolutionFwdAlgoPerf_t>(
            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
            [&](int* n) { return cudnnGetConvolutionForwardAlgorithmMaxCount(h, n); },
            [&](int n, int* r, auto* p) {
                return cudnnGetConvolutionForwardAlgorithm_v7(h, x, w, conv, y, n, r, p);
            },
            [&](auto a, std::size_t* b) {
                return cudnnGetConvolutionForwardWorkspaceSize(h, x, w, conv, y, a, b);
            });
    });
}
Data dataAlgorithm(Context& ctx, const Key& key, cudnnTensorDescriptor_t x,
                   cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                   cudnnTensorDescriptor_t y) {
    auto h = ctx.handle.get();
    return cached(ctx.data, key, [&] {
        return selectAlgorithm<cudnnConvolutionBwdDataAlgoPerf_t>(
            CUDNN_CONVOLUTION_BWD_DATA_ALGO_0,
            [&](int* n) { return cudnnGetConvolutionBackwardDataAlgorithmMaxCount(h, n); },
            [&](int n, int* r, auto* p) {
                return cudnnGetConvolutionBackwardDataAlgorithm_v7(h, w, y, conv, x, n, r, p);
            },
            [&](auto a, std::size_t* b) {
                return cudnnGetConvolutionBackwardDataWorkspaceSize(h, w, y, conv, x, a, b);
            });
    });
}
Filter filterAlgorithm(Context& ctx, const Key& key, cudnnTensorDescriptor_t x,
                       cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                       cudnnTensorDescriptor_t y) {
    auto h = ctx.handle.get();
    return cached(ctx.filter, key, [&] {
        return selectAlgorithm<cudnnConvolutionBwdFilterAlgoPerf_t>(
            CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0,
            [&](int* n) { return cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(h, n); },
            [&](int n, int* r, auto* p) {
                return cudnnGetConvolutionBackwardFilterAlgorithm_v7(h, x, y, conv, w, n, r, p);
            },
            [&](auto a, std::size_t* b) {
                return cudnnGetConvolutionBackwardFilterWorkspaceSize(h, x, y, conv, w, a, b);
            });
    });
}

af::array packed(const af::array& a) {
    return af::reorder(a, 3, 2, 1, 0).copy();
}
af::array allocate(const Shape& s) {
    return af::array(af::dim4(s[3], s[2], s[1], s[0]), f32);
}
cudaStream_t currentStream() {
    if (af::getActiveBackend() != AF_BACKEND_CUDA)
        throw std::runtime_error("cuDNN requires the ArrayFire CUDA backend");
    const int device = af::getDevice();
    check(cudaSetDevice(afcu::getNativeId(device)));
    return afcu::getStream(device);
}
void finish(cudaStream_t stream, cudnnStatus_t status) {
    const auto sync = cudaStreamSynchronize(stream);
    check(status);
    check(sync);
}
constexpr float alpha = 1.0f, beta = 0.0f;
} // namespace

af::array conv2d(const af::array& input, const af::array& weights, int stride, int padding,
                 int dilation) {
    const auto x = checkedArray(input), w = checkedArray(weights);
    const auto y = outputShape(x, w, stride, padding, dilation);
    const auto stream = currentStream();
    auto& ctx = contextFor(stream);
    TensorDescriptor xd(x), yd(y);
    FilterDescriptor wd(w);
    ConvolutionDescriptor cd(stride, padding, dilation);
    const auto algo = forwardAlgorithm(ctx, keyFor(x, w, stride, padding, dilation), xd.get(),
                                       wd.get(), cd.get(), yd.get());
    auto* workspace = ctx.workspace.reserve(algo.bytes);
    const auto px = packed(input), pw = packed(weights);
    auto out = allocate(y);
    {
        DevicePointer xp(px), wp(pw), yp(out);
        finish(stream, cudnnConvolutionForward(ctx.handle.get(), &alpha, xd.get(), xp.get(),
                                               wd.get(), wp.get(), cd.get(), algo.algorithm,
                                               workspace, algo.bytes, &beta, yd.get(), yp.get()));
    }
    return af::reorder(out, 3, 2, 1, 0);
}

af::array conv2dBackwardData(const af::array& grad, const af::array& weights,
                             const af::dim4& input_shape, int stride, int padding, int dilation) {
    const auto x = checkedShape(input_shape), w = checkedArray(weights), y = checkedArray(grad);
    if (y != outputShape(x, w, stride, padding, dilation))
        throw std::invalid_argument("Invalid output gradient shape");
    const auto stream = currentStream();
    auto& ctx = contextFor(stream);
    TensorDescriptor xd(x), yd(y);
    FilterDescriptor wd(w);
    ConvolutionDescriptor cd(stride, padding, dilation);
    const auto algo = dataAlgorithm(ctx, keyFor(x, w, stride, padding, dilation), xd.get(),
                                    wd.get(), cd.get(), yd.get());
    auto* workspace = ctx.workspace.reserve(algo.bytes);
    const auto py = packed(grad), pw = packed(weights);
    auto out = allocate(x);
    {
        DevicePointer yp(py), wp(pw), xp(out);
        finish(stream,
               cudnnConvolutionBackwardData(ctx.handle.get(), &alpha, wd.get(), wp.get(), yd.get(),
                                            yp.get(), cd.get(), algo.algorithm, workspace,
                                            algo.bytes, &beta, xd.get(), xp.get()));
    }
    return af::reorder(out, 3, 2, 1, 0);
}

af::array conv2dBackwardFilter(const af::array& grad, const af::array& input,
                               const af::dim4& weight_shape, int stride, int padding,
                               int dilation) {
    const auto x = checkedArray(input), w = checkedShape(weight_shape), y = checkedArray(grad);
    if (y != outputShape(x, w, stride, padding, dilation))
        throw std::invalid_argument("Invalid output gradient shape");
    const auto stream = currentStream();
    auto& ctx = contextFor(stream);
    TensorDescriptor xd(x), yd(y);
    FilterDescriptor wd(w);
    ConvolutionDescriptor cd(stride, padding, dilation);
    const auto algo = filterAlgorithm(ctx, keyFor(x, w, stride, padding, dilation), xd.get(),
                                      wd.get(), cd.get(), yd.get());
    auto* workspace = ctx.workspace.reserve(algo.bytes);
    const auto px = packed(input), py = packed(grad);
    auto out = allocate(w);
    {
        DevicePointer xp(px), yp(py), wp(out);
        finish(stream,
               cudnnConvolutionBackwardFilter(ctx.handle.get(), &alpha, xd.get(), xp.get(),
                                              yd.get(), yp.get(), cd.get(), algo.algorithm,
                                              workspace, algo.bytes, &beta, wd.get(), wp.get()));
    }
    return af::reorder(out, 3, 2, 1, 0);
}
} // namespace neuro::detail::cudnn

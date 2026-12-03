# Neuro

![CI](https://github.com/LiamLeirs/neuro/actions/workflows/ci.yml/badge.svg)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![CUDA](https://img.shields.io/badge/CUDA-enabled-76B900)
![CPU](https://img.shields.io/badge/CPU-enabled-blue)
![License](https://img.shields.io/badge/license-MIT-blue)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey)

Neuro is a GPU-first deep learning library written in C++20, built on top of ArrayFire with CUDA and CPU backend support and optional native cuDNN convolution acceleration. It implements a custom reverse-mode automatic differentiation engine and provides a PyTorch-inspired API for building, training, evaluating and interpreting neural networks.

The project aims to explore the internal workings of deep learning frameworks, from tensor operations and computational graphs to gradient propagation, model optimization, GPU acceleration and neural network interpretability.

Neuro is currently in early development and targets Linux systems with either a CPU or a CUDA-compatible NVIDIA GPU.

## Features

- **GPU-accelerated tensors** — Tensor arithmetic, broadcasting, matrix multiplication, reductions, indexing, reshaping and dimension reordering powered by ArrayFire.
- **Configurable backend** — CUDA acceleration by default, with CPU support selected at build time.
- **Automatic differentiation** — Dynamic computational graphs, reverse-mode gradient propagation and gradient tracking control.
- **Neural networks** — Fully connected and convolutional layers, pooling, flattening, activation functions, dropout and batch normalization.
- **Model architecture** — Sequential models, custom nested modules, recursive parameter and buffer registration, residual blocks and ResNet18.
- **Model inspection and persistence** — Named parameters and buffers, hierarchical model summaries, model serialization and training checkpoints.
- **Optimizers** — Stochastic Gradient Descent (SGD), Adam and AdamW, with weight decay support.
- **Loss functions** — Mean Squared Error (MSE), Mean Absolute Error (MAE) and Cross-Entropy Loss.
- **Data utilities** — Dataset abstractions, batched data loading, shuffling, optimized MNIST and CIFAR-10 loading, composable transforms, normalization and random image augmentation.
- **Training utilities** — Reusable training and evaluation loops, per-epoch validation, extensible metrics, learning rate scheduling, early stopping, best-model checkpointing and training history.
- **Performance monitoring** — Configurable training verbosity, batch progress, throughput reporting, estimated remaining time and execution phase profiling.
- **Visualization** — Custom SVG plotting, native graphical display, live training dashboards, tensor image visualization and feature map grids through optional ArrayFire Forge integration.
- **Neural network interpretability** — Grad-CAM and Layer-CAM for class-specific visual explanations, intermediate activation and gradient capture, heatmap interpolation, colormaps and image overlays.
- **Module inspection and hooks** — Hierarchical module discovery, named submodule lookup, forward hooks and tensor gradient hooks with removable handles.
- **Native cuDNN acceleration** — Optional FP32 convolution forward and backward acceleration with cached algorithm selection and reusable workspace.
- **CMake integration** — Installable CMake package with support for `find_package(Neuro)`.
- **Unit testing** — Self-contained GoogleTest suite covering tensor operations, automatic differentiation, neural network components, datasets, training utilities and visualization without requiring external datasets.
- **Continuous integration** — Prebuilt CPU and CUDA dependency images, compiler caching and automated build verification and CPU testing through GitHub Actions.

## Quick Start

### Automatic Differentiation

Neuro automatically constructs a computational graph during the forward pass and computes gradients through reverse-mode automatic differentiation.

```cpp
#include <neuro/Tensor.hpp>
#include <iostream>

using namespace neuro;

int main() {
    Tensor x({2.0f}, true);
    Tensor y({3.0f}, true);

    Tensor z = x * y + x;
    z.backward();

    std::cout << "Result: " << z << '\n';
    std::cout << "Gradient of x: " << x.grad().scalar<float>() << '\n';
    std::cout << "Gradient of y: " << y.grad().scalar<float>() << '\n';
}
```

The resulting value is `8`, with gradients of `4` and `2` with respect to `x` and `y`, respectively.

### Training a Neural Network

Neuro provides a high-level training API for building and training neural networks with minimal boilerplate.

```cpp
#include <neuro/Tensor.hpp>
#include <neuro/Trainer.hpp>
#include <neuro/data/TensorDataset.hpp>
#include <neuro/data/DataLoader.hpp>
#include <neuro/nn/Linear.hpp>
#include <neuro/nn/Sequential.hpp>
#include <neuro/nn/Tanh.hpp>
#include <neuro/nn/Sigmoid.hpp>
#include <neuro/nn/loss/MSELoss.hpp>
#include <neuro/optim/Adam.hpp>

using namespace neuro;

int main() {
    TensorDataset dataset(
        {
            Tensor{0.f, 0.f},
            Tensor{0.f, 1.f},
            Tensor{1.f, 0.f},
            Tensor{1.f, 1.f}
        },
        {
            Tensor{0.f},
            Tensor{1.f},
            Tensor{1.f},
            Tensor{0.f}
        }
    );

    DataLoader loader(dataset, 4, true);

    nn::Sequential model(
        nn::Linear(2, 8),
        nn::Tanh(),
        nn::Linear(8, 1),
        nn::Sigmoid()
    );

    nn::MSELoss criterion;
    Adam optimizer(model.parameters(), 0.01);

    Trainer trainer(model, optimizer, criterion);
    trainer.fit(loader, 1000);
}
```

The example trains a small multilayer perceptron to learn the XOR function. Gradient computation, parameter updates and loss tracking are handled automatically by the Trainer.

### Validation, Scheduling and Early Stopping

Trainer supports a separate validation loader and optional learning rate scheduling and early stopping.

```cpp
// After constructing a model, optimizer, trainer and data loaders:
CosineAnnealingLR scheduler(optimizer, 50, 1e-5);
EarlyStopping stopping(PlateauMode::Min, 10);

trainer.setScheduler(scheduler);
trainer.setEarlyStopping(stopping, "val_loss");

auto history = trainer.fit(train_loader, val_loader, 50);
```

Training history includes training metrics, validation metrics prefixed with `val_`, and the learning rate used during each epoch (`lr`).

The following learning rate schedulers are supported:

- StepLR
- ExponentialLR
- CosineAnnealingLR
- ReduceLROnPlateau

Metric-based scheduling and early stopping can monitor loss or registered training and validation metrics.

Trainer borrows the scheduler and EarlyStopping instances; they must remain alive while registered and in use. EarlyStopping state persists across calls to `fit()`. Call `reset()` on the EarlyStopping instance to resume after stopping, or detach it using `clearEarlyStopping()`.

The stopping epoch is included in the history. Best weights are not automatically restored by early stopping, but can be saved and explicitly reloaded through model checkpointing.

### Model Architecture and Checkpointing

Neuro supports custom nested modules with recursive parameter and buffer registration, enabling architectures that extend beyond sequential models.

Residual connections, hierarchical model summaries and ResNet18 with a CIFAR-compatible stem are supported.

```cpp
#include <neuro/models/ResNet.hpp>
#include <neuro/nn/Summary.hpp>

neuro::models::ResNet18 model(
    10,
    neuro::models::ResNetStem::CIFAR
);

neuro::nn::summary(model);
```

Model summaries provide a hierarchical overview of the architecture, including parameter and buffer counts.

Neuro also supports model state serialization, optimizer state serialization and training checkpoints.

Best-model checkpointing can monitor a validation metric independently of early stopping. The following example assumes a configured model, trainer and data loaders:

```cpp
#include <neuro/Serialization.hpp>
#include <neuro/training/ModelCheckpoint.hpp>

using namespace neuro;

ModelCheckpoint checkpoint("best_model.neuro", PlateauMode::Max);
trainer.setCheckpoint(checkpoint, "val_accuracy");

// Register an accuracy metric before training.
trainer.fit(train_loader, val_loader, 100);

saveCheckpoint(trainer.stateDict(), "training_checkpoint.neuro");

model.loadStateDict(load("best_model.neuro"));
```

The training checkpoint captures the trainer state at the time of saving. The best-model file contains model state selected according to the monitored validation metric.

Reloading the selected model before final test evaluation allows the test set to remain independent of model selection.

### Training Progress and Profiling

Training output can be configured through three verbosity levels:

| Verbosity | Description |
|-----------|-------------|
| `Silent` | Disable training progress output |
| `Epoch` | Report metrics after each epoch |
| `Batch` | Display batch-level progress, loss, throughput and ETA |

```cpp
trainer.setVerbosity(Verbosity::Batch);
```

Optional execution profiling provides detailed timing information for individual training and evaluation phases.

```cpp
trainer.setProfiling(true);
```

The profiler measures:

- Data loading
- Gradient clearing
- Forward computation
- Loss computation
- Backward computation
- Optimizer updates
- Metric computation

Profiling results are retained in the trainer's profiling history.

Profiling introduces synchronization and materialization overhead to obtain meaningful GPU execution timings. It is disabled by default and is primarily intended for performance analysis and benchmarking.

### Dataset Transforms

Transforms can be composed and applied lazily to dataset samples or batches. For example, a CIFAR-10 training pipeline can use:

```cpp
#include <neuro/data/TransformDataset.hpp>
#include <neuro/data/transforms/Compose.hpp>
#include <neuro/data/transforms/RandomCrop.hpp>
#include <neuro/data/transforms/RandomHorizontalFlip.hpp>
#include <neuro/data/transforms/Normalize.hpp>

using namespace neuro;
using namespace neuro::transforms;

// Given an existing CIFAR-10 training dataset:
TransformDataset train(
    train_dataset,
    Compose(
        RandomCrop(32, 32, 4),
        RandomHorizontalFlip(0.5),
        Normalize(
            {0.4914f, 0.4822f, 0.4465f},
            {0.2470f, 0.2435f, 0.2616f}
        )
    )
);
```

Validation and test datasets should use normalization without random augmentation.

TransformDataset borrows the underlying dataset and owns its transforms. Batch-capable pipelines use optimized batch processing; other pipelines fall back to individual samples.

### Visualizing Training History

The plotting API accepts training history directly or arbitrary numerical series. It renders SVG files without an additional plotting dependency.

```cpp
#include <neuro/viz/Plot.hpp>

// After constructing a trainer and data loader:
auto history = trainer.fit(loader, 10);

neuro::viz::Plot plot;

plot.addSeries(history, "loss")
    .title("Training Loss")
    .xlabel("Epoch")
    .ylabel("Loss");

plot.save("loss.svg");
plot.show();
```

Multiple series can be added to the same plot. Use `clear()` to reset the series and labels before creating another plot. `save()` and `show()` do not modify the plot.

`show()` requires Linux, `xdg-open` and a graphical environment with an SVG-capable default application. It may block depending on the viewer. Successful calls retain a temporary SVG in `/tmp` so the viewer can access it.

SVG export does not require a graphical environment.

### Live Training Visualization

Neuro supports native plot display and live visualization of training and validation metrics through optional ArrayFire Forge integration.

Live visualization can be enabled directly through the Trainer:

```cpp
trainer.setLiveVisualization(true);

auto history = trainer.fit(train_loader, val_loader, 100);
```

Training executes in a background worker while graphical rendering remains on the main thread.

The training dashboard automatically displays registered training metrics and their corresponding validation metrics when available.

Closing the visualization windows does not interrupt training.

Native plot display is also available through the existing plotting API:

```cpp
neuro::viz::Plot plot;

plot.addSeries(history, "loss")
    .title("Training Loss")
    .xlabel("Epoch")
    .ylabel("Loss");

plot.showNative();
```

Native plot display and live training visualization require both `NEURO_ENABLE_FORGE` and `NEURO_ENABLE_SVG_RASTERIZATION` to be enabled during CMake configuration.

SVG export remains available without these optional dependencies.

### Neural Network Interpretability

Neuro provides tools for inspecting intermediate neural network representations and generating class-specific visual explanations.

#### Module Discovery

Nested neural network modules can be inspected through hierarchical module paths:

```cpp
for (const auto& [name, module] : model.namedModules()) {
    std::cout << name << '\n';
}
```

Individual submodules can be accessed directly:

```cpp
auto& layer = model.getSubmodule("stages.3.1");
```

#### Activation Capture and Feature Maps

Intermediate activations can be captured without modifying the model architecture.

```cpp
#include <neuro/interpret/ActivationCapture.hpp>
#include <neuro/viz/FeatureMaps.hpp>

// Given a model and an input image batch:
neuro::interpret::ActivationCapture capture(
    model.getSubmodule("stages.0.1")
);

model.eval();
model(input);

neuro::viz::showFeatureMaps(
    capture.activations(),
    0,
    64
);
```

Feature maps are normalized independently per channel and displayed in an automatically arranged image grid.

#### Grad-CAM and Layer-CAM

Neuro implements two gradient-based class activation mapping methods:

- **Grad-CAM** — Computes channel-wise importance weights using spatially averaged gradients.
- **Layer-CAM** — Computes spatially varying importance weights using positive gradients at individual feature map locations.

Both methods generate class-specific heatmaps from intermediate convolutional representations.

```cpp
#include <neuro/interpret/GradCAM.hpp>
#include <neuro/interpret/LayerCAM.hpp>
#include <neuro/viz/Heatmap.hpp>
#include <neuro/viz/Image.hpp>

// Given a trained model, an original image batch,
// its normalized representation and a target class:

neuro::interpret::GradCAM gradcam(model, "stages.3.1");
neuro::interpret::LayerCAM layercam(model, "stages.3.1");

auto grad_heatmap = gradcam.generate(normalized, target_class);
auto layer_heatmap = layercam.generate(normalized, target_class);

auto overlay = neuro::viz::overlayHeatmap(
    image,
    layer_heatmap,
    0.5f,
    neuro::viz::Colormap::Jet
);

neuro::viz::showImages(overlay, 1, 1);
```

CAM generation temporarily switches the model to evaluation mode and enables gradient computation. Existing module training modes, parameter gradients and gradient tracking state are restored after generation.

Heatmaps are returned as detached tensors with shape `(N, 1, H, W)` and are independently normalized for each batch sample.

Available colormaps include:

- Jet
- Viridis
- Inferno
- Grayscale

Heatmaps can be resized, colorized and overlaid on input images independently of the graphical visualization backend.

#### Grad-CAM and Layer-CAM Comparison

The following example compares both explanation methods across all four stages of a trained ResNet18 model.

![Grad-CAM and Layer-CAM comparison](docs/images/cam_comparison.png)

The top row displays Grad-CAM explanations, while the bottom row displays Layer-CAM explanations. Each row contains the original image followed by explanations generated at progressively deeper network stages.

Layer-CAM retains spatially varying gradient information, which can produce more localized explanations in earlier network layers. Deeper layers provide coarser spatial representations due to their reduced feature map resolution.

The visualizations are qualitative explanations rather than quantitative measurements of explanation accuracy. Independently normalized heatmaps should not be interpreted as directly comparable attribution magnitudes.

## Requirements

Neuro currently targets Linux and supports ArrayFire's CUDA and CPU backends.

### System Requirements

- Linux
- For CUDA execution: a CUDA-compatible NVIDIA GPU and compatible NVIDIA drivers

### Build Dependencies

- C++ compiler with C++20 support
- CMake 3.24 or newer
- ArrayFire with support for the selected backend (CPU or CUDA)
- NVIDIA CUDA Toolkit (CUDA builds only)

### Optional Dependencies

- NVIDIA cuDNN — required only when `NEURO_ENABLE_CUDNN=ON`
- Ninja — recommended build system
- ccache — optional compiler caching
- GoogleTest — automatically downloaded by CMake when unit testing is enabled
- xdg-open — required only for displaying SVG plots through `Plot::show()`
- ArrayFire Forge — required for native graphical visualization.
- librsvg and Cairo — required for native SVG plot rasterization.
- pkg-config — required to locate SVG rasterization dependencies.

### Dataset Requirements

No external datasets are required to build Neuro, consume the installed library or execute its unit test suite.

MNIST and CIFAR-10 must only be downloaded when running the corresponding dataset-based training examples or profiling experiments.

### Development Environment

Neuro has been developed and tested using the following environment:

- CachyOS (Arch Linux)
- Intel Core i7-10700
- NVIDIA GeForce RTX 3070 (8 GB)
- 16 GB system memory
- CUDA 13.5
- ArrayFire 3.10.1
- cuDNN 9.28.1 (optional accelerated convolution backend)

The continuous integration environment uses Ubuntu 24.04 with ArrayFire 3.10.0 and CUDA Toolkit 12.8.1 for CUDA compilation verification.

Other environments may work but have not been validated.

## Building from Source

Ensure that all required dependencies are installed before building Neuro.

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/LiamLeirs/neuro
cd neuro
```

Configure and build the library in Release mode:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

By default, only the Neuro library is built.

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `NEURO_BACKEND` | `CUDA` | Select `CUDA` or `CPU` |
| `NEURO_BUILD_EXAMPLES` | `OFF` | Build example applications |
| `NEURO_BUILD_TESTS` | `OFF` | Build unit tests |
| `NEURO_ENABLE_CUDNN` | `OFF` | Enable native cuDNN convolution acceleration (CUDA only) |
| `NEURO_ENABLE_FORGE` | `OFF` | Enable native graphical visualization |
| `NEURO_ENABLE_SVG_RASTERIZATION` | `OFF` | Enable in-memory SVG rasterization using librsvg and Cairo |

To build Neuro with examples and unit tests enabled:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BUILD_EXAMPLES=ON \
    -DNEURO_BUILD_TESTS=ON

cmake --build build -j
```

Building examples does not require downloading their datasets. Dataset files are only needed when executing the corresponding examples.

### Backend Selection

CUDA is the default backend. To build for CPU instead, use:

```bash
cmake -S . -B build/cpu \
    -DNEURO_BACKEND=CPU \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build/cpu -j
```

The public API is identical for both backends. The backend is selected at configuration time, not at runtime. Installed packages retain the backend selected when building Neuro.

### Optional cuDNN Acceleration

Neuro supports optional native cuDNN acceleration for FP32 convolution forward and backward operations.

The accelerated implementation uses:

- Native cuDNN convolution operations
- Heuristic convolution algorithm selection
- Cached algorithm selection
- Reusable workspace management
- ArrayFire CUDA device pointer and stream interoperability

Install a compatible CUDA Toolkit and cuDNN development package, including headers and libraries, before enabling this option.

On Arch Linux or CachyOS:

```bash
sudo pacman -S cuda cudnn
```

Configure Neuro with cuDNN enabled:

```bash
cmake -S . -B build-cudnn \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=ON \
    -DNEURO_BUILD_EXAMPLES=ON \
    -DNEURO_BUILD_TESTS=ON

cmake --build build-cudnn -j
```

cuDNN acceleration does not change the public Tensor or neural network module API.

FP32 convolutions use the native cuDNN implementation when enabled. Other tensor operations and non-FP32 convolutions continue to use ArrayFire.

CPU builds must leave cuDNN disabled.

CMake locates existing CUDA, ArrayFire and cuDNN installations; it does not install these dependencies automatically.

### Optional Native Visualization

Neuro supports native graphical visualization through ArrayFire Forge and optional in-memory SVG rasterization.

On Arch Linux or CachyOS, the SVG rasterization dependencies can be installed using:

```bash
sudo pacman -S librsvg cairo pkgconf
```

ArrayFire must be installed with compatible Forge support for native graphical visualization.

Configure Neuro with native visualization enabled:

```bash
cmake -S . -B build-cudnn \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=ON \
    -DNEURO_ENABLE_FORGE=ON \
    -DNEURO_ENABLE_SVG_RASTERIZATION=ON \
    -DNEURO_BUILD_EXAMPLES=ON \
    -DNEURO_BUILD_TESTS=ON

cmake --build build-cudnn -j
```

The visualization options are independent of native cuDNN acceleration.

Tensor image and feature map display require Forge support. Native plot display and live training dashboards additionally require SVG rasterization support.

Grad-CAM, Layer-CAM, feature map preparation and heatmap processing remain available without graphical visualization dependencies.

Native graphical display requires a compatible graphical environment.

### Locating ArrayFire

If CMake cannot locate ArrayFire automatically, specify its installation prefix:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/path/to/arrayfire
```

### Using Ninja and Compiler Caching

Ninja and ccache can optionally be used to reduce repeated compilation work during development.

```bash
cmake -S . -B build-ninja -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

cmake --build build-ninja -j
```

Both Ninja and ccache must be installed before using this configuration.

## Installation

After building Neuro, install the library, public headers and CMake package configuration:

```bash
sudo cmake --install build
```

Alternatively, install Neuro to a custom location without requiring administrator privileges:

```bash
cmake --install build --prefix "$HOME/.local"
```

To install the cuDNN-enabled configuration instead:

```bash
cmake --install build-cudnn --prefix "$HOME/.local"
```

Once installed, Neuro can be consumed by external CMake projects without manually configuring include directories or linking dependencies.

## Using Neuro in Your Project

Once Neuro is installed, it can be integrated into any CMake-based C++ project using `find_package()`.

### CMake Integration

```cmake
cmake_minimum_required(VERSION 3.24)

project(my_project LANGUAGES CXX)

find_package(Neuro 0.5 CONFIG REQUIRED)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE Neuro::Neuro)
```

The `Neuro::Neuro` target automatically propagates the required include directories, C++20 compiler requirements and ArrayFire dependency.

For cuDNN-enabled installations, the package also resolves the CUDA Toolkit and cuDNN dependencies.

### Example Application

```cpp
#include <neuro/Tensor.hpp>
#include <iostream>

int main() {
    neuro::Tensor x{1.0f, 2.0f, 3.0f};
    neuro::Tensor y = x * 2.0f;

    std::cout << y << '\n';

    return 0;
}
```

### Building Your Application

If Neuro is installed in a standard system location:

```bash
cmake -S . -B build
cmake --build build
./build/my_app
```

If Neuro is installed in a custom location, specify its installation prefix:

```bash
cmake -S . -B build \
    -DCMAKE_PREFIX_PATH=/path/to/neuro

cmake --build build
./build/my_app
```

Dependencies are resolved automatically during CMake configuration, provided that they are installed and discoverable.

### Version Compatibility

Neuro uses semantic versioning. During pre-1.0 development, the CMake package declares compatibility within the same minor version.

For example, a project requesting Neuro 0.4.0 can accept version 0.4.1, but not version 0.5.0.

## Examples

Neuro includes several example applications demonstrating its tensor, automatic differentiation and neural network APIs.

| Example | Description | External dataset |
|---------|-------------|------------------|
| Linear Regression | Learn a linear relationship using gradient-based optimization. | None |
| XOR Classification | Train a multilayer perceptron to learn a non-linear function. | None |
| MNIST Classification | Train and evaluate a multilayer perceptron on handwritten digits. | MNIST |
| MNIST CNN | Train a convolutional network on handwritten digits. | MNIST |
| CIFAR-10 CNN | Train a convolutional network on color images and export training curves. | CIFAR-10 |
| CIFAR-10 ResNet18 | Train a residual network with validation, checkpointing and profiling support. | CIFAR-10 |
| Feature Map Visualization | Display intermediate feature maps in an image grid. | None |
| ResNet18 Grad-CAM | Generate class-specific explanations from multiple network stages. | CIFAR-10 |
| ResNet18 CAM Comparison | Compare Grad-CAM and Layer-CAM explanations. | CIFAR-10 |

### Running the Examples

Build Neuro with examples enabled:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BUILD_EXAMPLES=ON

cmake --build build -j
```

Run the examples from the repository root:

```bash
./build/examples/neuro_linear_regression
./build/examples/neuro_xor
./build/examples/neuro_mnist
./build/examples/neuro_cnn
./build/examples/neuro_cifar10
./build/examples/neuro_resnet
```

The linear regression and XOR examples can be executed immediately after building.

Download the relevant dataset before executing the MNIST or CIFAR-10 examples.

### Interpretability Examples

The ResNet18 interpretability examples use a trained model checkpoint and the CIFAR-10 test dataset.

Generate Grad-CAM explanations:

```bash
./build-cudnn/examples/resnet18_gradcam \
    results/resnet18/best_model.neuro \
    data/cifar10/test_batch.bin 42
```

Compare Grad-CAM and Layer-CAM:

```bash
./build-cudnn/examples/resnet18_cam_comparison \
    results/resnet18/best_model.neuro \
    data/cifar10/test_batch.bin 42
```

The sample index selects an image from the test dataset.

By default, explanations are generated for the predicted class. The comparison example also accepts an optional target class index:

```bash
./build-cudnn/examples/resnet18_cam_comparison \
    results/resnet18/best_model.neuro \
    data/cifar10/test_batch.bin 42 3
```

This allows explanations to be generated for alternative classes independently of the model's prediction.

Both examples require native graphical visualization support and a compatible trained ResNet18 checkpoint.

### MNIST Classification

The MNIST example demonstrates an end-to-end training pipeline using Neuro's dataset, data loading, neural network, optimization and training APIs.

#### Model Architecture

| Layer | Output Features |
|-------|-----------------|
| Input | 784 |
| Linear + ReLU | 128 |
| Linear | 10 |

#### Training Configuration

| Parameter | Value |
|-----------|-------|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Trainable parameters | 101,770 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 10 |
| Loss function | Cross-Entropy Loss |

#### Results

| Metric | Value |
|--------|-------|
| Final training loss | 0.0324 |
| Final training accuracy (during training) | 99.11% |
| Test loss | 0.0815 |
| Test accuracy | **97.57%** |

The model correctly classified 9,757 out of 10,000 test images after 10 training epochs.

#### Dataset Setup

The MNIST dataset is not included in the repository.

To run the MNIST training examples, download and extract the original IDX dataset files into the following directory:

```text
data/mnist/
├── train-images.idx3-ubyte
├── train-labels.idx1-ubyte
├── t10k-images.idx3-ubyte
└── t10k-labels.idx1-ubyte
```

Run the MNIST examples from the repository root to ensure the dataset files can be located.

The MNIST dataset is not required for unit testing.

### Convolutional Neural Networks

Neuro supports differentiable convolution and pooling operations, NCHW image batches and convolutional modules. The MNIST dataset supports both flattened and image layouts.

The CIFAR-10 CNN example uses three convolutional blocks with batch normalization, ReLU and max pooling, followed by flattening, a fully connected hidden layer with batch normalization and dropout, and a classification layer.

It trains using AdamW, cosine learning rate annealing and Cross-Entropy Loss, with random cropping, horizontal flipping and normalization.

Training and validation loss, accuracy and learning rate are exported as SVG files.

The ResNet18 example demonstrates a deeper residual architecture using custom nested modules, skip connections, model summaries, best-model checkpointing and optional native cuDNN acceleration.

#### Example Results

| Dataset | Model | Test accuracy | Test loss |
|---------|-------|--------------:|----------:|
| MNIST | MLP | 97.57% | 0.0815 |
| MNIST | CNN | 98.82% | 0.0351 |
| CIFAR-10 | CNN (v0.2.0) | 73.24% | 1.3498 |
| CIFAR-10 | CNN (v0.3.0) | 84.09% | 0.4668 |
| CIFAR-10 | ResNet18 (v0.4.0) | **92.50%** | 0.5081 |

These are results from individual local training runs. Results may vary between runs, and the different model architectures and training configurations prevent direct controlled comparisons between releases.

#### CIFAR-10 CNN Training Configuration (v0.3.0)

| Parameter | Value |
|-----------|-------|
| Training samples | 40,000 |
| Validation samples | 10,000 |
| Test samples | 10,000 |
| Trainable parameters | 357,514 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Initial learning rate | 0.001 |
| Scheduler | CosineAnnealingLR |
| Minimum learning rate | 0.00001 |
| Dropout | 0.5 |
| Augmentation | Random crop (padding 4), horizontal flip (p = 0.5) |
| Batch size | 128 |
| Epochs | 50 |
| Loss function | Cross-Entropy Loss |

The first four CIFAR-10 training batches are used for training, the fifth for validation, and the separate test batch for final evaluation.

Normalization uses reference statistics from the full original training set. The test set is not used for training or validation.

The v0.3.0 run took 27 minutes and 16 seconds on an RTX 3070 and reached 84.09% test accuracy, an improvement of 10.85 percentage points over v0.2.0.

The comparison is not a controlled ablation: the training split, architecture, augmentation, optimizer and epoch count differ.

#### ResNet18 Training Configuration (v0.4.0)

The ResNet18 example uses a CIFAR-compatible stem and demonstrates Neuro's custom module composition, residual connections and accelerated convolution implementation.

| Parameter | Value |
|-----------|-------|
| Training samples | 40,000 |
| Validation samples | 10,000 |
| Test samples | 10,000 |
| Trainable parameters | 11,173,962 |
| Buffer elements | 9,600 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.00001 |
| Scheduler | CosineAnnealingLR |
| Augmentation | Random crop (padding 4), horizontal flip (p = 0.5) |
| Batch size | 64 |
| Epochs | 100 |
| Loss function | Cross-Entropy Loss |
| Backend | CUDA with native cuDNN |

#### ResNet18 Results

| Metric | Value |
|--------|-------|
| Training time | 1 hour, 34 minutes and 40 seconds |
| Mean time per epoch | 56.80 seconds |
| Best epoch (validation accuracy) | 82 |
| Best validation accuracy | 93.62% |
| Validation loss at selected checkpoint | 0.4386 |
| Test accuracy | **92.50%** |
| Test loss | 0.5081 |

The run was performed on an NVIDIA GeForce RTX 3070 with 8 GB of VRAM.

The checkpoint with the highest validation accuracy was reloaded before final test evaluation.

Compared with previous local training runs, the ResNet18 model improved CIFAR-10 test accuracy by:

- 8.41 percentage points compared with v0.3.0.
- 19.26 percentage points compared with v0.2.0.

These improvements reflect changes in model architecture and training configuration and should not be interpreted as a controlled ablation.

Run the ResNet18 example using a cuDNN-enabled build:

```bash
./build-cudnn/examples/neuro_resnet
```

The example saves model checkpoints, a training checkpoint and SVG training curves under `results/resnet18/`.

#### CIFAR-10 Dataset Setup

To run the CIFAR-10 CNN or ResNet18 examples, download the binary version of CIFAR-10 and extract it from the repository root:

```bash
mkdir -p data/cifar10

wget https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
    -O /tmp/cifar-10-binary.tar.gz

tar -xzf /tmp/cifar-10-binary.tar.gz \
    -C data/cifar10 \
    --strip-components=1
```

The resulting directory should contain:

```text
data/cifar10/
├── data_batch_1.bin
├── data_batch_2.bin
├── data_batch_3.bin
├── data_batch_4.bin
├── data_batch_5.bin
└── test_batch.bin
```

The CIFAR-10 dataset is also required for the ResNet18 profiling example.

It is not required for unit testing.

## Performance

### Native cuDNN Convolution Acceleration

Neuro v0.4.0 introduces an optional native cuDNN convolution backend to improve the performance of convolutional neural networks.

A controlled ResNet18 profiling experiment compared the standard ArrayFire convolution implementation with native cuDNN acceleration.

Both configurations used the same model architecture, hardware, dataset size, batch size and profiling configuration.

#### Benchmark Configuration

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 3070 (8 GB) |
| Model | ResNet18 |
| Precision | FP32 |
| Training samples | 2,048 |
| Batch size | 64 |
| Batches per epoch | 32 |
| Epochs | 2 |
| Validation | Disabled |
| Profiling | Enabled |

#### Benchmark Results

| Metric | ArrayFire | cuDNN | Speedup |
|--------|----------:|------:|--------:|
| Total wall time | 54.516 s | 5.683 s | **9.59×** |
| Mean forward phase per epoch | 15.649 s | 0.866 s | 18.07× |
| Mean backward phase per epoch | 11.218 s | 1.850 s | 6.06× |

Native cuDNN acceleration reduced total execution time by approximately 89.6% in this experiment.

These results describe a local profiling experiment rather than a general performance guarantee. Performance depends on hardware, convolution shapes, model architecture, precision and training configuration.

The measurements are not a comparison against PyTorch or other deep learning frameworks.

### Optimizer Performance

Adam and AdamW explicitly materialize optimizer state after each optimization step.

This reduces performance degradation associated with deferred ArrayFire expressions across successive training iterations and improves training throughput without requiring profiling to remain enabled.

### Reproducing the Convolution Benchmark

Download the CIFAR-10 dataset as described in the dataset setup section.

Configure separate Release builds for the standard ArrayFire and native cuDNN convolution implementations.

#### Standard ArrayFire Convolution

```bash
cmake -S . -B build-arrayfire \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=OFF \
    -DNEURO_BUILD_EXAMPLES=ON

cmake --build build-arrayfire -j
```

#### Native cuDNN Convolution

```bash
cmake -S . -B build-cudnn \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=ON \
    -DNEURO_BUILD_EXAMPLES=ON

cmake --build build-cudnn -j
```

Execute the ResNet18 example in profiling mode:

```bash
./build-arrayfire/examples/neuro_resnet --profile
./build-cudnn/examples/neuro_resnet --profile
```

Profiling mode uses a reduced training workload and reports detailed execution phase timings.

The full 100-epoch ResNet18 training example uses a different workload and should not be directly compared with these profiling measurements.

## Testing

Neuro includes a comprehensive, self-contained unit test suite built with GoogleTest.

The test suite does not require external MNIST or CIFAR-10 datasets, pretrained models or a graphical environment.

Tests cover:

- Tensor operations and broadcasting
- Automatic differentiation and gradient accumulation
- Gradient tracking control
- Neural network layers and activation functions
- Loss functions and optimizers
- Datasets and data loading
- Metrics, validation, learning rate schedulers and early stopping
- Dataset transforms and image augmentation
- Dropout and batch normalization
- Convolution, pooling and image layouts
- Nested modules and recursive parameter and buffer registration
- Residual networks and model summaries
- Model and optimizer serialization
- Training checkpoints and best-model checkpointing
- Training progress and performance profiling
- Native cuDNN convolution, when enabled
- SVG serialization, plotting and display error handling
- Input validation and error handling
- Hierarchical module discovery and submodule lookup
- Module forward hooks and tensor gradient hooks
- Repeated backward passes and gradient accumulation
- Intermediate activation and gradient capture
- Model state preservation during explanation generation
- Image denormalization and feature map preparation
- Heatmap interpolation, normalization and colormaps
- Grad-CAM and Layer-CAM mathematical correctness
- Class-specific and batched explanation generation
- Optional visualization dependency handling

### Building and Running Tests

Enable unit tests during CMake configuration:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BUILD_TESTS=ON

cmake --build build -j
```

GoogleTest is automatically downloaded and configured through CMake's FetchContent module.

No additional dataset setup is required.

Run the complete test suite directly:

```bash
./build/tests/neuro_tests --gtest_brief=1
```

Alternatively, use CTest:

```bash
ctest --test-dir build --output-on-failure --no-tests=error
```

To run a specific group of tests using GoogleTest:

```bash
./build/tests/neuro_tests --gtest_filter="TrainerTest.*"
```

Or using CTest:

```bash
ctest --test-dir build -R TrainerTest --output-on-failure
```

Running the test executable directly is recommended for CUDA testing because it avoids initializing the GPU separately for each discovered test.

### CPU Testing

CPU testing does not require an NVIDIA GPU, CUDA Toolkit or cuDNN.

```bash
cmake -S . -B build/cpu \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CPU \
    -DNEURO_BUILD_TESTS=ON

cmake --build build/cpu -j

./build/cpu/tests/neuro_tests --gtest_brief=1
```

### CUDA Testing

To test the standard ArrayFire CUDA implementation:

```bash
cmake -S . -B build-arrayfire \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=OFF \
    -DNEURO_BUILD_TESTS=ON

cmake --build build-arrayfire -j

./build-arrayfire/tests/neuro_tests --gtest_brief=1
```

To test the native cuDNN convolution implementation:

```bash
cmake -S . -B build-cudnn \
    -DCMAKE_BUILD_TYPE=Release \
    -DNEURO_BACKEND=CUDA \
    -DNEURO_ENABLE_CUDNN=ON \
    -DNEURO_BUILD_TESTS=ON

cmake --build build-cudnn -j

./build-cudnn/tests/neuro_tests --gtest_brief=1
```

Additional cuDNN-specific tests are included when native cuDNN acceleration is enabled.

### Test Status

The following configurations were verified for v0.4.0:

| Configuration | Verification | Status |
|---------------|--------------|--------|
| CPU | Automated unit tests through GitHub Actions | Passing |
| CUDA with ArrayFire convolution | Local unit tests | Passing |
| CUDA with native cuDNN convolution | Local unit tests | Passing |
| CUDA CI build | Automated compilation verification | Passing |
| Installed CMake package | External consumer project | Passing |
| Installed cuDNN-enabled package | External convolution execution | Passing |

Native cuDNN execution from an external consumer project was additionally verified using cuDNN API logging.

## Continuous Integration

Neuro uses GitHub Actions for automated CPU testing and CUDA compilation verification.

The CI infrastructure separates dependency image construction from regular source code compilation, avoiding the need to rebuild ArrayFire or reinstall system dependencies on every push or pull request.

### Dependency Images

Prebuilt CPU and CUDA dependency images are hosted on GitHub Container Registry (GHCR).

| Backend | Container image |
|---------|-----------------|
| CPU | `ghcr.io/liamleirs/neuro-ci-cpu:af3.10.0-v1` |
| CUDA | `ghcr.io/liamleirs/neuro-ci-cuda:af3.10.0-v1` |

The Dockerfiles are located in the `docker/` directory.

#### CPU Dependency Image

The CPU dependency image uses a multi-stage Docker build based on Ubuntu 24.04.

The first stage builds ArrayFire 3.10.0 from source with CPU support enabled and CUDA, OpenCL, oneAPI and Forge disabled.

The final image contains:

- The compiled ArrayFire CPU backend
- C++ build tools
- CMake and Ninja
- ccache
- Git
- Required numerical and image processing dependencies

The image also verifies that the installed ArrayFire CPU library has no unresolved shared library dependencies.

#### CUDA Dependency Image

The CUDA dependency image is based on:

```text
nvidia/cuda:12.8.1-devel-ubuntu24.04
```

It contains:

- CUDA Toolkit 12.8.1
- ArrayFire 3.10.0
- C++ build tools
- CMake and Ninja
- ccache
- Git

The image includes CUDA driver stub configuration to support compilation and linking on GitHub-hosted runners without requiring a physical NVIDIA GPU.

Neither dependency image downloads MNIST or CIFAR-10. External datasets are not needed for CI compilation or unit testing.

### Dependency Image Workflow

The `CI Dependency Images` workflow is manually triggered through GitHub Actions.

It supports rebuilding:

- The CPU dependency image
- The CUDA dependency image
- Both dependency images

Docker Buildx is used to build and publish the images to GHCR. Docker layer caching through GitHub Actions reduces repeated dependency build work.

Dependency images can be rebuilt independently of regular CI runs.

### Continuous Integration Workflow

The regular `CI` workflow runs on pushes and pull requests targeting the `main` branch.

It contains two jobs:

| Job | Configuration | Verification |
|-----|---------------|--------------|
| Linux CUDA Build | CUDA, Release | Compile the library, examples and unit tests |
| Linux CPU Tests | CPU, Release | Compile the library, examples and unit tests, then execute the unit test suite |

Both jobs use the corresponding prebuilt dependency image.

The CPU test job executes the GoogleTest executable directly rather than launching each test through a separate CTest process.

The CUDA job verifies compilation and linking only. It does not execute GPU workloads because the GitHub-hosted runners used by the workflow do not provide an NVIDIA GPU.

Native cuDNN acceleration is not enabled in the current CI configuration. CUDA runtime testing, including cuDNN-specific tests, is performed locally.

### Build Optimization

The CI infrastructure uses several mechanisms to reduce repeated build work:

- Prebuilt dependency images hosted on GHCR
- Docker Buildx layer caching
- Ninja-based parallel compilation
- Persistent ccache compiler caching between workflow runs
- Compiler cache statistics reported after each build
- Automatic cancellation of superseded CI runs for the same workflow and Git reference

The compiler caches are separated by backend to prevent CPU and CUDA builds from sharing incompatible cached compilation results.

The self-contained test suite also removes external dataset downloads from the CI testing process.

## Current Limitations

Neuro is an early-stage deep learning library and is not intended to replace established frameworks such as PyTorch or TensorFlow.

The current release has the following limitations:

- **Platform support** — Currently developed and tested on Linux with CPU and NVIDIA CUDA backends.
- **Neural network architectures** — Fully connected, convolutional and residual networks are supported. Recurrent and attention-based layers are not yet supported.
- **GPU computation** — GPU operations rely primarily on ArrayFire, with optional native cuDNN convolution acceleration rather than custom CUDA kernels.
- **cuDNN acceleration** — Native acceleration currently targets FP32 convolution operations. Other operations continue to use ArrayFire.
- **Training features** — Early stopping retains the model from the stopping epoch. Best-model checkpoints can be saved and explicitly reloaded. General training callbacks are not yet supported.
- **Visualization** — Native graphical visualization requires optional ArrayFire Forge support. Native plot rendering additionally requires librsvg and Cairo. Graphical visualization has primarily been tested in a local Linux desktop environment.
- **Interpretability** — Grad-CAM, Layer-CAM and intermediate feature map visualization are supported. Additional attribution methods, explanation export and quantitative explanation evaluation are not yet implemented.
- **Hooks** — Module forward hooks and tensor gradient hooks are supported. Concurrent or reentrant hook execution is not currently supported.
- **Explanation generation** — CAM methods target classification models with spatial intermediate representations. Activation capture retains the most recent invocation of a target module.
- **Performance** — Local convolution and training profiling benchmarks are available, but no comprehensive performance comparison against established deep learning frameworks has been conducted.
- **Continuous integration** — Automated runtime testing is currently limited to the CPU backend. CUDA and native cuDNN runtime tests are performed locally.
- **API stability** — The public API is experimental and may change between minor releases.

## Roadmap

Neuro is under active development, with future releases focusing on expanding neural network capabilities, interpretability, visualization, sequence modeling and performance.

### Neural Network Components

- [x] Convolutional layers
- [x] Pooling layers
- [x] Dropout
- [x] Batch normalization
- [x] Custom module composition and registration
- [x] Recursive parameter and buffer registration
- [x] Residual networks
- [ ] Additional activation and loss functions
- [ ] Embedding layers
- [ ] Layer normalization
- [ ] Recurrent layers
- [ ] Attention mechanisms
- [ ] Transformer architectures

### Training and Optimization

- [x] Training and evaluation modes
- [x] Per-epoch validation
- [x] Dataset transforms and augmentation
- [x] Learning rate schedulers
- [x] Early stopping
- [x] Model serialization
- [x] Optimizer state serialization
- [x] Training checkpoints
- [x] AdamW and weight decay
- [x] Best-model checkpointing
- [x] Batch progress and throughput reporting
- [ ] Additional optimizers
- [ ] Gradient clipping
- [ ] Training callbacks

### Tensor and Autograd Engine

- [x] Optional native cuDNN convolution acceleration
- [x] Performance profiling and benchmarking
- [ ] Extended tensor operations
- [ ] Batched matrix multiplication
- [ ] Improved memory management
- [ ] Computational graph optimizations
- [ ] Reduced CPU-GPU synchronization
- [ ] Mixed-precision training

### Visualization and Interpretability

- [x] SVG plotting and training history integration
- [x] Hierarchical model summaries
- [x] Native tensor image visualization
- [x] Optional ArrayFire Forge integration
- [x] Native SVG plot rendering
- [x] Live training dashboards
- [x] Feature map visualization
- [x] Hierarchical module discovery
- [x] Module forward hooks
- [x] Tensor gradient hooks
- [x] Intermediate activation and gradient capture
- [x] Grad-CAM
- [x] Layer-CAM
- [x] Heatmap interpolation and colormaps
- [x] Heatmap overlays
- [x] Class-specific visual explanations
- [ ] Convolutional filter visualization
- [ ] Saliency maps
- [ ] Explanation export
- [ ] Quantitative explanation evaluation
- [ ] Interactive neural network exploration

### Sequence Modeling

- [ ] Tokenization
- [ ] Sequence datasets
- [ ] Positional encodings
- [ ] Scaled dot-product attention
- [ ] Multi-head attention
- [ ] Causal and padding masks
- [ ] Transformer decoder blocks
- [ ] Autoregressive text generation
- [ ] NeuroGPT language model

### Developer Experience

- [x] Installable CMake package
- [x] Continuous integration
- [x] Prebuilt CI dependency images
- [x] Persistent compiler caching
- [x] Self-contained unit tests
- [ ] Comprehensive API documentation
- [ ] Additional examples and tutorials
- [ ] Extended platform support

### Upcoming Releases

#### v0.6.0 — Sequence Modeling & Transformers

This milestone will expand Neuro beyond fully connected and convolutional architectures and introduce the components required to build and train language models.

Planned features include:

- Extended tensor operations for sequence modeling
- Batched matrix multiplication
- Embedding layers
- Layer normalization
- Additional activation functions
- Gradient clipping
- Scaled dot-product attention
- Multi-head attention
- Causal and padding masks
- Positional encodings
- Transformer decoder blocks
- Tokenization and sequence datasets
- Autoregressive text generation
- NeuroGPT, a native C++ language model built and trained using Neuro
- An interactive demonstration of NeuroGPT

#### v0.7.0 — Python Integration

This milestone will focus on making Neuro accessible from Python while retaining its native C++ computation backend.

Planned features include:

- Python bindings
- Python tensor and neural network APIs
- Python-based model training and evaluation
- Integration with NumPy
- Improved interoperability with existing machine learning workflows

#### v0.8.0 — Interactive Neural Network Exploration

This milestone will focus on making neural network behavior accessible through interactive visualization and experimentation.

Planned features include:

- Interactive model inspection
- Intermediate activation and feature map exploration
- Interactive class activation mapping
- Attention visualization
- Model prediction and explanation comparison
- Interactive NeuroGPT exploration
- Web-based demonstrations

Future milestones may explore pretrained model interoperability, vision transformers, generative modeling and additional GPU optimizations.

The roadmap represents planned development priorities and may change as the project evolves.

## License

Neuro is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.
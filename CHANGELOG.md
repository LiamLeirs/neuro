# Changelog

All notable changes to Neuro will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.5.0] - 2026-12-03

Neural network interpretability, native visualization and automatic differentiation improvements.

### Added

- Optional ArrayFire Forge integration for native graphical visualization.
- In-memory SVG rasterization using librsvg and Cairo.
- Native plot display without requiring an external SVG viewer.
- Live plot visualization and real-time training dashboards.
- Trainer integration for live visualization of training and validation metrics.
- Native image and batched image grid visualization.
- Image denormalization utilities supporting CHW and NCHW layouts.
- Intermediate feature map preparation and visualization with independent channel normalization.
- Hierarchical module discovery through named module and child traversal.
- Submodule lookup using hierarchical module paths.
- Module forward hooks and tensor gradient hooks with removable hook handles.
- Intermediate activation and gradient capture through `ActivationCapture`.
- Grad-CAM and Layer-CAM for class-specific visual explanations.
- Shared CAM utilities for activation capture, gradient computation and heatmap normalization.
- Automatic preservation of model training modes, parameter gradients and gradient tracking state during explanation generation.
- Heatmap resizing using bilinear interpolation.
- Jet, Viridis, Inferno and Grayscale colormaps.
- Configurable heatmap overlays on input images.
- ResNet18 Grad-CAM visualization example.
- Side-by-side Grad-CAM and Layer-CAM comparison across ResNet18 stages.
- Configurable explanation target classes.
- Optional visualization dependencies through the `NEURO_ENABLE_FORGE` and `NEURO_ENABLE_SVG_RASTERIZATION` CMake options.
- Unit tests for module discovery, hooks, activation capture, gradient handling, image visualization utilities, feature maps, heatmaps and CAM algorithms.

### Changed

- Refactored the module forward interface using the non-virtual interface pattern to ensure consistent forward hook execution.
- Updated custom modules to implement `forwardImpl()` instead of overriding `forward()`.
- Extended the automatic differentiation engine to support gradient hooks and consistent repeated backward passes.
- Extended the installed CMake package to resolve optional visualization dependencies.
- Expanded documentation and examples to cover native visualization and neural network interpretability.

### Fixed

- Fixed incorrect accumulation of intermediate tensor gradients across repeated backward passes.
- Fixed inconsistent forward hook execution when invoking modules directly through `forward()`.
- Ensured gradient hooks receive gradients from the current backward pass rather than previously accumulated leaf gradients.

## [0.4.0] - 2026-12-01

Model architecture, persistence and GPU performance improvements.

### Added

- Custom neural network module composition with recursive parameter, buffer and submodule registration.
- Hierarchical named parameter and buffer traversal.
- Residual blocks and ResNet18 with support for CIFAR-10 image classification.
- Hierarchical model summaries with parameter and buffer counts.
- Model state serialization and deserialization.
- Optimizer state serialization and training checkpoints.
- Best-model checkpoint selection based on validation metrics.
- Configurable training verbosity with silent, epoch and batch-level output.
- Batch progress reporting with loss, throughput, elapsed time and estimated remaining time.
- Configurable training and evaluation phase profiling.
- Per-epoch profiling history with detailed execution time breakdowns.
- Optional native cuDNN acceleration for FP32 convolution forward and backward operations.
- cuDNN convolution algorithm selection, caching and reusable workspace management.
- Configurable cuDNN support through the `NEURO_ENABLE_CUDNN` CMake option.
- Convolution microbenchmarks and ResNet18 profiling mode.
- ResNet18 CIFAR-10 training example with validation, checkpointing and training curve visualization.
- Unit tests for module composition, residual networks, serialization, checkpointing, profiling and cuDNN convolution.
- Prebuilt CPU and CUDA CI dependency images published to GitHub Container Registry.
- Manually triggered dependency image workflow with independent CPU and CUDA image builds and Docker Buildx layer caching.
- Persistent backend-specific compiler caching through ccache and GitHub Actions.

### Changed

- Extended the module system to support nested neural network architectures.
- Improved Adam and AdamW performance through explicit optimizer state materialization.
- Improved CIFAR-10 test accuracy from 84.09% to 92.50% in local training runs using ResNet18.
- Achieved a 9.59× training speedup in a controlled ResNet18 profiling benchmark using native cuDNN convolution compared with the standard ArrayFire convolution backend.
- Extended the installed CMake package to resolve optional cuDNN dependencies.
- Made the unit test suite independent of external MNIST and CIFAR-10 datasets.
- Removed dataset downloads from CI dependency images.
- Updated CI to build Neuro inside prebuilt dependency images using Ninja and parallel compilation.
- Updated CPU CI to execute the GoogleTest binary directly.
- Enabled automatic cancellation of superseded CI runs.
- Expanded documentation to cover model architecture, persistence, profiling, GPU acceleration and CI infrastructure.

### Fixed

- Fixed a rare random crop boundary error caused by ArrayFire's random number generator returning exactly `1.0f`, producing an out-of-range crop offset.

## [0.3.0] - 2026-11-28

Training utilities, regularization and improved generalization.

### Added

- Differentiable tensor mean reductions, variance and square root operations.
- Differentiable dropout, padding, slicing, cropping, flipping and conditional selection.
- Optimized batched tensor cropping with independent offsets per sample.
- Dropout, BatchNorm1D and BatchNorm2D neural network modules.
- Training and evaluation modes with recursive propagation through sequential models.
- Weight decay support for SGD and Adam.
- AdamW optimizer with decoupled weight decay.
- Configurable optimizer learning rates.
- StepLR, ExponentialLR, CosineAnnealingLR and ReduceLROnPlateau learning rate schedulers.
- Dataset transform abstraction and composable transformation pipelines.
- Normalize, RandomHorizontalFlip and RandomCrop transforms.
- TransformDataset with separate input and target transformations.
- Optimized batch transformations with per-sample fallback.
- Direct construction of TransformDataset using concrete transforms.
- Per-epoch validation with separate training and validation metrics.
- Learning rate tracking in training history.
- EarlyStopping with configurable patience, improvement threshold and metric monitoring.
- Trainer integration for learning rate schedulers and early stopping.
- Unit tests for regularization, augmentation, optimizers, schedulers and training utilities.

### Changed

- Trainer automatically switches between training and evaluation modes.
- Updated the CIFAR-10 example with batch normalization, dropout, data augmentation, AdamW and cosine learning rate scheduling.
- Introduced a separate validation split in the CIFAR-10 example.
- Improved CIFAR-10 test accuracy from 73.24% to 84.09% in local training runs.
- Extended CIFAR-10 visualization with validation metrics and learning rate curves.
- Expanded documentation to cover the new training and regularization features.

## [0.2.0] - 2026-11-26

Convolutional neural networks and basic visualization.

### Added

- Differentiable tensor reshaping, dimension reordering and flattening.
- Differentiable 2D convolution, max pooling, average pooling and global average pooling.
- Conv2D, MaxPool2D, AvgPool2D, GlobalAvgPool2D and Flatten neural network modules.
- MNIST image layouts for convolutional networks, alongside the existing flattened layout.
- CIFAR10Dataset with optimized NCHW batch loading.
- MNIST CNN and CIFAR-10 CNN examples.
- Custom SVG document renderer with drawing primitives and rotated text.
- Line plotting with automatic axis scaling, ticks, grid lines, colors, titles, axis labels and legends.
- Direct plotting of TrainingHistory metrics and arbitrary numerical series.
- SVG export, plot reset and Linux display through xdg-open.
- Unit tests for convolution, pooling, tensor shape operations, image datasets and visualization.
- Automatic CIFAR-10 dataset setup in the CPU Docker environment.

### Changed

- Extended example applications and documentation to cover convolutional networks and visualization.

## [0.1.0] - 2026-11-25

Initial public release of Neuro.

### Added

- GPU-accelerated tensor operations using ArrayFire and CUDA.
- CPU backend support through ArrayFire.
- Configurable CPU and CUDA backends through the NEURO_BACKEND CMake option.
- Reverse-mode automatic differentiation with dynamic computational graphs.
- Broadcasting, matrix multiplication, reductions, indexing and stacking.
- Gradient tracking control through GradMode and NoGradGuard.
- Neural network modules, linear layers and sequential models.
- ReLU, LeakyReLU, Sigmoid, Tanh, Softmax and LogSoftmax activations.
- SGD and Adam optimizers.
- MSE, MAE and Cross-Entropy loss functions.
- Dataset abstractions, TensorDataset and MNISTDataset.
- Batched data loading with optional shuffling.
- Optimized MNIST batch loading.
- Trainer API with training, evaluation and metric registration.
- Accuracy and weighted mean metrics.
- Linear regression, XOR and MNIST examples.
- Installable CMake package with version compatibility checks.
- 387 unit tests passing in Release mode on both CPU and CUDA backends.
- Reproducible Docker environments for CPU testing and CUDA build verification.
- Automatic MNIST dataset setup in the CPU Docker environment.
- GitHub Actions workflows for CUDA build verification and automated CPU testing.
- Docker build caching for continuous integration.
- Project documentation and MIT license.

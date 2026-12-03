cmake_minimum_required(VERSION 3.24)

project(neuro LANGUAGES CXX VERSION 0.4.0)

# Configuration
set(NEURO_BACKEND "CUDA" CACHE STRING "ArrayFire backend (CUDA or CPU)")
set_property(CACHE NEURO_BACKEND PROPERTY STRINGS CUDA CPU)

option(NEURO_BUILD_EXAMPLES "Build Neuro examples" OFF)
option(NEURO_BUILD_TESTS "Build Neuro unit tests" OFF)
option(NEURO_ENABLE_CUDNN "Enable cuDNN acceleration" OFF)
option(NEURO_BUILD_BENCHMARKS "Build Neuro benchmarks" OFF)
option(NEURO_ENABLE_FORGE "Enable native visualization through ArrayFire Forge" OFF)
option(NEURO_ENABLE_SVG_RASTERIZATION "Enable SVG rasterization through librsvg" OFF)

# Dependencies
find_package(ArrayFire REQUIRED)

if(NEURO_BACKEND STREQUAL "CUDA")
    set(NEURO_ARRAYFIRE_TARGET ArrayFire::afcuda)
elseif(NEURO_BACKEND STREQUAL "CPU")
    set(NEURO_ARRAYFIRE_TARGET ArrayFire::afcpu)
else()
    message(FATAL_ERROR
        "Unsupported NEURO_BACKEND: ${NEURO_BACKEND}. "
        "Supported backends are CUDA and CPU."
    )
endif()

if(NOT TARGET ${NEURO_ARRAYFIRE_TARGET})
    message(FATAL_ERROR
        "The selected ArrayFire backend (${NEURO_BACKEND}) is not available."
    )
endif()

message(STATUS "Neuro backend: ${NEURO_BACKEND}")

# Optional cuDNN acceleration
if(NEURO_ENABLE_CUDNN)
    if(NOT NEURO_BACKEND STREQUAL "CUDA")
        message(FATAL_ERROR
            "cuDNN acceleration requires the CUDA backend."
        )
    endif()

    find_package(CUDAToolkit REQUIRED)

    find_path(CUDNN_INCLUDE_DIR
        NAMES cudnn.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS}
        REQUIRED
    )

    find_library(CUDNN_LIBRARY
        NAMES cudnn
        HINTS ${CUDAToolkit_LIBRARY_DIR}
        REQUIRED
    )

    add_library(CUDNN::cudnn UNKNOWN IMPORTED)

    set_target_properties(CUDNN::cudnn PROPERTIES
        IMPORTED_LOCATION "${CUDNN_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}"
    )

    message(STATUS "cuDNN include directory: ${CUDNN_INCLUDE_DIR}")
    message(STATUS "cuDNN library: ${CUDNN_LIBRARY}")
endif()

message(STATUS "Neuro cuDNN acceleration: ${NEURO_ENABLE_CUDNN}")

# Optional Forge visualization
message(STATUS "Neuro Forge visualization: ${NEURO_ENABLE_FORGE}")

if(NEURO_ENABLE_FORGE)
    message(STATUS
        "Native visualization requires a graphics-enabled ArrayFire "
        "installation and a working graphical environment."
    )
endif()

# Optional SVG rasterization
if(NEURO_ENABLE_SVG_RASTERIZATION)
    find_package(PkgConfig REQUIRED)

    pkg_check_modules(
        RSVG REQUIRED IMPORTED_TARGET librsvg-2.0
    )

    pkg_check_modules(
        CAIRO REQUIRED IMPORTED_TARGET cairo
    )
endif()

message(STATUS
    "Neuro SVG rasterization: ${NEURO_ENABLE_SVG_RASTERIZATION}"
)

# Library
add_library(neuro
    src/Tensor.cpp
    src/optim/SGD.cpp
    src/data/DataLoader.cpp
    src/nn/Linear.cpp
    src/nn/Sequential.cpp
    src/optim/Adam.cpp
    src/nn/loss/MSELoss.cpp
    src/nn/loss/MAELoss.cpp
    src/nn/loss/CrossEntropyLoss.cpp
    src/data/TensorDataset.cpp
    src/data/MNISTDataset.cpp
    src/metrics/Accuracy.cpp
    src/metrics/Mean.cpp
    src/Trainer.cpp
    src/nn/Conv2D.cpp
    src/data/CIFAR10Dataset.cpp
    src/viz/SvgDocument.cpp
    src/viz/Plot.cpp
    src/nn/BatchNorm1D.cpp
    src/nn/BatchNorm2D.cpp
    src/nn/BatchNormBase.cpp
    src/optim/AdamBase.cpp
    src/optim/AdamW.cpp
    src/data/transforms/Compose.cpp
    src/data/TransformDataset.cpp
    src/data/transforms/Normalize.cpp
    src/data/transforms/RandomHorizontalFlip.cpp
    src/data/transforms/RandomCrop.cpp
    src/nn/Module.cpp
    src/Serialization.cpp
    src/models/blocks/ResidualBlock.cpp
    src/nn/Summary.cpp
    src/models/ResNet.cpp
    src/viz/Image.cpp
    src/viz/LivePlot.cpp
    src/viz/TrainingDashboard.cpp
    src/interpret/ActivationCapture.cpp
    src/viz/FeatureMaps.cpp
    src/interpret/GradCAM.cpp
    src/detail/ModelStateGuard.cpp
    src/viz/Heatmap.cpp
    src/detail/CAMUtils.cpp
src/interpret/LayerCAM.cpp
)

find_package(Threads REQUIRED)

target_link_libraries(neuro PRIVATE Threads::Threads)

add_library(Neuro::Neuro ALIAS neuro)

target_compile_features(neuro PUBLIC cxx_std_20)

set_target_properties(neuro PROPERTIES
    CXX_EXTENSIONS OFF
    EXPORT_NAME Neuro
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

target_include_directories(neuro
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(neuro
    PUBLIC ${NEURO_ARRAYFIRE_TARGET}
)

# cuDNN backend
if(NEURO_ENABLE_CUDNN)
    target_sources(neuro PRIVATE
        src/detail/CudnnConv2D.cpp
    )

    target_link_libraries(neuro
        PRIVATE
            CUDNN::cudnn
            CUDA::cudart
            CUDA::cublas
    )

    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_CUDNN=1
    )
else()
    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_CUDNN=0
    )
endif()

# Forge visualization
if(NEURO_ENABLE_FORGE)
    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_FORGE=1
    )
else()
    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_FORGE=0
    )
endif()

# SVG rasterization
if(NEURO_ENABLE_SVG_RASTERIZATION)
    target_sources(neuro PRIVATE
        src/detail/SvgRasterizer.cpp
    )

    target_link_libraries(neuro
        PRIVATE
            PkgConfig::RSVG
            PkgConfig::CAIRO
    )

    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_SVG_RASTERIZATION=1
    )
else()
    target_compile_definitions(neuro
        PRIVATE NEURO_HAS_SVG_RASTERIZATION=0
    )
endif()

# Package configuration
configure_package_config_file(
    cmake/NeuroConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NeuroConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Neuro
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NeuroConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)

# Installation
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NeuroConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NeuroConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Neuro
)

install(TARGETS neuro
    EXPORT NeuroTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT NeuroTargets
    FILE NeuroTargets.cmake
    NAMESPACE Neuro::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Neuro
)

# Examples
if(NEURO_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
if(NEURO_BUILD_TESTS)
    enable_testing()
    include(FetchContent)

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_subdirectory(tests)
endif()